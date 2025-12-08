import os
from datetime import datetime
from abc import ABC, abstractmethod
from enum import Enum

import numpy as np
import cupy as cp
from cupyx.profiler import benchmark

import matplotlib.pyplot as plt
import seaborn as sns

import matplotlib.colors as mcolors


import raw_kernels as rk


divCeil = lambda x, y: (x + y - 1) // y


def ravel_idx(t1: tuple, t2: tuple) -> int:
    if len(t1) != len(t2):
        raise ValueError("Input tuples must have the same length.")
    
    prefix_product_right = 1
    prod = 0
    for i in range(len(t1)-1, -1, -1):
        prod += t1[i] * prefix_product_right
        prefix_product_right *= t2[i]
    return prod


def flush_GPU_L2_cache():
    attr = cp.cuda.Device().attributes
    L2_size = cp.cuda.Device().attributes['L2CacheSize']
    
    n = int(1.05 * (L2_size / cp.dtype(cp.int32).itemsize))
    A = cp.full(shape=(n,), fill_value=42, dtype=cp.int32)
    B = cp.empty_like(A)
    
    rk._flush_L2_kernel((132,), (1024,), (A, B, n))
    
    del A; del B
    mem_pool = cp.get_default_memory_pool()
    mem_pool.free_all_blocks()


def format_number(x: float) -> str:
    """Format numbers with dynamic width rules and k/M/G suffixes."""
    abs_x = abs(x)
    sign = -1 if x < 0 else 1

    # Determine scale and suffix
    if abs_x < 1_000:
        scale = 1
        suffix = ""
    elif abs_x < 1_000_000:
        scale = 1_000
        suffix = "k"
    elif abs_x < 1_000_000_000:
        scale = 1_000_000
        suffix = "M"
    else:
        scale = 1_000_000_000
        suffix = "G"

    # Signed scaled value
    v = (abs_x / scale) * sign
    
    # Determine output format
    abs_v = abs(v)
    if abs_v < 10:
        return f"{v:0.2f}{suffix}"     # d.dd / d.ddk / d.ddM / d.ddG
    elif abs_v < 100:
        return f"{v:0.1f}{suffix}"     # dd.d / dd.dk / dd.dM / dd.dG
    else:
        return f"{v:0.0f}{suffix}"     # ddd / dddk / dddM / dddG


class SparseMatrixConfig: 
    def __init__(self,
                 sparsity, 
                 stack_size,
                 n_rows,
                 n_cols, 
                 row_offset=1610, 
                 col_offset=2000):
        
        self.sparsity = sparsity
        self.stack_size = stack_size
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.row_offset = row_offset
        self.col_offset = col_offset
        
        self.density = 1 - self.sparsity
        self.nnz_per_block = int(self.n_rows * self.n_cols * self.density)
        # Attention: stack_stride = len(rows) = len(cols) =(in this program!)= nnz_per_per_block
        # This only holds because rows, cols arrays only store a single block! 
        # In quatrex, they store multiple blocks and their location is indicated with the 'block_start' and 'nnz_per_block' parameters
        self.stack_stride = int(self.n_rows * self.n_cols * self.density)
        
    

class CooMatrix:
    def __init__(self, matrix_cfg: SparseMatrixConfig):
        self.matrix_cfg = matrix_cfg
        self.rows: cp.ndarray = None
        self.cols: cp.ndarray = None
        self.values: cp.ndarray = None
            
    def make_uniform(self, 
                     a=-1610, 
                     b=1610, 
                     sorted=False):
        """
        Initialize the COO arrays (rows, cols, values) with uniformly distributed random values in the range [a, b].
        If sorted=True, the rows and cols arrays are sorted in row-major order.
        Params:
            a (float): Lower bound of the uniform distribution. Default: -1610
            b (float): Upper bound of the uniform distribution. Default: 1610
            sorted (bool): Whether to sort the rows and cols arrays in row-major order. Default: False
        """
        cfg = self.matrix_cfg
        indices = cp.arange(cfg.n_rows * cfg.n_cols, dtype=cp.int32)
        sparse_indices = cp.random.choice(indices, size=cfg.nnz_per_block, replace=False)
        if sorted: 
            sparse_indices = cp.sort(sparse_indices)
        self.rows = sparse_indices // cfg.n_cols + cfg.row_offset
        self.cols = sparse_indices % cfg.n_cols + cfg.col_offset
        
        
        assert cp.all((self.cols >= cfg.col_offset) & (self.cols < cfg.col_offset + cfg.n_cols))

        
        rng = cp.random.default_rng()
        real = rng.uniform(low=-a, high=b, size=cfg.nnz_per_block * cfg.stack_size, dtype=np.float64)
        imag = rng.uniform(low=-a, high=b, size=cfg.nnz_per_block * cfg.stack_size, dtype=np.float64)
        self.values = real + 1j * imag
        print("\tn_rows=", self.rows.shape, "n_cols=", self.cols.shape, "n_values=", self.values.shape)
        print("\tvalues dtype:", self.values.dtype, ", values[0]:", self.values[0])


class Kernel(Enum):
    sol = "speed_of_light"
    alex = "alex"
    alex_fused = "alex_fused"
    min_gmem_loads = "min_gmem_loads"
    min_gmem_loads_fused = "min_gmem_loads_fused"
    


class KernelWrapper(ABC):
    def __init__(self, matrix_config = None):
        self.matrix_config = matrix_config
        self.kernel: cp.rawkernel = None
        self.threads_per_block: tuple = None
        self.n_blocks: tuple = None
     
    @abstractmethod
    def run(self, coo_matrix: CooMatrix, dense_matrix: cp.ndarray):
        pass
    
    def make_args(self, coo_matrix: CooMatrix, dense_matrix: cp.ndarray):
        cfg = self.matrix_config
        return (
            dense_matrix.reshape(-1),
            coo_matrix.rows,
            coo_matrix.cols,
            coo_matrix.values.reshape(-1),
            np.int32(cfg.stack_size),
            np.int32(cfg.stack_stride),
            np.int32(cfg.nnz_per_block),
            np.int32(cfg.n_rows),
            np.int32(cfg.n_cols),
            np.int32(0),
            np.int32(cfg.row_offset),
            np.int32(cfg.col_offset),
        )


class AlexKernelWrapper(KernelWrapper):
    def __init__(self, matrix_config: SparseMatrixConfig):
        self.matrix_config = matrix_config
        self.kernel = rk._alex_kernel
        self.threads_per_block = (1024, 1, 1)
        self.n_blocks = (divCeil(self.matrix_config.stack_size * self.matrix_config.nnz_per_block, self.threads_per_block[0]), 1, 1)
    
    def run(self, coo_matrix: CooMatrix, dense_matrix: cp.ndarray):
        dense_matrix.fill(0)
        self.kernel(self.n_blocks, self.threads_per_block, self.make_args(coo_matrix, dense_matrix)) 


class AlexFusedKernelWrapper(AlexKernelWrapper):
    def __init__(self, matrix_config: SparseMatrixConfig):
        super().__init__(matrix_config)
        self.kernel = rk._alex_fused_kernel
        
    def run(self, coo_matrix: CooMatrix, dense_matrix: cp.ndarray):
        self.kernel(self.n_blocks, self.threads_per_block, self.make_args(coo_matrix, dense_matrix))

        
class MinGmemLoadsKernelWrapper(KernelWrapper):
    def __init__(self, matrix_config: SparseMatrixConfig):
        self.matrix_config = matrix_config
        self.kernel = rk._min_gmem_loads_kernel
        self.threads_per_block = (128, 1, 1)
        self.n_blocks = (divCeil(self.matrix_config.nnz_per_block, self.threads_per_block[0]), 1, 1)

    def run(self, coo_matrix: CooMatrix, dense_matrix: cp.ndarray):
        dense_matrix.fill(0)
        self.kernel(self.n_blocks, self.threads_per_block, self.make_args(coo_matrix, dense_matrix))
        

class MinGmemLoadsFusedKernelWrapper(MinGmemLoadsKernelWrapper):
    def __init__(self, matrix_config: SparseMatrixConfig):
        super().__init__(matrix_config)
        self.kernel = rk._min_gmem_loads_fused_kernel
        
    def run(self, coo_matrix: CooMatrix, dense_matrix: cp.ndarray):
        self.kernel(self.n_blocks, self.threads_per_block, self.make_args(coo_matrix, dense_matrix))
      

class Result:
    def __init__(self, cpu_times_ms: np.ndarray, gpu_times_ms: np.ndarray):
        self.cpu_times_ms = cpu_times_ms
        self.gpu_times_ms = gpu_times_ms
    
    def reduce_cpu(self, reduce: str) -> float:
        return self._reduce(reduce, self.cpu_times_ms)
            
    def reduce_gpu(self, reduce: str) -> float: 
        return self._reduce(reduce, self.gpu_times_ms) 
        
    def _reduce(self, reduce: str, a: np.ndarray) -> float:
        if reduce == "mean":
            return np.mean(a)
        elif reduce == "median":
            return np.median(a)
        elif reduce == "min":
            return np.min(a)
        elif reduce == "max":
            return np.max(a)
        else: 
            raise ValueError("Parameter 'reduce' must be one of 'mean', 'median', 'min', 'max'.")

       

class Benchmark:
    
    def __init__(self, 
                 n_warmup: int = 2, 
                 n_repeat: int = 10,
                 device_id = 0):
        """
        Create uninitialized instance of class Benchmark. 
        Parameters:
            n_warmup (int): Number of warmup runs before timing. Default: 2
            n_repeat (int): Number of timed runs. Default: 10
            device_id (int): ID of the GPU device to use. Default: 0
        """
        cp.cuda.Device(device_id).use()
        
        # Add more kernels to test here
        self.kernels = { Kernel.sol : self.estimate_speed_of_light_ms,
                         Kernel.alex : AlexKernelWrapper,
                         Kernel.min_gmem_loads : MinGmemLoadsKernelWrapper,
                         # Kernel.alex_fused : AlexFusedKernelWrapper, 
                         # Kernel.min_gmem_loads_fused : MinGmemLoadsFusedKernelWrapper, 
                        }
        
        self.n_warmup = n_warmup
        self.n_repeat = n_repeat
        self.device_id = device_id
        self.matrix_cfgs: np.ndarray = None
        self.results = {} # dict of np.ndarrays of Result objects
        self.cartesian: bool = False
        
        self.sparsities: np.ndarray = None
        self.stack_sizes: np.ndarray = None
        self.n_rows: np.ndarray = None
        self.n_cols: np.ndarray = None
        
    
    def generate_matrix_configs_linear(self, 
                                sparsities: np.ndarray, 
                                stack_sizes: np.ndarray, 
                                n_rows: np.ndarray, 
                                n_cols: np.ndarray):
        """
        Generate benchmark configurations according to self.matrix_cfgs[i] = SparseMatrixConfig(sparsities[i], stack_sizes[i], n_rows[i], n_cols[i])
        Parameters:
            sparsities (np.ndarray): 1D array of sparsity values to benchmark.
            stack_sizes (np.ndarray): 1D array of stack sizes to benchmark.
            n_rows (np.ndarray): 1D array of number of rows to benchmark.
            n_cols (np.ndarray): 1D array of number of columns to benchmark.
        """
        if sparsities.ndim != 1 or stack_sizes.ndim != 1 or n_rows.ndim != 1 or n_cols.ndim != 1:
            raise ValueError("All input arrays must be one dimensional.")
        
        input_arrays = [sparsities, stack_sizes, n_rows, n_cols]
        max_size = max(map(len, input_arrays))
        if any([arr.size is not max_size for arr in input_arrays]):
            raise ValueError(f"All input arrays must either have same length equal to {max_size}")
        
        # Create SparseMatrixConfig objects according to linear indexing
        self.matrix_cfgs = np.array([SparseMatrixConfig(sp, ss, nr, nc) for sp, ss, nr, nc in zip(*input_arrays)]) 
        assert self.matrix_cfgs.shape == (max_size,), "Shape mismatch in generated matrix configurations."
        assert self.matrix_cfgs.dtype == np.object, "Output type should be object"
        
        self.results = { name : np.empty(shape=(max_size,) , dtype=object) for name in self.kernels.keys() }
        
        self.sparsities, self.stack_sizes, self.n_rows, self.n_cols = input_arrays
        
        
    def generate_matrix_configs_cartesian(self, 
                                          sparsities: np.ndarray, 
                                          stack_sizes: np.ndarray, 
                                          n_rows: np.ndarray, 
                                          n_cols: np.ndarray):
        """
        Generate benchmark configurations according to the cartesian product between all input parameter lists.
        Parameters:
            sparsities (np.ndarray): 1D array of sparsity values to benchmark.
            stack_sizes (np.ndarray): 1D array of stack sizes to benchmark.
            n_rows (np.ndarray): 1D array of number of rows to benchmark.
            n_cols (np.ndarray): 1D array of number of columns to benchmark.
        """ 
        if sparsities.ndim != 1 or stack_sizes.ndim != 1 or n_rows.ndim != 1 or n_cols.ndim != 1:
            raise ValueError("All input arrays must be one dimensional.")
        if len(n_rows) != len(n_cols):
            raise ValueError("Arrays 'n_rows' and 'n_cols' must be arrays of equal size.")
        
        # Create SparseMatrixConfig objects according to cartesian product between 'sparsities', 'stack_sizes', 'row_col_pairs'  
        cfg_shape = (len(sparsities), len(stack_sizes), len(n_rows))
        row_col_pairs = np.vstack((n_rows, n_cols)).T
        self.matrix_cfgs = np.array( [ [ [SparseMatrixConfig(sp, ss, nr, nc) for (nr, nc) in row_col_pairs] for ss in stack_sizes] for sp in sparsities])
        assert self.matrix_cfgs.shape == cfg_shape, "Shape mismatch in generated matrix configurations."
        assert self.matrix_cfgs.dtype == np.object_, f"Output type should be object"
        
        self.results = { name : np.empty(shape=cfg_shape, dtype=object) for name in self.kernels.keys() } 
        
        self.sparsities = sparsities
        self.stack_sizes = stack_sizes
        self.n_rows = n_rows
        self.n_cols = n_cols
        
        self.cartesian = True
    
    def verify_correctness_all_kernels(self, golden: Kernel=Kernel.alex, idx: tuple = None): 
        """
        Compares the dense output matrices to verify correctness of all kernel imlementations. If at least one kernel implementation is wrong, the program exits.
        
        Params: 
            idx (tuple): Index of matrix configuration for which to test. If none is specified, an index is chosen at random.
        Returns: 
            
        """
        if idx is None: 
            i = np.random.randint(arr.size)
            idx = np.unravel_index(i, self.matrix_cfgs.shape)
            
        cfg = self.matrix_cfgs[idx]
        coo_matrix = CooMatrix(cfg)
        coo_matrix.make_uniform(sorted=False)
        dense_matrices = {}
        
        # Compute output for all kernels
        for name, wrapper in self.kernels.items():
            if name is Kernel.sol:
                continue
            
            dense_matrix = cp.empty(shape=(cfg.stack_size, cfg.n_rows, cfg.n_cols), dtype=cp.complex128)
            kernel_wrapper = wrapper(cfg)
            kernel_wrapper.run(coo_matrix, dense_matrix)
            dense_matrices[name] = dense_matrix
        
        # Compare output matrices
        golden = dense_matrices[golden]
        are_outputs_equal = { name : cp.all(golden == dense).item() for name, dense in dense_matrices.items()}
        for name, is_equal in are_outputs_equal.items():
            if not is_equal:
                print(f"Error: Output for kernel {name} is not equal to kernel {golden}")
                
        # Exit if any mismatch
        if not all(are_outputs_equal.values()):
            exit(1)
        else:
            print(f"Success: All kernel outputs match for config idx={idx}, sparsity={cfg.sparsity}, stack_size={cfg.stack_size}, n_rows={cfg.n_rows}, n_cols={cfg.n_cols}")
        
    
    def run_single(self, idx: tuple, verbose=False):
        """
        Run all kernels + speed-of-light estimation for a single matrix configuration specified by idx.
        
        Params: 
            idx (tuple): Index to select matrix configuration within self.matrix_cfg
        Side effects:
            Stores instances of class Result() in self.results[all_kernels][idx]
        """    
        # Free all unused blocks inside cupys's memory pool
        mem_pool = cp.get_default_memory_pool()
        mem_pool.free_all_blocks()
        
        if self._is_gpu_gmem_large_enough(idx) and self._no_int32_overflow_dense_matrix(idx): 
            cfg = self.matrix_cfgs[idx]
            coo_matrix = CooMatrix(cfg)
            coo_matrix.make_uniform(sorted=False)
            
            for name, wrapper in self.kernels.items():
                if verbose: 
                    print(f"\trunning '{name.value}'", flush=True)
                if name is Kernel.sol: 
                    t_sol = self.estimate_speed_of_light_ms(idx)
                    cpu_times_ms = np.full(shape=(self.n_repeat,), fill_value=t_sol, dtype=np.float64)
                    gpu_times_ms = np.full(shape=(self.n_repeat,), fill_value=t_sol, dtype=np.float64)
                    self.results[name][idx] = Result(cpu_times_ms, gpu_times_ms)
                else:
                    kernel_wrapper = wrapper(cfg)
                    cpu_times_ms = np.empty(shape=(self.n_repeat,), dtype=np.float64)
                    gpu_times_ms = np.empty(shape=(self.n_repeat,), dtype=np.float64)
                    
                    # Warmup runs
                    for _ in range(self.n_warmup):
                        dense_matrix = cp.empty(shape=(cfg.stack_size, cfg.n_rows, cfg.n_cols), dtype=cp.complex128)
                        kernel_wrapper.run(coo_matrix, dense_matrix)
                        del dense_matrix
                        flush_GPU_L2_cache()
                    
                    # Timed runs
                    for i in range(self.n_repeat):
                        dense_matrix = cp.empty(shape=(cfg.stack_size, cfg.n_rows, cfg.n_cols), dtype=cp.complex128)
                        results_s = benchmark(kernel_wrapper.run, args=(coo_matrix, dense_matrix), n_repeat=1, n_warmup=0)
                        del dense_matrix
                        flush_GPU_L2_cache()
                        cpu_times_ms[i] = results_s.cpu_times[0] * 1000
                        gpu_times_ms[i] = results_s.gpu_times[0] * 1000
                        
                    self.results[name][idx] = Result(cpu_times_ms, gpu_times_ms)
                    cp.cuda.runtime.deviceSynchronize()
            del coo_matrix  
        else:
            if verbose:
                print(f"\tskipping idx={idx} due to insufficient GPU memory or int32 overflow risk.", flush=True)
            cpu_times_ms = np.full(shape=(self.n_repeat,), fill_value=np.nan, dtype=np.float64)
            gpu_times_ms = np.full(shape=(self.n_repeat,), fill_value=np.nan, dtype=np.float64)
            for name in self.kernels.keys():  
                self.results[name][idx] = Result(cpu_times_ms, gpu_times_ms)
    
    def run_all(self, verbose=False):
        for idx, cfg in np.ndenumerate(self.matrix_cfgs):
            if (verbose):
                print(f"\nRunning Benchmark {ravel_idx(idx, self.matrix_cfgs.shape)+1}/{np.prod(self.matrix_cfgs.shape)}:", flush=True)
                print(f"\tidx={idx}\tsparsity={cfg.sparsity}\tstack_size={cfg.stack_size}\tn_rows={cfg.n_rows}\tn_cols={cfg.n_cols}", flush=True)
            self.run_single(idx, verbose=verbose)
            
            
    def _is_gpu_gmem_large_enough(self, idx: tuple) -> bool:
        cfg = self.matrix_cfgs[idx]
        
        size_rows = cfg.nnz_per_block * np.dtype(np.int32).itemsize
        size_cols = size_rows
        size_values = cfg.stack_size * cfg.nnz_per_block * np.dtype(np.complex128).itemsize
        size_dense = cfg.stack_size * cfg.n_rows * cfg.n_cols * np.dtype(np.complex128).itemsize
        
        required_mem = size_rows + size_cols + size_values + size_dense
        
        free_mem, total_mem = cp.cuda.runtime.memGetInfo()
        
        print(f"\tRequired GPU memory: {required_mem / 1e9:.2f} GB, Free GPU memory: {free_mem / 1e9:.2f} GB, 95% of free GPU memory: {0.95*free_mem / 1e9:.2f} GB")
        
        return 0.95*free_mem >= required_mem
    
    def _no_int32_overflow_dense_matrix(self, idx: tuple): 
        cfg = self.matrix_cfgs[idx]
        return cfg.stack_size * cfg.n_rows * cfg.n_cols <= 2**31-1
    
    def estimate_speed_of_light_ms(self, idx: tuple) -> float:
        """
        Estimate the theoretical lower bound on execution time (speed of light) in miliseconds as:
            t_sol = t_mem_transfer = (bytes_load + bytes_store) / bandwidth
        This execution time model is heavily simplified and holds best for large input sizes. 
            
        Parameters:
            idx (tuple): Index of the configuration in matrix_cfgs.
            unit (str): Unit of the returned value. Possible values are "ms", "us" and "ns". Default is "us".
        Returns:
            float: Estimated speed of light in the specified unit.
        """
        cfg = self.matrix_cfgs[idx]

        dev_prop = cp.cuda.Device().attributes
        mem_clock_rate_khz = dev_prop['MemoryClockRate']
        mem_bus_width_bytes = dev_prop['GlobalMemoryBusWidth'] // 8 
        mem_bandwidth_bytes_per_ms = mem_bus_width_bytes * mem_clock_rate_khz * 2  # DDR
        
        n_bytes_load = 2 * cfg.nnz_per_block * np.dtype(np.int32).itemsize + cfg.stack_size * cfg.nnz_per_block * np.dtype(np.complex128).itemsize
        n_bytes_store = cfg.stack_size * cfg.n_rows * cfg.n_cols * np.dtype(np.complex128).itemsize
        
        t_sol_ms = (n_bytes_load + n_bytes_store) / mem_bandwidth_bytes_per_ms
        print("\t\tmem_clock_rate_khz:", mem_clock_rate_khz, ", mem_bus_width_bytes:", mem_bus_width_bytes, ", Memory bandwidth (GB/s):", mem_bandwidth_bytes_per_ms / 1e6, ", estimated t_sol (ns):", t_sol_ms * 1e6)

        return t_sol_ms
    
    
    def plot_heatmap_all(self, reduce="mean", save=True):
        out_dir = None
        if save == True:
            time_stamp = datetime.now().strftime("date-%d-%m-%Y-time-%H-%M")
            out_dir = f"results_{time_stamp}"
        
        # Plot all gpu times vs. speed-of-light
        for kernel_name in self.results.keys():
            if kernel_name == Kernel.sol:
                continue
            else:
                self.plot_heatmap(kernel=kernel_name, 
                                  baseline=Kernel.sol, 
                                  plot_cpu_time=False, 
                                  plot_gpu_time=True,
                                  reduce=reduce,
                                  out_dir=out_dir)
                
        # Plot all cpu times (except speed-of-light) vs. alex_baseline
        for kernel_name in self.results.keys():
            if kernel_name == Kernel.alex or kernel_name == Kernel.sol:
                continue
            else:
                self.plot_heatmap(kernel=kernel_name, 
                                  baseline=Kernel.alex,
                                  plot_cpu_time=True,
                                  plot_gpu_time=False, 
                                  reduce=reduce,
                                  out_dir=out_dir)
    
        
    def plot_heatmap(self, 
                     kernel: Kernel,
                     baseline: Kernel,
                     plot_cpu_time: bool, 
                     plot_gpu_time: bool,
                     reduce="mean", 
                     out_dir: str=None):
        
        if self.cartesian == False:
            raise ValueError("Benchmark.plot_heatmap() can only be invoked for bechmarks created via Benchmark.create_configs_cartesian.")
        
        if not plot_cpu_time and not plot_gpu_time:
            print("Nothing to plot.")
            return
        
        # Reduce results; compute speedup; plot heatmaps
        if plot_cpu_time:
            kernel_cpu = np.vectorize(lambda result: result.reduce_cpu(reduce))(self.results[kernel])
            baseline_cpu = np.vectorize(lambda result: result.reduce_cpu(reduce))(self.results[baseline])
            assert kernel_cpu.shape == baseline_cpu.shape, "Shape mismatch between kernel and baseline results."
            speedup_cpu = kernel_cpu / baseline_cpu
            
            out_name = f"speedup_cpu_{kernel.name}_over_{baseline.name}_reduce_{reduce}.png"
            cbarlabel = f"speedup {kernel.name}/{baseline.name}"
            self._plot_heatmap(speedup_cpu, out_dir, out_name, cbarlabel=cbarlabel)
            
        if plot_gpu_time: 
            kernel_gpu = np.vectorize(lambda result: result.reduce_gpu(reduce))(self.results[kernel])
            baseline_gpu = np.vectorize(lambda result: result.reduce_gpu(reduce))(self.results[baseline])
            assert kernel_gpu.shape == baseline_gpu.shape, "Shape mismatch between kernel and baseline results."
            speedup_gpu = kernel_gpu / baseline_gpu
            
            out_name = f"speedup_gpu_{kernel.name}_over_{baseline.name}_reduce_{reduce}.png"
            cbarlabel = f"speedup {kernel.name}/{baseline.name}"
            self._plot_heatmap(speedup_gpu, out_dir, out_name, cbarlabel=cbarlabel)
        

    def _plot_heatmap(self, 
                      speedup: np.ndarray, 
                      out_dir: str, 
                      out_name: str, 
                      cbarlabel: str):
        
        ma_speedup = np.ma.masked_invalid(speedup)
        
        # Build a red→white→green diverging colormap centered at 1
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "red_white_green",
            [
                (0.0, "#8b0000"),   # dark red
                (0.4, "#ff6666"),   # red
                (0.5, "white"),       # center
                (0.6, "#66ff66"),   # green
                (1.0, "#006400"),   # dark green
            ]       
        )
        
        vmin = ma_speedup.min()
        vmax = ma_speedup.max()
        
        # Symmetrize around 1.0
        max_dev = max(abs(vmin - 1.0), abs(vmax - 1.0))
        norm = mcolors.TwoSlopeNorm(vcenter=1.0, vmin=1.0 - max_dev, vmax=1.0 + max_dev)
        
        plt_n_cols = len(self.sparsities)
        plt_n_rows = 1
        # todo: redo this do dynamically scale width and heigth according to how many elements there are on the axis
        fig_width = 4 * plt_n_cols 
        fig_height = 4 * plt_n_rows
        fig, axes = plt.subplots(plt_n_rows, plt_n_cols, figsize=(fig_width, fig_height), squeeze=False)

        for i, sparsity in enumerate(self.sparsities):
            ax = axes.flat[i]
            speedup = ma_speedup[i, :, :]
            annot_matrix = np.vectorize(format_number)(speedup)
            
            sns.heatmap(
                speedup,
                ax=ax,
                cmap=cmap, 
                norm=norm,
                cbar=True,
                annot=annot_matrix,            
                fmt="",             
                annot_kws={"fontsize": 8},)
            
            
            ax.set_xlabel("(n_rows, n_cols)")
            ax.set_xticks(ticks = np.arange(len(self.n_rows)) + 0.5, 
                          labels = list(zip(self.n_rows.tolist(), self.n_cols.tolist())), 
                          rotation = 45, 
                          ha = "right", 
                          rotation_mode = "anchor")
            
            ax.set_ylabel("stack_size")
            ax.set_yticks(ticks = np.arange(len(self.stack_sizes)) + 0.5, 
                          labels = self.stack_sizes, 
                          rotation = 0, 
                          ha = "right", 
                          rotation_mode = "anchor")
            
            ax.set_title(f"sparsity={sparsity:.2f}")


        plt.tight_layout()
        plt.show()
        
        # Save output
        if out_dir is not None:
            os.makedirs(out_dir, exist_ok=True)
            fig.savefig(f"{out_dir}/{out_name}", dpi=300)   
     
     
     
           
    def _plot_heatmap_gpt(self, speedup: np.ndarray, out_dir: str, out_name: str):

        speedups = np.ma.masked_invalid(speedup)

        # ---- Centered red → white → green colormap ----
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "red_white_green",
            [
                (0.0, "#8b0000"),
                (0.4, "#ff6666"),
                (0.5, "white"),
                (0.6, "#66ff66"),
                (1.0, "#006400"),
            ]
        )

        vmin = speedups.min()
        vmax = speedups.max()

        # symmetric around 1
        max_dev = max(abs(vmin - 1.0), abs(vmax - 1.0))
        norm = mcolors.TwoSlopeNorm(vcenter=1.0, vmin=1.0 - max_dev, vmax=1.0 + max_dev)

        # ---- subplot layout ----
        n_plots = len(self.sparsities)
        n_cols = 2
        n_rows = divCeil(n_plots, n_cols)

        # scale figure size based on matrix size
        cell_h, cell_w = speedups.shape[-2:]
        base = 0.25  # size per cell
        fig_width = max(6, n_cols * cell_w * base)
        fig_height = max(3, n_rows * cell_h * base)

        fig, axes = plt.subplots(n_rows, n_cols,
                                figsize=(fig_width, fig_height),
                                squeeze=False)

        axes_flat = axes.flatten()

        # ---- plot each heatmap ----
        for idx, (ax, sparsity_level) in enumerate(zip(axes_flat, self.sparsities)):

            if idx >= n_plots:
                ax.axis("off")
                continue

            heat = speedups[idx]

            sns.heatmap(
                heat,
                ax=ax,
                cmap=cmap,
                norm=norm,
                cbar=False,         # shared colorbar later
                annot=True,
                fmt=".2f",
                annot_kws={"fontsize": 8}
            )

            ax.set_title(f"sparsity={sparsity_level:.2f}", fontsize=11)
            ax.set_xlabel("stack_size")
            ax.set_ylabel("(n_rows, n_cols)")

            ax.set_xticks(np.arange(len(self.stack_sizes)) + 0.5)
            ax.set_xticklabels(self.stack_sizes, rotation=45, ha="right")

            # Label rows with tuple (n_rows, n_cols)
            row_labels = list(zip(self.n_rows.tolist(), self.n_cols.tolist()))
            ax.set_yticks(np.arange(len(row_labels)) + 0.5)
            ax.set_yticklabels(row_labels)

        # ---- shared colorbar ----
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)

        # plt.tight_layout()
        plt.subplots_adjust(hspace=0.35, wspace=0.25)
        plt.show()

        # ---- save ----
        if out_dir is not None:
            os.makedirs(out_dir, exist_ok=True)
            fig.savefig(f"{out_dir}/{out_name}", dpi=300)

    
    