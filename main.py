import cupy as cp
import numpy as np

from benchmark import *


def main():
    device_id = 0
    cp.cuda.Device(device_id).use()
    print("\nUsing GPU:", device_id)
    print("CuPy version", cp.__version__)
    print("CuPy local runtime version:", cp.cuda.get_local_runtime_version())
    print("CuPy runtime version:", cp.cuda.runtime.runtimeGetVersion())
    
    n_warmup = 2
    n_repeat = 10
    benchmark = Benchmark(n_warmup, n_repeat, device_id)
    
    sparsities = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
    stack_sizes = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048])
    n_rows = np.array([16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
    n_cols = np.array([16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
    benchmark.generate_matrix_configs_cartesian(sparsities, stack_sizes, n_rows, n_cols)
    
    print("Checking correctness...")
    test_idx = (0, 0, 0)
    benchmark.verify_correctness_all_kernels(idx=test_idx)

    print("Running all benchmarks...")
    benchmark.run_all(verbose=True)
    
    print("Plotting all results")
    benchmark.plot_heatmap_all()

    print("Done.")


if __name__ == "__main__":
    main()