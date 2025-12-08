import cupy as cp

_flush_L2_kernel = cp.RawKernel(
    r"""
    extern "C" __global__
    void flush_L2_kernel(
        int* __restrict__ A, 
        int* __restrict__ B,
        int n
    ) {
        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        int grid_stride = blockDim.x * gridDim.x;
        
        for (int i = tid; i < n; i += grid_stride)
        {
            B[i] = A[i];
        }
    }
    """, 
    "flush_L2_kernel", 
    options=("-std=c++20",),
)


_alex_kernel = cp.RawKernel(
    r"""
        #include <cupy/complex.cuh>
        extern "C" __global__
        void alex_kernel(
            complex<double>* block,
            int* rows,
            int* cols,
            complex<double>* data,
            int stack_size,
            int stack_stride,
            int nnz_per_block,
            int n_rows,
            int n_cols,
            int block_start,
            int row_offset,
            int col_offset
        ) {
            int tid = blockIdx.x * blockDim.x + threadIdx.x;
            int nnz_total = stack_size * nnz_per_block;

            if (tid < nnz_total) {
                int stack_idx = tid / nnz_per_block;
                int stack_start = stack_idx * stack_stride;
                int nnz_idx = tid % nnz_per_block + block_start;
                int block_size = n_rows * n_cols;

                int row = rows[nnz_idx];
                int col = cols[nnz_idx];

                block[stack_idx * block_size + (row - row_offset) * n_cols + (col - col_offset)] = data[stack_start + nnz_idx];
            } 
        }
    """,
    "alex_kernel",
    options=("-std=c++20",),
)


_min_gmem_loads_kernel = cp.RawKernel(
    r"""
        #include <cupy/complex.cuh>
        extern "C" __global__ 
        void min_gmem_loads_kernel(
            complex<double>* __restrict__ block,
            const int* __restrict__ rows,
            const int* __restrict__ cols,
            const complex<double>* __restrict__ data,
            int stack_size,             
            int stack_stride,           
            int nnz_per_block,
            int n_rows, 
            int n_cols,
            int block_start,
            int row_offset,
            int col_offset
        ) {
            int tid = blockIdx.x * blockDim.x + threadIdx.x;
            
            if (tid < nnz_per_block)
            {
                int row = rows[block_start + tid] - row_offset;
                int col = cols[block_start + tid] - col_offset; 
                
                // Potential problem: loop count not known at compile time
                #pragma unroll
                for (int s = 0; s < stack_size; s++)
                {
                    complex<double> val = data[block_start + s * stack_stride + tid];
                    block[(s * n_rows * n_cols) + (row * n_cols) + (col)] = val;
                }
            }
        }
    """,
    "min_gmem_loads_kernel",
    options=("-std=c++20",),
)


_alex_fused_kernel = cp.RawKernel(
    r"""
        #include <cupy/complex.cuh>
        #include <cooperative_groups.h>
        namespace cg = cooperative_groups;

        extern "C" __global__
        void alex_fused_kernel(
            complex<double>* block,
            int* rows,
            int* cols,
            complex<double>* data,
            int stack_size,
            int stack_stride,
            int nnz_per_block,
            int n_rows,
            int n_cols,
            int block_start,
            int row_offset,
            int col_offset
        ) 
        {
            auto grid = cg::this_grid();
            int tid = blockIdx.x * blockDim.x + threadIdx.x;
            int nnz_total = stack_size * nnz_per_block;
            
            int grid_stride = gridDim.x * blockDim.x;
            int out_block_size = n_rows * n_cols * stack_size;

            // Do grid-stride loop over output block to initialize output block to zero
            for (int i = tid; i < out_block_size; i += grid_stride)
            {
                block[i] = complex<double>(0.0, 0.0);
            }
            
            // Signal arrive on asynchronous barrier
            auto token = grid.barrier_arrive();

            // Proceed with independent work -> Load row, col, data from gmem; compute out_idx
            if (tid < nnz_total)
            {
                int stack_idx = tid / nnz_per_block;
                int stack_start = stack_idx * stack_stride;
                int nnz_idx = tid % nnz_per_block + block_start;
                int row = rows[nnz_idx];
                int col = cols[nnz_idx];
                complex<double> val = data[stack_start + nnz_idx];
                
                int block_size = n_rows * n_cols;
                int out_idx = stack_idx * block_size + (row - row_offset) * n_cols + (col - col_offset);
                
                // Hard point of synchronization
                grid.barrier_wait(std::move(token));
                
                block[out_idx] = val;
            }
            else {
                // Hard point of synchronization
                grid.barrier_wait(std::move(token));
            }
        }
    """,
    "alex_fused_kernel",
    options=("-std=c++20",),
    backend='nvcc',
    enable_cooperative_groups=True,
)


_min_gmem_loads_fused_kernel = cp.RawKernel(
    r"""
        #include <cupy/complex.cuh>
        #include <cooperative_groups.h>
        namespace cg = cooperative_groups;
        
        extern "C" __global__
        void min_gmem_loads_fused_kernel(
            complex<double>* block,
            int* rows,
            int* cols,
            complex<double>* data,
            int stack_size,
            int stack_stride,
            int nnz_per_block,
            int n_rows,
            int n_cols,
            int block_start,
            int row_offset,
            int col_offset
        ) {
            int tid = threadIdx.x + blockIdx.x * blockDim.x;
            cg::grid_group grid = cg::this_grid();

            int grid_stride = gridDim.x * blockDim.x;
            int out_block_size = n_rows * n_cols * stack_size;

            // Do grid-stride loop over output block to initialize output block to zero
            for (int i = tid; i < out_block_size; i += grid_stride)
            {
                block[i] = complex<double>(0.0, 0.0);
            }

            // Asynchronous barrier among entire grid
            auto token = grid.barrier_arrive();

            // Proceed with independnet work here -> load row, col + X vals from global memory
            if (tid < nnz_per_block)
            {
                int r = rows[block_start + tid] - row_offset;
                int c = cols[block_start + tid] - col_offset;
                complex<double> val_0 = data[block_start + tid];

                // Hard point of sync here -> from this point on, we know all elements of array 'block' are set to 0
                grid.barrier_wait(std::move(token));

                // Proceed with regular implementation
                block[r * n_cols + c] = val_0;

                for (int s = 1; s < stack_size; s++)
                {
                    complex<double> val = data[block_start + s * stack_stride + tid];
                    block[s * n_rows * n_cols + r * n_cols + c] = val;
                }
            }
            else 
            {
                grid.barrier_wait(std::move(token));
            }
        } 
    """, 
    "min_gmem_loads_fused_kernel",
    options=("-std=c++20",),
    backend='nvcc',
    enable_cooperative_groups=True,
)