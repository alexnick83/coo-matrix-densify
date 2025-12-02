import cupy as cp
import numpy as np

from benchmark import *


def main():
    device_id = 0
    cp.cuda.Device(device_id).use()
    print("Using GPU:", device_id)
    
    n_warmup = 2
    n_repeat = 10
    benchmark = Benchmark(n_warmup, n_repeat, device_id)
    
    sparsities = np.array([0.5, 0.9])
    stack_sizes = np.array([1, 2, 63])
    n_rows = np.array([16, 32, 501])
    n_cols = np.array([16, 32, 502])
    benchmark.generate_matrix_configs_cartesian(sparsities, stack_sizes, n_rows, n_cols)
    
    print("\nChecking correctness...")
    test_idx = (1, 2, 2, 2)
    benchmark.verify_correctness_all_kernels(idx=test_idx)

    print("\nRunning all benchmarks...")
    benchmark.run_all()
    
    print("\nPlotting all results")
    benchmark.plot_all()

    print("\nDone.")


if __name__ == "__main__":
    main()