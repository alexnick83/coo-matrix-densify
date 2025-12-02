import cupy as cp

from benchmark import TestConfig
from data import make_data, make_rows_cols
from kernels import create_kernels, make_args
from benchmarking import check_equal, run_bench


def main():
    cfg = TestConfig()

    cp.cuda.Device(cfg.device_id).use()
    print("Using GPU:", cfg.device_id)

    data = make_data(cfg)
    rows, cols = make_rows_cols(cfg)

    alex_kernel, min_gmem_load_kernel = create_kernels(cfg)

    shape = (cfg.stack_size, cfg.n_rows, cfg.n_cols)
    args = make_args(cp.zeros(shape), rows, cols, data, cfg)

    print("\nChecking correctness...")
    if check_equal(alex_kernel, min_gmem_load_kernel, shape, args):
        print("CORRECT: Outputs are equal.")
    else:
        print("ERROR: Outputs differ!")
        exit(1)

    print("\nBenchmark: Alex kernel")
    print(run_bench(alex_kernel, shape, args))

    print("\nBenchmark: Min loads kernel")
    print(run_bench(min_gmem_load_kernel, shape, args))

    print("\nDone.")


if __name__ == "__main__":
    main()