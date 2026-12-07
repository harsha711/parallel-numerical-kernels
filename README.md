# Parallel & Distributed Numerical Kernels

Dense and sparse linear-algebra kernels in C, CUDA and Spark, optimized from single-core baselines up to multi-node MPI, and measured on the NCSU ARC cluster. Built for CSC 548 (Parallel Systems), Fall 2026.

| Project | What it is | Headline result |
|---|---|---|
| [`gemm/`](gemm/) | FP32 matrix multiply: cache tiling → OpenMP → AVX2/FMA micro-kernel → MPI SUMMA | **529.9 GFLOP/s** on one 16-core node at N=2048 (naive baseline: 0.321). **1.80 TFLOP/s** on 16 ranks at N=6144 |
| [`spmv-mpi/`](spmv-mpi/) | Distributed sparse matrix-vector multiply: `MPI_Allgatherv` vs. a sparse point-to-point exchange of only the needed `x` entries | Up to **3.15× faster** than Allgather at 16 ranks; communication volume cut 3.4×–349× depending on the matrix |
| [`spmv-node/`](spmv-node/) | Node-level SpMV: OpenMP over CSR and ELL with row- and nonzero-balanced partitioning, plus AVX2 gather/FMA kernels | Shows when partitioning, padding and the memory system (not lane count) bound performance |
| [`spmv-cuda/`](spmv-cuda/) | GPU SpMV in CUDA: CSR scalar (thread per row), CSR vector (warp per row, `__shfl_down_sync` reduction) and column-major ELL, with Nsight Compute profiling and a DRAM roofline on an RTX 4060 Ti | Best kernel on each large matrix reaches **85–94%** of the 288 GB/s DRAM peak; no single kernel wins, and row-length variation predicts warp efficiency |
| [`spmv-spark/`](spmv-spark/) | SpMV in Apache Spark (PySpark RDDs): shuffle `join` on the column key vs. a broadcast of `x`, partition and core sweeps, and a cost ladder against native code | Broadcast removes the 75–189 MiB join shuffle and is **1.7–5.4× faster** than join at 16 cores; Spark stays 503–22,383× slower than 16-thread OpenMP on the same node |

Each project has a full report with methods, plots and limitations: [GEMM](gemm/report/report.md), [distributed SpMV](spmv-mpi/report/report.md), [node-level SpMV](spmv-node/report/report.md), [CUDA SpMV](spmv-cuda/report/report.md) and [Spark SpMV](spmv-spark/report/report.md).

## GEMM highlights

- **Micro-kernel:** a register-blocked 4×16 AVX2/FMA kernel keeps eight `__m256` accumulators for C across the whole k loop. Each step makes two B vector loads and four A broadcasts per eight FMAs (0.75 loads per FMA), using 11 of 16 ymm registers so nothing spills.
- **Threading:** OpenMP over collapsed C tiles with dynamic scheduling, so each thread owns its output tile and needs no atomics. 71.9% parallel efficiency at 16 threads.
- **Distributed:** stationary-C SUMMA with row and column communicators (`MPI_Comm_split`) and blocking panel broadcasts, running the AVX2 kernel locally with 4 OpenMP threads per rank.
- **Analysis:** perf counters, a STREAM-bounded roofline, and a measured 1.75× slowdown from cache-set conflicts at power-of-two strides.

| Stage (N=2048, 16-core Xeon Silver 4110 node) | GFLOP/s |
|---|---:|
| Naive `ijk` (provided baseline) | 0.321 |
| Cache-tiled, tile 96 | 10.067 |
| OpenMP, 16 threads | 99.039 |
| AVX2/FMA, 16 threads | 529.861 |

These are medians of 5 runs (3 for naive), built with gcc 12.4 `-O3` (plus `-march=native` for the SIMD kernel). Each run times a single call; sustained over about 2 s, the SIMD kernel measures about 484 GFLOP/s (see the report, §10).

## Authorship

The course provided the harnesses: matrix I/O, partitioning, timing, correctness checks and the naive baselines. Each project's README marks the files I wrote:

- `gemm/src/gemm_tiled.c`, `gemm_omp.c`, `gemm_simd.c`, `gemm_mpi.c`
- `spmv-mpi/src/spmv_mpi_allgather.c`, `spmv_mpi_sparse.c`
- `spmv-node/src/spmv_omp_csr.c`, `spmv_omp_ell.c`, `spmv_simd_csr.c`, `spmv_simd_ell.c`
- `spmv-cuda/src/spmv-cuda-scalar.cu`, `spmv-cuda-vector.cu`, `spmv-cuda-ell.cu`
- `spmv-spark/spmv-spark.py` (the three SpMV functions; the rest of the harness is provided)

I also wrote the cluster job scripts, the analysis and plotting code, and the reports.

## Building

Each C directory builds with `make` (needs gcc with OpenMP, and Open MPI for the MPI targets); `spmv-cuda/` also needs the CUDA toolkit (`nvcc`); `spmv-spark/` needs Python 3.11, Java and PySpark 3.5 (see its README). The SpMV projects read SuiteSparse matrices, which aren't included; download them into `matrices/` as described in each project's README.
