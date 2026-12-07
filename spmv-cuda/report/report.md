# HW3 - SpMV on the GPU with CUDA

**Name:** Harsha Vardhan Puvvadi  
**Unity ID:** hpuvvad  
**Measurement node:** ARC c40, NVIDIA GeForce RTX 4060 Ti 16 GB + AMD EPYC 7302P

## Abstract

This report evaluates three CUDA SpMV kernels on the six SuiteSparse matrices. CSR with one thread per row (scalar), CSR with one warp per row and a `__shfl_down_sync` reduction (vector), and column-major ELL with one thread per row. All 108 timed GPU configurations (3 kernels × 6 matrices × 6 block sizes) and all 54 repeat runs passed the harness check, with the largest relative L2 error being $4.59\times10^{-7}$. No single kernel wins. Scalar is fastest on the four matrices with short rows (`roadNet-CA`, `D6-6`, `dictionary28`, and, tied with ELL, `bfly`), vector is fastest on the two matrices with about 97 nonzeros per row (`pkustk14`, `Ga3As3H12`), and ELL is fastest only on `bfly`, where it has no padding. Nsight Compute counters show that the variation of row lengths within each warp predicts scalar-kernel warp efficiency closely (31% on `Ga3As3H12` to 100% on `bfly`). With an arithmetic intensity about 300× below the GPU's ridge point, no kernel can be compute-bound, but only some of them reach the bandwidth roof. The best kernel on each large matrix, and ELL on all three large matrices, moves DRAM data at 85–94% of the 288 GB/s theoretical peak. The mismatched pairs (scalar on long rows, vector on short rows) reach only 10–46%, because idle lanes, latency and load-request count limit them before DRAM does. Against single-core CSR, the GPU is 23–69× faster on kernel time alone. Against the best OpenMP CSR on the same node's 16-core CPU, the advantage shrinks to 1.1–4.2×. Once the per-call PCIe transfers of `x` and `y` are included, the GPU is slower than OpenMP on every matrix.

<a id="sec-1"></a>

## 1. Methods

### Hardware and software

All measurements were made in one interactive allocation (job 322317) on ARC node **c40**. The configuration below was captured at run time by `nvidia-smi`, `lscpu`, `nvcc --version` and a CUDA device-properties query. The memory type, the theoretical bandwidth and the PCIe rate are computed or taken from the vendor specification [[1]](#ref-1):

| Component  | Specification                                                                                   |
| ---------- | ----------------------------------------------------------------------------------------------- |
| GPU        | NVIDIA GeForce RTX 4060 Ti, Ada Lovelace (compute capability 8.9), 34 SMs, 16 GB GDDR6          |
| GPU memory | 128-bit bus, 9001 MHz memory clock, 32 MB L2; **288 GB/s** theoretical (9001 MHz × 2 × 128 bit) |
| Host link  | PCIe Gen 3 × 8 (`nvidia-smi`); 7.9 GB/s per direction theoretical (8 GT/s × 8 lanes × 128/130)  |
| CPU        | AMD EPYC 7302P, 16 cores / 32 threads                                                           |
| Software   | CUDA 13.4 (`nvcc -O3 -arch=sm_89`), driver 580.82, GCC for the harness                          |

The assignment mentions the V100 (~900 GB/s [[4]](#ref-4)) as an example. The RTX 4060 Ti partition was the ARC GPU node available for this assignment. All rooflines and percentages below therefore use the 4060 Ti's own limits.

Sustainable device bandwidth was measured with a small STREAM-style program on 1 GiB arrays, far larger than L2. Each test ran once as a warm-up and then 20 more times, and the best of those 20 runs gave **262 GB/s read**, 248 GB/s copy and 258 GB/s triad. The read figure is 91% of the theoretical 288 GB/s. The FP32 compute peak is $34\ \text{SMs}\times128\ \text{lanes}\times2\ \text{flop}\times2.535\ \text{GHz}=22.06$ TFLOP/s. The SM count, L2 size, memory clock and bus width were read from the device-properties query. The 128 FP32 lanes per SM and the 2.535 GHz rated boost clock come from NVIDIA's specification [[1]](#ref-1), which lists 4,352 CUDA cores ($34\times128$) and 22 shader TFLOPS for this card, because a run cannot measure them. `nvidia-smi` reports a 3.105 GHz maximum SM clock, but that is a cap rather than a sustained clock. Using it would move the ridge from 77 to 94 flop/byte, which changes no conclusion, because every kernel sits more than 300× below the ridge ([Section 4.3](#sec-4-3)).

### Datasets

The experiments use the six assigned matrices with no substitutes. The harness mirrors the stored triangle of symmetric files, so all statistics below describe the expanded matrix the kernels actually process. The row statistics were computed from the `.mtx` files with the same mirroring rule, and their nnz and $K$ match the harness output. ELL/CSR bytes is the ratio of the harness byte models for the two formats, $(12mK+4m)/(12\,\text{nnz}+8m)$ ([Section 4.3](#sec-4-3)).

| Matrix       |      Rows |        nnz | Mean nnz/row |   Std |   CV | Max row ($K$) | Rows < 32 nnz | ELL padding | ELL/CSR bytes |
| ------------ | --------: | ---------: | -----------: | ----: | ---: | ------------: | ------------: | ----------: | ------------: |
| dictionary28 |    52,652 |    178,076 |         3.38 |  4.48 | 1.32 |            38 |        99.98% |       91.1% |         9.47× |
| D6-6         |   120,576 |    146,880 |         1.22 |  1.62 | 1.33 |             6 |          100% |       79.7% |         3.36× |
| bfly         |    49,152 |    196,608 |         4.00 |     0 |    0 |             4 |          100% |        0.0% |         0.93× |
| roadNet-CA   | 1,971,281 |  5,533,214 |         2.81 |  1.01 | 0.36 |            12 |          100% |       76.6% |         3.55× |
| pkustk14     |   151,926 | 14,836,504 |        97.66 |  46.5 | 0.48 |           333 |          0.9% |       70.7% |         3.39× |
| Ga3As3H12    |    61,349 |  5,970,947 |        97.33 | 224.7 | 2.31 |         1,622 |         27.3% |       94.0% |        16.56× |

CV is the coefficient of variation, std/mean, of the row lengths. `D6-6` is the only rectangular matrix (23,740 columns), so the device `x` buffer is sized by `num_cols` and `y` by `num_rows`. 58% of its rows are empty.

### Measurement procedure

The harness times the kernel alone (A, x and y resident on the device) and, separately, one SpMV that also performs the H2D copy of `x` and the D2H copy of `y`. It picks about 3 s worth of iterations, capped at 800 (the harness's `TIME_LIMIT` and `MAX_ITER`). Each `spmv_cuda_kernel()` call launches the kernel and then calls `cudaDeviceSynchronize()`, so each timed iteration includes the launch and the synchronization. These add a floor of roughly 9 µs (the fastest block-256 median is 8.7 µs, [Table A1](#table-a1)) that dominates the three small matrices.

- **Sweep:** each kernel × matrix × block size ∈ {32, 64, 128, 256, 512, 1024}, one run each (108 runs).
- **Repeats:** block 256, three independent runs per kernel × matrix. Tables report the median. The max–min spread was below 0.1% for the three large matrices and at most 7.4% (vector `D6-6`) for the microsecond-scale ones.
- **CPU baselines** were run on the same node's EPYC 7302P: the provided sequential `spmv_csr` and an OpenMP CSR implementation at 1/8/16/32 threads with both a static row partition and a nonzero-balanced partition. All 48 OpenMP runs report `PASS` against the sequential result.
- **Nsight Compute** (`ncu` from CUDA 13.4) profiled one launch per configuration (all matrices at block 256, plus the full block sweep for `roadNet-CA` and `pkustk14`): warp execution efficiency, global-load sectors per request, DRAM bytes, L2 hit rate and achieved occupancy. Nsight flushes caches before the profiled launch, so its DRAM bytes are cold-cache numbers, whereas the harness loop runs warm.

### Sources of the numbers

Every measured number in this report comes from one of the measurements below. Ratios, percentages and speedups are computed from them, and the text gives the inputs where they are not in an adjacent table. Hardware limits that a run cannot measure are cited from vendor documentation [[1]](#ref-1)–[[4]](#ref-4). Appendix A tabulates the measured values that the text quotes but the main tables do not show.

| Quantity                                                       | Measured by                                                                                   |
| -------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| GPU kernel time, time with transfers, harness GB/s, setup time | the provided harness: block-size sweep (one run each) and block-256 repeats (median of three) |
| CPU times and harness GB/s                                     | the provided harness running `spmv_csr` and the OpenMP CSR                                    |
| Warp efficiency, sectors, requests, DRAM bytes, L2, occupancy  | Nsight Compute, one profiled launch per configuration (metrics below)                         |
| Row statistics, `warp_ineff`, ELL padding                      | row lengths counted from the `.mtx` files after symmetric mirroring                           |
| Sustainable device bandwidth                                   | a STREAM-style bandwidth benchmark                                                            |
| Clocks, PCIe link, SM count, L2 size, CPU model, compiler      | `nvidia-smi`, a CUDA device-properties query, `lscpu`, `nvcc --version`                       |

The Nsight Compute quantities are these metrics:

| Quantity in this report     | Nsight Compute metric                                                                                |
| --------------------------- | ---------------------------------------------------------------------------------------------------- |
| Warp execution efficiency   | `smsp__thread_inst_executed_per_inst_executed.ratio` / 32                                            |
| Sectors per load request    | `l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio`                               |
| Load requests / sectors     | `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` / `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` |
| DRAM bytes                  | `dram__bytes_read.sum` + `dram__bytes_write.sum`                                                     |
| DRAM throughput (% of peak) | `dram__throughput.avg.pct_of_peak_sustained_elapsed`                                                 |
| L2 hit rate                 | `lts__t_sector_hit_rate.pct`                                                                         |
| Achieved occupancy          | `sm__warps_active.avg.pct_of_peak_sustained_active`                                                  |
| Kernel time under Nsight    | `gpu__time_duration.sum`                                                                             |

<a id="sec-2"></a>

## 2. Kernel design

The three kernels differ only in how the rows of the matrix are divided among GPU threads:

| Kernel     | Who computes one row                            | Strength                                                | Weakness                                              |
| ---------- | ----------------------------------------------- | ------------------------------------------------------- | ----------------------------------------------------- |
| Scalar CSR | one thread                                      | no idle threads when rows are short                     | a warp waits for its longest row; reads are scattered |
| Vector CSR | one warp of 32 threads                          | neighbouring threads read neighbouring entries          | most of the 32 threads are idle when a row is short   |
| ELL        | one thread, with every row padded to length $K$ | every thread does the same work; reads are side by side | padding is real memory traffic                        |

**Scalar CSR (Task 1): one thread per row.** Each thread computes one entry `y[i]` as a sequential dot product over row $i$.

- The thread's global index $i=\texttt{blockIdx.x}\cdot\texttt{blockDim.x}+\texttt{threadIdx.x}$ is its row.
- It reads `row_ptr[i]` and `row_ptr[i+1]` to find the row's nonzeros, accumulates `vals[k] * x[col_idx[k]]` in a register, and writes `y[i]` once.
- Launch: $\lceil m/B\rceil$ blocks of $B$ threads. The guard `i < num_rows` skips the extra threads in the last block.

**Vector CSR (Task 2): one warp per row.** The 32 threads of a warp split a row between them, then add up their partial sums.

- `row = global_tid / 32` selects the row. `lane = threadIdx.x % 32` is the thread's position within the warp.
- Lane $j$ handles nonzeros $j, j+32, j+64, \ldots$ of the row. At each step, the 32 lanes read 32 consecutive `vals` and `col_idx` entries, so the loads are coalesced.
- Five `__shfl_down_sync(0xffffffff, sum, offset)` steps (offset 16, 8, 4, 2, 1) combine the partial sums, and lane 0 writes `y[row]`.
- Launch: $\lceil m/(B/32)\rceil$ blocks, which is $32m$ threads rather than $m$.
- The bounds check is on `row`, which all 32 lanes share, so a warp either exits as a whole or continues as a whole. That makes the full-mask shuffle safe. The harness only accepts block sizes that are multiples of 32, which the lane arithmetic requires.

**ELL (Task 3): one thread per row, on a padded layout.** Every row is padded to the length of the longest row, $K$. All threads then run the same number of iterations, and neighbouring threads read neighbouring addresses.

- Setup builds ELL from CSR on the host: $K=$ `csr_max_row_len(A)`, with entry $(i,k)$ stored at $k\cdot m+i$ (column-major). Padding slots stay `col_idx = 0`, `val = 0.0f` from `calloc`. Setup uploads the two $mK$ arrays and frees the host copy.
- Thread $i$ runs exactly $K$ iterations of `vals[k*m + i] * x[col_idx[k*m + i]]` with no padding test, because a padded slot adds exactly $0.0f\cdot x[0]$.
- Offsets and sizes use `size_t`, so $m\cdot K$ and the byte counts cannot overflow an `int` on larger matrices. For `Ga3As3H12`, $mK$ is 99.5 M slots, and the resulting 796 MB ELL ($8mK$ bytes) fit on the 16 GB card without difficulty.
- A failed host allocation or `cudaMalloc` reports the requested size and returns nonzero. The stats report `max_row_len = K` and `ell_slots = m·K`, which the harness verified on every run.

**Interface.** All three files keep the six-function interface. `spmv_cuda_setup()` performs every `cudaMalloc` and the one-time upload of A, wrapped in `CUDA_TRY`. It also stores the launch configuration in the stats. `spmv_cuda_h2d()`/`spmv_cuda_d2h()` copy only `x` (`num_cols` floats) and `y` (`num_rows` floats). `spmv_cuda_kernel()` only launches, checks `cudaGetLastError()`, and synchronizes. The void functions cannot return an error code, so a failed transfer or launch prints the CUDA error and exits rather than producing a silently wrong answer. `setup` sets `*ctx` before its first allocation, so teardown can free whatever was allocated if a later call fails.

ELL conversion and upload cost 387 ms in setup for `Ga3As3H12` and 302 ms for `pkustk14`, against 172–202 ms for the CSR kernels on the same two matrices (harness setup time, [Table A1](#table-a1)). No setup in the block-size sweep took less than 142 ms, even for the 2–3 MB matrices. That floor is most likely CUDA context creation on the first `cudaMalloc`.

<a id="sec-3"></a>

## 3. GPU behavior: divergence, coalescing and block size

This section uses four GPU terms:

- **Warp.** The GPU runs threads in groups of 32 called warps. The 32 threads of a warp execute the same instruction at the same time.
- **Divergence.** When the threads of a warp need different numbers of loop iterations, the warp keeps running until its slowest thread finishes, and the threads that finished early sit idle. _Warp execution efficiency_ is the average fraction of the 32 lanes that do useful work per instruction.
- **Coalescing.** Memory is delivered in 32-byte _sectors_. If a warp's 32 threads read 32 consecutive 4-byte values (128 bytes), the warp needs only 4 sectors. If every thread reads from a different place, it can need up to 32. _Sectors per request_ measures this: 4 is perfect, 32 is the worst case.
- **Occupancy.** The fraction of an SM's 48 warp slots that hold active warps. More resident warps let the SM hide memory latency by switching to a warp whose data has already arrived.

Unless stated otherwise, the counters in this section come from Nsight Compute and the times from the harness, both at block size 256.

<a id="sec-3-1"></a>

### 3.1 Row-length variation within each warp predicts divergence

**Idea.** If 31 threads of a warp finish their short rows quickly but one thread has a long row, the other 31 sit idle until it finishes. In the scalar kernel, each warp handles 32 consecutive rows, and it runs until its longest row is done. Divergence should therefore depend only on how row lengths vary within each group of 32 rows. If that is true, warp efficiency can be predicted from the matrix file alone, before running anything on the GPU.

**Prediction.** The prediction counts how much of this idle time the row lengths imply. For each group of 32 consecutive rows, the warp performs $32\times$ (longest row) lane-iterations, but only the sum of the 32 row lengths is useful work. With $\ell_i$ the length of row $i$, summed over all warps:

$$\text{warp\_ineff}=\frac{\sum_{\text{warps } w}32\cdot\max_{i\in w}\ell_i}{\sum_i \ell_i}.$$

A value of 1 means no divergence. Two examples:

- 32 rows of 4 entries each: $32\cdot4/128=1$, nothing is wasted.
- One row of 64 entries and 31 rows of 1 entry: $32\cdot64/95\approx21.6$, so only about 1 lane in 22 does useful work.

The predicted efficiency is $1/\text{warp\_ineff}$.

**Measurement.** Nsight Compute reports how many of the 32 lanes were active, on average, for each executed instruction. Dividing by 32 gives the measured efficiency. The model counts only iterations of the loop over a row's entries and leaves out every other instruction, so it is approximate. The code before and after the loop runs with all lanes active, which should push the measurement slightly above the prediction when rows are short.

**What is predicted for each kernel.** The same Nsight metric is measured for all three kernels, but the formula is computed only for scalar, because it models one thread per row:

- **Scalar:** predicted efficiency $=1/\text{warp\_ineff}$, compared with the measurement. This is the test.
- **ELL:** no formula is needed. Every ELL thread runs exactly $K$ iterations, so it should measure about 100% whatever the row lengths. It serves as a control.
- **Vector:** measured only. One warp handles one row, so "the longest row in a group of 32" does not apply. Its idle lanes come from rows shorter than 32 entries instead, as discussed after the table.

<a id="fig-1"></a>

![Fig. 1: Predicted vs measured warp execution efficiency at block 256. The prediction uses only row lengths. A point on the dashed line means perfect agreement.](figures/warp_eff_predicted.png)

Predicted values (scalar only) are computed from the row lengths; all measured values are from Nsight Compute.

| Matrix       |   CV | warp_ineff | Predicted (scalar) | Measured (scalar) | Measured (vector) | Measured (ELL) |
| ------------ | ---: | ---------: | -----------------: | ----------------: | ----------------: | -------------: |
| bfly         |    0 |       1.00 |               100% |            100.0% |             51.3% |         100.0% |
| pkustk14     | 0.48 |       1.40 |                71% |             69.2% |             82.1% |         100.0% |
| roadNet-CA   | 0.36 |       1.49 |                67% |             58.9% |             49.6% |         100.0% |
| D6-6         | 1.33 |       2.70 |                37% |             48.0% |             65.3% |         100.0% |
| dictionary28 | 1.32 |       3.12 |                32% |             39.8% |             57.3% |         99.97% |
| Ga3As3H12    | 2.31 |       3.38 |                30% |             30.8% |             81.4% |         99.97% |

**Results.** The prediction matches the scalar measurement to within about 11 points on every matrix, so scalar divergence is a property of the matrix. Efficiency runs from 31% on `Ga3As3H12`, whose rows average 97 entries but reach 1,622, to 100% on `bfly`, where every row has four entries. On the short-row matrices `D6-6` and `dictionary28` the measurement sits a little above the prediction, as expected. `roadNet-CA` is an exception: its rows are short too, but it measures 59% against 67% predicted. The model leaves out the instructions outside the entry loop; which of them pull `roadNet-CA` below the prediction was not isolated. Only the spread _within each warp_ matters, which is why `warp_ineff` predicts better than the matrix-wide CV: `roadNet-CA` has a lower CV than `pkustk14` (0.36 vs 0.48) but also a lower efficiency (59% vs 69%). ELL measures about 100% everywhere, at the cost of padding ([Section 4.1](#sec-4-1)).

**The vector kernel.** Each vector warp handles one row, so there is no divergence between rows. Its problem on short rows is different: most lanes have nothing to do. On `roadNet-CA`, only about 3 of the 32 lanes have work in the loop. Its measured 49.6% is that high only because the shuffle reduction and the address arithmetic run with all lanes. On the long-row matrices most lanes have work, and vector reaches 81–82%.

<a id="sec-3-2"></a>

### 3.2 Coalescing

**Idea.** Memory is delivered in 32-byte sectors. When a warp's 32 lanes read 32 neighbouring 4-byte values, they share 4 sectors. When they read scattered addresses, each lane can need its own sector, up to 32. More sectors means more memory transactions for the same useful data. How many sectors a warp needs depends only on how far apart neighbouring lanes' addresses are, and each kernel's access pattern fixes that before anything runs.

**Prediction.** For the reads of the matrix itself (`vals` and `col_idx`):

- **Scalar:** neighbouring lanes read from neighbouring rows, a whole row apart, so their reads are usually scattered. On long rows a request should touch about one sector per active lane, up to 32. On `bfly`'s 4-entry rows, two lanes share each sector, which gives about 16.
- **Vector:** the 32 lanes read 32 consecutive entries of one row, usually one 128-byte run: about 4 sectors. On rows shorter than 32 entries most lanes load nothing, so the count drops below 4.
- **ELL:** the $k$-th entries of 32 consecutive rows are stored side by side, so the lanes read one 128-byte run: about 4 sectors.

The `x[col]` reads are different: they go wherever the column indices point, so whether they coalesce depends on the matrix, not the kernel. They are usually scattered, but nearby columns can share sectors.

**Measurement.** Nsight Compute reports the average number of sectors per global-load request. It mixes every load in the kernel, including `row_ptr` and `x[col]`, so it can only be compared with the prediction approximately. [Figure 2](#fig-2) shows it next to warp efficiency, because idle lanes load nothing and so lower the count.

<a id="fig-2"></a>

![Fig. 2: Warp execution efficiency (left) and 32-byte sectors per load request (right), block 256. 4 sectors is perfect coalescing and 32 is the worst case. Values below 4 mean idle lanes. All counts include the x[col] reads.](figures/ncu_divergence_coalescing.png)

**Results.**

- **Scalar does not coalesce.** On `pkustk14` each load request touches **20.3 sectors** instead of 4. Its warp efficiency is 69%, so roughly 22 of the 32 lanes are active at a time, and a fully scattered load would touch about 22 sectors; the measurement agrees. On `bfly` the measurement is 14.7, against the predicted 16.
- **ELL coalesces.** It measures **4.1–5.9 sectors per request** on five matrices, close to the predicted 4. The excess most likely comes from the `x[col]` reads. On `bfly` it rises to 8.4, most likely because the butterfly column pattern scatters those reads.
- **Vector coalesces on long rows.** It measures 5.7 on `pkustk14`, close to the predicted 4. On the short-row matrices it measures only 1.3–1.7. That is not better than perfect: 29 of its 32 lanes are idle and load nothing.

**What poor coalescing costs.** If every extra sector went to DRAM, scalar would move several times more data than vector. It does not. On `pkustk14`:

|                                   |   scalar |   vector | scalar / vector |
| --------------------------------- | -------: | -------: | --------------: |
| Global load requests              |   2.04 M |   2.15 M |           0.95× |
| Sectors fetched by those requests |   41.5 M |   12.2 M |            3.4× |
| L2 hit rate                       |    72.8% |    17.5% |                 |
| DRAM read + write                 | 123.0 MB | 121.5 MB |           1.01× |
| DRAM throughput (% of peak)       |    47.3% |    96.7% |                 |
| Kernel time (harness)             | 0.928 ms | 0.451 ms |           2.06× |

All rows except kernel time are from Nsight Compute.

Scalar fetches 3.4× as many sectors for about the same number of requests, yet both kernels move the same DRAM bytes and scalar's L2 hit rate is four times higher. That suggests the extra sectors come from L2: the 28 unused bytes of each sector a scalar lane fetches are the next seven entries of its own row, which it reads in its next seven steps. The cost is then the cache traffic itself, which most likely keeps scalar from requesting data fast enough to use more than 47% of DRAM bandwidth (vector: 97%), so it takes 2.06× as long.

**Conclusion.** Scalar CSR does not coalesce on long rows: it touches about 20 sectors per request instead of 4. On this GPU, the large L2 stops that from wasting DRAM bandwidth, but scalar is still about 2× slower on `pkustk14`, most likely because of the extra cache traffic. Vector and ELL coalesce their matrix reads. The `x[col]` reads depend on the matrix's column pattern in every kernel.

<a id="sec-3-3"></a>

### 3.3 Which CSR kernel wins depends on row length, not variance alone

**Idea.** Scalar loses lanes to divergence ([Section 3.1](#sec-3-1)) and does not coalesce long rows ([Section 3.2](#sec-3-2)). Vector removes the waiting between different rows in one warp and coalesces its reads, but it spends a whole warp on every row. A partial last group of entries still leaves lanes idle: a row of $\ell<32$ entries keeps only $\ell$ of the 32 lanes busy. Every row also pays for a five-step reduction.

**Prediction.** Vector should win only when rows are long enough to fill its warp.

- **Short rows (`roadNet-CA`, `dictionary28`, `D6-6`, `bfly`, 1–4 entries per row):** about 9 in 10 of vector's lanes are idle in the loop. That is worse than scalar's divergence, even on `dictionary28` and `D6-6`, where scalar's predicted efficiency is only 32–37% ([Section 3.1](#sec-3-1)). Scalar should win.
- **Long rows (`pkustk14`, `Ga3As3H12`, about 97 entries per row):** vector's lanes are mostly busy and its reads coalesce, while scalar diverges and touches about 20 sectors per request. Vector should win, unless scalar already saturates DRAM.

**Measurement.** Kernel times from the harness at block 256, and Nsight's warp efficiency, sectors per request and DRAM throughput for the two contrast matrices. [Figure 3](#fig-3) plots the scalar/vector time ratio against `warp_ineff`.

<a id="fig-3"></a>

![Fig. 3: Ratio of scalar to vector kernel time (above 1: vector faster) against the row-length divergence statistic, block 256.](figures/variance_vs_kernel.png)

**Results.** The prediction holds on all six matrices.

- **Short rows:** scalar wins on all four, by 2.2× on `dictionary28`, 4.7× on `D6-6` and 4.6× on `roadNet-CA`, and by 2.9× on `bfly`, where it ties with ELL ([Section 4.1](#sec-4-1)). How badly a matrix diverges makes no difference here: `dictionary28` and `D6-6` diverge almost as badly as `Ga3As3H12` (`warp_ineff` 3.1 and 2.7, against 3.4), and vector still loses.
- **Long rows:** vector wins by 2.06× on `pkustk14` and 2.27× on `Ga3As3H12`.

The contrast matrices show the mechanism:

|                                          | roadNet-CA (2.8 nnz/row, CV 0.36) | pkustk14 (97.7 nnz/row, CV 0.48) |
| ---------------------------------------- | --------------------------------: | -------------------------------: |
| scalar time                              |                      **0.262 ms** |                         0.928 ms |
| vector time                              |            1.206 ms (4.6× slower) |       **0.451 ms** (2.1× faster) |
| ELL time                                 |                          0.772 ms |                         1.670 ms |
| scalar warp efficiency / sectors per req |                       58.9% / 7.6 |                     69.2% / 20.3 |
| vector warp efficiency / sectors per req |                      49.6% / 1.35 |                      82.1% / 5.7 |
| scalar / vector DRAM throughput (% peak) |                     95.3% / 18.6% |                    47.3% / 96.7% |

Times are from the harness; efficiency, sectors and DRAM throughput are from Nsight Compute.

- On `roadNet-CA`, scalar already uses 95% of DRAM bandwidth, so better coalescing has nothing left to gain. Vector only adds 32× as many threads and a reduction per row, and uses only 19% of DRAM bandwidth.
- On `pkustk14`, scalar's scattered reads hold DRAM to 47%, and vector brings it up to 97%.

**Conclusion.** What decides the winner is the mean row length compared with the warp width of 32. With short rows, one warp per row leaves most lanes idle and loses, even on badly diverging matrices. With about 97 entries per row, the warp is full, its reads coalesce, and vector wins by about 2×.

<a id="sec-3-4"></a>

### 3.4 Block size

An SM hides memory latency by switching between resident warps: while one warp waits for its data, another runs. Block size changes how many warps can be resident at once. An Ada SM (compute capability 8.9) holds at most 48 warps and 24 blocks [[2]](#ref-2), so very small and very large blocks leave part of it unused:

- A 32-thread block is one warp, and 24 blocks fill only 24 of the 48 warp slots, so occupancy is at most 50%.
- A 1,024-thread block is 32 warps and fits only once per SM, so occupancy is at most 67%.
- Blocks of 64–512 threads can fill all 48 slots.

The occupancy measured by Nsight Compute follows these limits: 43–49% at block 32, 78–96% at 64–512, and 50–65% at 1,024 ([Figure 5](#fig-5), [Table A4](#table-a4)). [Figure 4](#fig-4) and [Figure 6](#fig-6) show what that does to bandwidth and time. Their times are from the block-size sweep, which has one run per block size ([Table A3](#table-a3)).

<a id="fig-4"></a>

![Fig. 4: Effective bandwidth (harness byte model) versus block size for the two contrast matrices. Dashed: 288 GB/s theoretical peak; dotted: 262 GB/s measured.](figures/block_sweep_contrast.png)

<a id="fig-5"></a>

![Fig. 5: Achieved occupancy (Nsight Compute) versus block size.](figures/ncu_occupancy_block.png)

<a id="fig-6"></a>

![Fig. 6: Kernel-only time versus block size for all six matrices.](figures/block_sweep_all.png)

- **Vector is sensitive on short rows.** On the short-row matrices, block 32 makes it 1.9–2.7× slower than its best block, and block 1,024 makes it 1.5–1.6× slower. On `roadNet-CA` it takes 2.23 ms at block 32 against 1.17 ms at block 128. With most lanes idle, vector is most likely limited by memory latency, which needs many resident warps to hide. On the long-row matrices, where DRAM bandwidth limits it instead, it changes by less than 3% across all block sizes.
- **Scalar and ELL hardly change.** Between blocks 64 and 512 they vary by at most 12% (scalar on `dictionary28` and `pkustk14`), and by under 0.5% on `roadNet-CA`. A likely reason is that each thread issues enough independent loads to keep DRAM busy once occupancy is about 80% or higher.
- **Grid size does not matter by itself.** From block 64 to block 512 the number of blocks drops 8× (scalar on `roadNet-CA`: 30,802 to 3,851 blocks) with no change in time. The work is set by the number of threads, one per row, not by how they are grouped into blocks. In strong-scaling terms, time reaches a plateau once blocks of at least about 64 threads keep occupancy near 80%.

**Conclusion.** Occupancy explains most of the block-size effect, but not all of it: [Section 6](#sec-6) lists two cases it does not explain. Any block of 64–512 threads keeps occupancy at 78–96%, and scalar and ELL barely change in that range. Only vector on short rows is sensitive, losing 1.5–2.7× at blocks of 32 or 1,024. The recommended block size is 128 or 256 threads, which are within about 3% of the best block for vector everywhere and within about 9% for scalar and ELL.

<a id="sec-4"></a>

## 4. Performance and roofline

<a id="sec-4-1"></a>

### 4.1 Scalar vs vector vs ELL

No kernel wins everywhere. [Figure 7](#fig-7) and the table below compare the three kernels on every matrix.

<a id="fig-7"></a>

![Fig. 7: Kernel time (log scale, block-256 median of three runs) and effective bandwidth per matrix. Bars above the DRAM peak are explained in Section 4.3.](figures/kernel_compare.png)

Times are block-256 medians of three harness runs.

| Matrix       | Scalar (ms) | Vector (ms) |   ELL (ms) | Fastest      | Notes                                    |
| ------------ | ----------: | ----------: | ---------: | ------------ | ---------------------------------------- |
| dictionary28 |  **0.0116** |      0.0257 |     0.0184 | scalar       | ELL pays 91% padding, vector idles lanes |
| D6-6         |  **0.0092** |      0.0436 |     0.0114 | scalar       | 1.2 nnz/row; vector is 4.7× slower       |
| bfly         |      0.0087 |      0.0252 | **0.0087** | scalar = ELL | no padding; both at the launch floor     |
| roadNet-CA   |   **0.262** |       1.206 |      0.772 | scalar       | DRAM-saturated; ELL moves 3.1× the bytes |
| pkustk14     |       0.928 |   **0.451** |      1.670 | vector       | long rows fill the warp                  |
| Ga3As3H12    |       0.426 |   **0.188** |      3.315 | vector       | ELL is 17.7× slower: 94% padding         |

- **The CSR winner follows row length**, as [Section 3.3](#sec-3-3) showed: scalar on the four short-row matrices, vector on the two long-row matrices.
- **On the large matrices, ELL's time follows its bytes.** All three kernels are limited by memory, not arithmetic ([Section 4.3](#sec-4-3)), so ELL should be slower than the best CSR kernel by roughly its "ELL/CSR bytes" ratio from [Section 1](#sec-1). This cost is paid in GPU memory on every SpMV, not over PCIe: the matrix is uploaded once in setup, and the per-call transfers of `x` and `y` are the same size for all three kernels. The DRAM bytes measured by Nsight Compute and the times agree:
    - On `roadNet-CA`, ELL moves 205 MB against scalar's 65.5 MB (3.1×; byte model 3.55×) and takes 2.95× longer.
    - On `pkustk14`, ELL moves 408 MB against vector's 121.5 MB (3.4×; byte model 3.39×) and takes 3.7× longer.
    - On `Ga3As3H12`, ELL moves 809 MB against vector's 49.5 MB (16.3×; byte model 16.56×) and takes 17.7× longer.
- **On the small matrices, ELL loses much less.** Their data fits in the 32 MB L2 and their times sit near the launch floor. On `dictionary28` ELL is only 1.6× slower than scalar, despite a 9.47× byte ratio. On `bfly`, where ELL has no padding, it ties with scalar.

ELL is not slow because it uses the hardware badly. It is the most hardware-efficient kernel: about 100% warp efficiency, 4–6 sectors per request, and 87–96% of peak on Nsight's `dram__throughput` counter ([Table A2](#table-a2)). Every padded slot, however, is a real load of `val` and `col_idx`, whatever it contributes to the result.

**Conclusion.** Each kernel wins where its thread mapping fits the matrix: scalar on short rows, vector on long rows, and ELL only where there is no padding (`bfly`). ELL's perfect warp efficiency and coalescing do not make up for padding, because for these memory-limited kernels time follows the number of bytes moved.

<a id="sec-4-2"></a>

### 4.2 Speedup over the CPU baseline

**Without transfers, the GPU beats both CPU baselines on every matrix. Once each call's transfers of `x` and `y` are included, the best OpenMP CSR beats the GPU on every matrix.**

$S=T_{\text{cpu}}/T_{\text{gpu}}$. There are two CPU baselines, both measured on the same node: the sequential CSR (`spmv_csr`, one core), and the best OpenMP CSR over {1, 8, 16, 32} threads × {row, nnz} partitions. The best OpenMP configuration was 32 threads with the nnz partition on `pkustk14`, `Ga3As3H12` and `roadNet-CA`; 32 threads with the row partition on `D6-6`; 16 threads with the row partition on `dictionary28`; and 16 threads with the nnz partition on `bfly`.

<a id="fig-8"></a>

![Fig. 8: GPU speedup over single-core CSR (left) and the best OpenMP CSR (right). Solid bars: kernel only; hatched: including the H2D copy of x and D2H copy of y. Log scale; the line marks S = 1.](figures/speedup.png)

Best GPU kernel per matrix against the best OpenMP CSR. GPU times are block-256 medians of three harness runs. [Table A6](#table-a6) adds the sequential baseline and the transfer share.

| Matrix       | Best GPU kernel | GPU kernel (ms) | GPU + transfers (ms) | Best OpenMP (ms) | Speedup, kernel only | Speedup with transfers |
| ------------ | --------------- | --------------: | -------------------: | ---------------: | -------------------: | ---------------------: |
| dictionary28 | scalar          |          0.0116 |                0.122 |           0.0353 |                3.03× |                  0.29× |
| D6-6         | scalar          |          0.0092 |                0.161 |           0.0390 |                4.22× |                  0.24× |
| bfly         | ELL             |          0.0087 |                0.111 |           0.0252 |                2.90× |                  0.23× |
| roadNet-CA   | scalar          |           0.262 |                2.831 |            0.635 |                2.42× |                  0.22× |
| pkustk14     | vector          |           0.451 |                0.747 |            0.489 |                1.08× |                  0.65× |
| Ga3As3H12    | vector          |           0.188 |                0.312 |            0.222 |                1.18× |                  0.71× |

1. **Against one core**, the GPU wins by 23–69× on kernel time alone ([Table A6](#table-a6)). That follows the gap in bandwidth: about 260 GB/s on the GPU (bandwidth benchmark, [Section 1](#sec-1)) against 4.4–14.4 GB/s for one core in the harness model ([Table A5](#table-a5)).
2. **Against the full CPU socket**, the speedup is 1.1–4.2×. The GPU's peak bandwidth is only $288/204.8=1.4\times$ the EPYC 7302P's (eight DDR4-3200 channels [[3]](#ref-3)), but the speedup departs from that ratio in both directions:
    - On the long-row matrices it is only 1.08–1.18×. On `pkustk14` and `Ga3As3H12` the 32-thread nnz-partitioned OpenMP kernel reports 367 and 325 GB/s in the harness model ([Table A5](#table-a5)), above the CPU's 204.8 GB/s DRAM peak. That is consistent with its 128 MB of L3 [[3]](#ref-3) holding most of the 119 MB and 48 MB of CSR `vals` and `col_idx` ($8\,\text{nnz}$ bytes), which the GPU's 32 MB L2 cannot do.
    - On the short-row matrices it is 2.4–4.2×. There, OpenMP reaches only 70–129 GB/s in the harness model ([Table A5](#table-a5)), well below its 204.8 GB/s peak, so DRAM bandwidth is unlikely to be the main limit. On the three small matrices a likely limit is the cost of starting and synchronizing 16–32 threads for work that takes only tens of microseconds. `roadNet-CA`, at 0.635 ms, does not fit that explanation, and its cause was not isolated.
3. **With transfers, the GPU loses to OpenMP on every matrix.** Each call copies $4(n+m)$ bytes over PCIe Gen 3 × 8. Even at its theoretical 7.9 GB/s, the copies plus the kernel would take longer than the whole OpenMP SpMV on every matrix, and the real copies are slower still. For `roadNet-CA` the copies take 2.57 ms (harness time with transfers minus kernel time, [Table A1](#table-a1)), which is 6.1 GB/s from pageable host memory and ten times the kernel time. For the small matrices the two `cudaMemcpy` calls cost a fixed ~0.10–0.15 ms, 9–16× the kernel. The long-row matrices have the most work per transferred byte, so their transfer share is the lowest (40%).

**Conclusion.** A single SpMV called from host code is not worth offloading on this machine. The GPU pays off when `x` and `y` stay resident across many SpMVs, as in an iterative solver. There, the kernel-only column applies and the 796 MB `Ga3As3H12` ELL setup or the ~0.14 s context creation is amortized.

<a id="sec-4-3"></a>

### 4.3 GPU roofline

**Idea.** SpMV performs very little arithmetic for each byte it reads, so the GPU's arithmetic speed is not what limits it. The question is how well each kernel uses memory bandwidth. A roofline makes that precise: a kernel's speed is capped by the lower of the compute peak and memory bandwidth × arithmetic intensity (flops per byte).

**Prediction.** Using the byte model behind the harness's GB/s figure, $F=2\,\text{nnz}$ flops and $B_{CSR}=12\,\text{nnz}+8m$ bytes, CSR has $AI=2/(12+8/d)\approx0.11$–$0.17$ flop/byte, where $d$ is nnz per row. ELL has $AI=2\,\text{nnz}/(12mK+4m)$, as low as 0.010 for `Ga3As3H12`. The GPU ridge point is

$$I^*=\frac{22{,}060\ \text{GFLOP/s}}{288\ \text{GB/s}}=76.6\ \text{flop/byte},$$

so every kernel lies 300–7,600× to the left of the ridge. **No SpMV kernel here can be compute-bound.** The attainable ceiling is the bandwidth roof $288\cdot AI$, about 49 GFLOP/s at AI = 0.17. A kernel whose thread mapping fits its matrix should reach that roof. A mismatched pair from [Section 3.3](#sec-3-3), scalar on long rows or vector on short rows, should fall well below it.

**Measurement.** A roofline needs a byte count, and this section uses two:

- **Modeled bytes** (the harness byte model above) describe the algorithm's work: every nonzero reads its `vals`, `col_idx` and `x` entries, whatever the caches do.
- **Measured DRAM bytes** (Nsight Compute) describe hardware use: what actually crossed the memory bus. They are 0.64–0.80× of the model at block 256 ([Table A2](#table-a2)), mainly because `x` (at most 7.9 MB) is largely reused in L2 instead of re-read.

Only measured DRAM bytes can be compared with the 288 GB/s peak. [Figure 9](#fig-9) uses them to show how close each kernel gets to the hardware limit. [Figure 10](#fig-10) uses modeled bytes, which is what the harness GB/s reports, and its rates can exceed the peak.

<a id="fig-9"></a>

![Fig. 9: Roofline on Nsight Compute DRAM bytes (block 256, one cold-cache launch). Left: full roofline with the 22.1 TFLOP/s compute ceiling and the ridge at 76.6 flop/byte. Right: zoom on the SpMV region. Dashed: 288 GB/s theoretical; dotted: 262 GB/s measured.](figures/roofline_dram.png)

DRAM MB is `dram__bytes_read` + `dram__bytes_write`, GFLOP/s is $2\,\text{nnz}$ / `gpu__time_duration`, and DRAM GB/s is DRAM MB / `gpu__time_duration`, all from Nsight Compute.

| Matrix     | Kernel | DRAM MB | AI (DRAM) | GFLOP/s | DRAM GB/s | % of 288 theoretical | % of 262 measured |
| ---------- | ------ | ------: | --------: | ------: | --------: | -------------------: | ----------------: |
| pkustk14   | vector |   121.5 |     0.244 |    66.0 |       270 |              **94%** |              103% |
| Ga3As3H12  | vector |    49.5 |     0.241 |    64.1 |       266 |              **92%** |              101% |
| roadNet-CA | scalar |    65.5 |     0.169 |    45.0 |       267 |              **93%** |              102% |
| roadNet-CA | ELL    |   204.9 |     0.054 |    14.5 |       268 |                  93% |              102% |
| pkustk14   | ELL    |   408.1 |     0.073 |    17.9 |       246 |                  85% |               94% |
| Ga3As3H12  | ELL    |   809.0 |     0.015 |     3.6 |       244 |                  85% |               93% |
| pkustk14   | scalar |   123.0 |     0.241 |    31.9 |       132 |                  46% |               50% |
| Ga3As3H12  | scalar |    50.3 |     0.237 |    26.3 |       111 |                  38% |               42% |
| roadNet-CA | vector |    65.7 |     0.169 |     8.8 |        52 |                  18% |               20% |

**Results.** The kernels fall into the two predicted groups:

- **Bandwidth-saturated (85–94% of theoretical peak):** vector on `pkustk14` and `Ga3As3H12`, scalar on `roadNet-CA`, and ELL on all three large matrices. This is consistent with a DRAM bandwidth limit: more bandwidth would most likely make them faster.
- **Latency- and request-limited (10–46% of peak):** scalar on `pkustk14` and `Ga3As3H12` (uncoalesced loads and divergent warps; 38–46%), and vector on `roadNet-CA` and the short-row matrices (most lanes idle; 10–21%). Their arithmetic intensity is just as low, but they leave most of the DRAM bandwidth unused. They are likely limited by memory _latency_ and the number of load requests they can keep in flight, so a better mapping is more likely to help than more bandwidth.

The three small matrices (9–44 µs per SpMV, [Table A1](#table-a1)) sit mostly on the launch-and-synchronize floor in the timed loop, so their per-launch DRAM percentages describe one cold-cache launch rather than the steady state.

The best kernel for each large matrix reaches 92–94% of theoretical DRAM bandwidth; Nsight's own `dram__throughput` counter agrees, at 95–97% of peak ([Table A2](#table-a2)). The few percent above the measured 262 GB/s are within the gap between a simple read benchmark and Nsight's counter-based measurement. ELL on the large matrices is also on the roof, but at very low intensity, so it moves data at high bandwidth while doing little useful work.

<a id="fig-10"></a>

![Fig. 10: Roofline with the harness byte model and warm caches (best block per point). Hollow markers are matrices whose working set fits in the 32 MB L2.](figures/roofline.png)

With modeled bytes and the warm timed loop ([Figure 10](#fig-10)), several points sit _above_ the 288 GB/s roof. For example, ELL on `dictionary28` reports 1,317 GB/s and vector on `pkustk14` reports 397 GB/s (block 256, [Table A1](#table-a1)). These numbers are not physical DRAM rates, for two reasons:

- the three small matrices (2–24 MB including ELL) stay resident in the 32 MB L2 across iterations;
- on the large matrices the model overcounts `x`. For vector on `pkustk14`, $397\times0.678$ (Nsight DRAM bytes / model bytes) $=269$ GB/s, which matches the Nsight figure.

**Conclusion.** No SpMV kernel can approach the compute peak, so DRAM bandwidth is the right measure. By that measure, the best kernel for each large matrix is within 6–8% of the theoretical peak, which is consistent with a DRAM bandwidth limit, so moving fewer bytes is the most promising way to speed it up. The mismatched kernel–matrix pairs reach only 10–46% of peak. They are likely limited by latency and request count, which a better thread mapping should help. Harness GB/s figures above the peak come from L2 reuse and the `x` overcount, not from real DRAM traffic.

<a id="sec-5"></a>

## 5. Per-matrix summary

One line per matrix. The supporting numbers are in Sections 3–4 and [Table A1](#table-a1)–[Table A2](#table-a2).

| Matrix       | Rows                            | Best kernel  | Why it wins                                 | What holds the others back                             |
| ------------ | ------------------------------- | ------------ | ------------------------------------------- | ------------------------------------------------------ |
| roadNet-CA   | 2.8 nnz/row, even lengths       | scalar       | reaches 93% of peak DRAM bandwidth          | vector: about 29 idle lanes per warp; ELL: 77% padding |
| pkustk14     | 97.7 nnz/row                    | vector       | full warps and coalesced reads, 94% of peak | scalar: 20 sectors per request; ELL: 71% padding       |
| Ga3As3H12    | 97.3 nnz/row, longest row 1,622 | vector       | full warps, handles uneven rows better      | scalar: 31% warp efficiency; ELL: 94% padding          |
| dictionary28 | 3.4 nnz/row, uneven lengths     | scalar       | rows too short to fill a warp               | vector: idle lanes; ELL: 91% padding                   |
| D6-6         | 1.2 nnz/row, 58% empty rows     | scalar       | rows too short to fill a warp               | vector: idle lanes (its worst case, 4.7× slower)       |
| bfly         | exactly 4 nnz/row               | scalar = ELL | no divergence and no padding                | vector: 28 of 32 lanes idle                            |

<a id="sec-6"></a>

## 6. Observed anomalies

1. **Scalar on `pkustk14` is fastest at block 32**, despite the lowest occupancy (49% vs 86% at 256): 0.851 vs 0.928 ms. Its L2 hit rate is also slightly higher at block 32 (75.6% vs 72.8%). Times are from the block-size sweep ([Table A3](#table-a3)), and occupancy and L2 hit rate from Nsight Compute ([Table A4](#table-a4)). Fewer resident warps issuing scattered, uncoalesced requests may reduce L1/L2 contention, but this experiment does not isolate the cause. The same trend appears for scalar on `Ga3As3H12` (0.400 vs 0.425 ms).
2. **ELL on `pkustk14`/`Ga3As3H12` is 4–9% faster at blocks 32 and 1024 than at block 64** in the block-size sweep ([Table A3](#table-a3)). On `pkustk14` its DRAM throughput is 93% of peak at block 1024 vs 84–88% at 64–256 (Nsight Compute, [Table A4](#table-a4)). The effect appears on both matrices, but the sweep has one run per block size, so it was not investigated further.
3. **Effective bandwidth above the hardware peak.** This happens in the harness numbers (up to 1,317 GB/s at block 256, [Table A1](#table-a1)) and in Nsight's best runs (270 GB/s vs the 262 GB/s benchmark, [Section 4.3](#sec-4-3)). The first comes from L2 residency and the `x` overcount ([Section 4.3](#sec-4-3)). The second is a 3% gap between two different measurement methods.
4. **CPU OpenMP above its DRAM peak.** On the two long-row matrices the 32-thread OpenMP CSR reports up to 367 GB/s ([Table A5](#table-a5)), above the EPYC's 204.8 GB/s, consistent with L3-resident data. This narrows the GPU's kernel-only advantage to 1.1–1.2× on those matrices.

<a id="sec-7"></a>

## 7. Conclusions and limits

1. **Choose the mapping by row length.** One thread per row wins when rows are shorter than a warp, which covers four of the six matrices. One warp per row wins when rows are long enough to fill it (about 97 nnz/row here): it coalesces the row and handles uneven row lengths better, as the assignment anticipated. ELL wins only without padding.
2. **Row-length variance within each warp predicts thread-per-row divergence** ([Figure 1](#fig-1)), and the uncoalesced scalar loads cost L2 requests rather than DRAM bytes on a GPU with a 32 MB L2.
3. **Block size matters mainly through occupancy.** 64–512 threads are equivalent for scalar and ELL. The latency-bound vector kernel needs 64–256 threads per block on short-row matrices. Avoid 32 and 1024 on Ada because of the 24-block and 1,536-thread SM limits.
4. **No kernel is compute-bound, but not every kernel is bandwidth-bound.** The best kernel per large matrix (and ELL on the large matrices) reaches 85–94% of peak DRAM bandwidth. That is consistent with a DRAM bandwidth limit, so for those the most promising speedup is moving fewer bytes, for example with 16-bit indices, a hybrid ELL+COO or SELL-C-σ format to remove padding, or reordering to improve `x` reuse. More compute would not help. The mismatched kernel/matrix pairs reach only 10–46% of peak, most likely because of latency and request count, and for them the fix is a better thread mapping (warp per row for long rows, thread per row for short ones), not more bandwidth.
5. **Offloading one SpMV does not pay on this node**, because PCIe Gen 3 × 8 transfers of `x` and `y` dominate. Keeping vectors resident gives a 23–69× speedup over one CPU core and 1.1–4.2× over the full 16-core socket.

## Appendix A. Measured values

<a id="table-a1"></a>

**Table A1. Harness results at block 256 (median of three runs).** Harness GB/s uses the byte model of [Section 4.3](#sec-4-3).

| Matrix         | Kernel | Kernel (ms) | With transfers (ms) | Setup (ms) | Harness GB/s |
| :------------- | :----- | ----------: | ------------------: | ---------: | -----------: |
| `dictionary28` | scalar |      0.0116 |               0.122 |        144 |          220 |
| `dictionary28` | vector |      0.0257 |               0.136 |        143 |           99 |
| `dictionary28` | ell    |      0.0184 |               0.128 |        149 |         1317 |
| `D6-6`         | scalar |      0.0092 |               0.161 |        144 |          295 |
| `D6-6`         | vector |      0.0436 |               0.200 |        144 |           63 |
| `D6-6`         | ell    |      0.0114 |               0.164 |        147 |          802 |
| `bfly`         | scalar |      0.0087 |               0.111 |        144 |          315 |
| `bfly`         | vector |      0.0252 |               0.127 |        146 |          109 |
| `bfly`         | ell    |      0.0087 |               0.111 |        145 |          294 |
| `roadNet-CA`   | scalar |      0.2619 |               2.831 |        155 |          314 |
| `roadNet-CA`   | vector |      1.2064 |               3.780 |        148 |           68 |
| `roadNet-CA`   | ell    |      0.7718 |               3.342 |        194 |          378 |
| `pkustk14`     | scalar |      0.9283 |               1.226 |        191 |          193 |
| `pkustk14`     | vector |      0.4511 |               0.747 |        202 |          397 |
| `pkustk14`     | ell    |      1.6698 |               1.966 |        302 |          364 |
| `Ga3As3H12`    | scalar |      0.4260 |               0.549 |        172 |          169 |
| `Ga3As3H12`    | vector |      0.1876 |               0.312 |        179 |          384 |
| `Ga3As3H12`    | ell    |      3.3148 |               3.440 |        387 |          360 |

<a id="table-a2"></a>

**Table A2. Nsight Compute at block 256 (one cold-cache launch).** DRAM/model is the measured DRAM bytes divided by the harness byte model. Metric names are in [Section 1](#sec-1).

| Matrix         | Kernel | Warp eff. | Sectors/req | L2 hit | DRAM MB | DRAM/model | DRAM % peak | Occupancy | Time (µs) |
| :------------- | :----- | --------: | ----------: | -----: | ------: | ---------: | ----------: | --------: | --------: |
| `dictionary28` | scalar |     39.8% |        6.18 |  50.5% |     1.9 |       0.72 |       60.1% |     86.3% |      11.1 |
| `dictionary28` | vector |     57.3% |        1.68 |  67.1% |     1.9 |       0.72 |       19.6% |     75.6% |      33.9 |
| `dictionary28` | ell    |    100.0% |        4.09 |  10.3% |    16.2 |       0.67 |       93.4% |     93.9% |      62.1 |
| `D6-6`         | scalar |     48.0% |        6.63 |  35.8% |     1.7 |       0.64 |       67.8% |     87.3% |       9.2 |
| `D6-6`         | vector |     65.3% |        1.27 |  71.0% |     1.7 |       0.64 |       10.2% |     74.7% |      60.7 |
| `D6-6`         | ell    |    100.0% |        4.46 |  14.1% |     5.9 |       0.64 |       90.3% |     88.7% |      23.3 |
| `bfly`         | scalar |    100.0% |       14.72 |  38.0% |     2.0 |       0.72 |       71.9% |     91.5% |       9.9 |
| `bfly`         | vector |     51.2% |        1.46 |  57.5% |     2.0 |       0.72 |       22.0% |     84.3% |      32.1 |
| `bfly`         | ell    |    100.0% |        8.42 |  40.6% |     1.8 |       0.70 |       76.4% |     89.9% |       8.4 |
| `roadNet-CA`   | scalar |     58.9% |        7.63 |  45.5% |    65.5 |       0.80 |       95.3% |     85.5% |     245.7 |
| `roadNet-CA`   | vector |     49.6% |        1.35 |  64.4% |    65.7 |       0.80 |       18.6% |     86.1% |    1259.3 |
| `roadNet-CA`   | ell    |    100.0% |        4.81 |  15.6% |   204.9 |       0.70 |       95.9% |     93.5% |     764.2 |
| `pkustk14`     | scalar |     69.2% |       20.33 |  72.8% |   123.0 |       0.69 |       47.3% |     86.5% |     929.4 |
| `pkustk14`     | vector |     82.1% |        5.69 |  17.5% |   121.5 |       0.68 |       96.7% |     85.5% |     449.4 |
| `pkustk14`     | ell    |    100.0% |        5.91 |  15.5% |   408.1 |       0.67 |       88.0% |     92.2% |    1658.0 |
| `Ga3As3H12`    | scalar |     30.8% |        8.87 |  64.1% |    50.3 |       0.70 |       39.5% |     55.2% |     454.8 |
| `Ga3As3H12`    | vector |     81.4% |        7.36 |  21.3% |    49.5 |       0.69 |       95.0% |     85.6% |     186.3 |
| `Ga3As3H12`    | ell    |    100.0% |        4.15 |  16.4% |   809.0 |       0.68 |       87.1% |     84.2% |    3320.8 |

<a id="table-a3"></a>

**Table A3. Kernel time (ms) across block sizes (block-size sweep, one run each).**

| Matrix         | Kernel |     32 |     64 |    128 |    256 |    512 |   1024 |
| :------------- | :----- | -----: | -----: | -----: | -----: | -----: | -----: |
| `dictionary28` | scalar | 0.0113 | 0.0119 | 0.0120 | 0.0121 | 0.0134 | 0.0122 |
| `dictionary28` | vector | 0.0571 | 0.0284 | 0.0250 | 0.0256 | 0.0266 | 0.0369 |
| `dictionary28` | ell    | 0.0199 | 0.0186 | 0.0186 | 0.0183 | 0.0185 | 0.0200 |
| `D6-6`         | scalar | 0.0115 | 0.0096 | 0.0093 | 0.0093 | 0.0092 | 0.0101 |
| `D6-6`         | vector | 0.1071 | 0.0552 | 0.0420 | 0.0433 | 0.0467 | 0.0682 |
| `D6-6`         | ell    | 0.0133 | 0.0118 | 0.0119 | 0.0114 | 0.0116 | 0.0123 |
| `bfly`         | scalar | 0.0093 | 0.0089 | 0.0091 | 0.0089 | 0.0092 | 0.0098 |
| `bfly`         | vector | 0.0657 | 0.0270 | 0.0246 | 0.0250 | 0.0260 | 0.0391 |
| `bfly`         | ell    | 0.0090 | 0.0086 | 0.0086 | 0.0090 | 0.0090 | 0.0096 |
| `roadNet-CA`   | scalar | 0.2644 | 0.2616 | 0.2615 | 0.2615 | 0.2626 | 0.2694 |
| `roadNet-CA`   | vector | 2.2308 | 1.1781 | 1.1717 | 1.2045 | 1.2684 | 1.9199 |
| `roadNet-CA`   | ell    | 0.7694 | 0.7722 | 0.7718 | 0.7718 | 0.7716 | 0.7702 |
| `pkustk14`     | scalar | 0.8509 | 0.8926 | 0.8909 | 0.9282 | 0.9887 | 1.0524 |
| `pkustk14`     | vector | 0.4579 | 0.4512 | 0.4512 | 0.4512 | 0.4510 | 0.4640 |
| `pkustk14`     | ell    | 1.6104 | 1.7147 | 1.7040 | 1.6703 | 1.6204 | 1.5606 |
| `Ga3As3H12`    | scalar | 0.4003 | 0.4087 | 0.4262 | 0.4253 | 0.4341 | 0.4451 |
| `Ga3As3H12`    | vector | 0.1923 | 0.1876 | 0.1876 | 0.1877 | 0.1884 | 0.1931 |
| `Ga3As3H12`    | ell    | 3.1921 | 3.3663 | 3.3512 | 3.3152 | 3.2806 | 3.2250 |

<a id="table-a4"></a>

**Table A4. Nsight Compute across block sizes for the two contrast matrices.**

| Matrix       | Kernel | Block | Occupancy | L2 hit | DRAM % peak | Time (µs) |
| :----------- | :----- | ----: | --------: | -----: | ----------: | --------: |
| `roadNet-CA` | scalar |    32 |     48.2% |  53.9% |       94.2% |       249 |
| `roadNet-CA` | scalar |    64 |     90.7% |  56.2% |       95.2% |       246 |
| `roadNet-CA` | scalar |   128 |     89.9% |  51.7% |       95.3% |       246 |
| `roadNet-CA` | scalar |   256 |     85.5% |  45.5% |       95.3% |       246 |
| `roadNet-CA` | scalar |   512 |     80.2% |  40.9% |       94.8% |       247 |
| `roadNet-CA` | scalar |  1024 |     52.0% |  32.7% |       91.0% |       257 |
| `roadNet-CA` | vector |    32 |     43.1% |  81.8% |       10.0% |      2345 |
| `roadNet-CA` | vector |    64 |     85.8% |  74.9% |       19.1% |      1233 |
| `roadNet-CA` | vector |   128 |     87.2% |  71.0% |       19.1% |      1225 |
| `roadNet-CA` | vector |   256 |     86.1% |  64.4% |       18.6% |      1259 |
| `roadNet-CA` | vector |   512 |     84.5% |  59.5% |       17.9% |      1310 |
| `roadNet-CA` | vector |  1024 |     60.0% |  55.6% |       11.7% |      2014 |
| `roadNet-CA` | ell    |    32 |     49.4% |  30.2% |       96.2% |       762 |
| `roadNet-CA` | ell    |    64 |     95.7% |  21.0% |       95.9% |       765 |
| `roadNet-CA` | ell    |   128 |     95.4% |  18.6% |       95.9% |       764 |
| `roadNet-CA` | ell    |   256 |     93.5% |  15.6% |       95.9% |       764 |
| `roadNet-CA` | ell    |   512 |     91.6% |  13.4% |       95.9% |       763 |
| `roadNet-CA` | ell    |  1024 |     61.3% |  11.9% |       96.0% |       763 |
| `pkustk14`   | scalar |    32 |     48.6% |  75.6% |       51.1% |       850 |
| `pkustk14`   | scalar |    64 |     87.2% |  75.9% |       49.3% |       891 |
| `pkustk14`   | scalar |   128 |     87.3% |  74.9% |       48.9% |       898 |
| `pkustk14`   | scalar |   256 |     86.5% |  72.8% |       47.3% |       929 |
| `pkustk14`   | scalar |   512 |     85.2% |  72.8% |       44.5% |       989 |
| `pkustk14`   | scalar |  1024 |     63.0% |  80.5% |       41.6% |      1058 |
| `pkustk14`   | vector |    32 |     47.9% |  29.4% |       94.7% |       459 |
| `pkustk14`   | vector |    64 |     91.5% |  24.3% |       96.7% |       449 |
| `pkustk14`   | vector |   128 |     90.5% |  21.8% |       96.7% |       449 |
| `pkustk14`   | vector |   256 |     85.5% |  17.5% |       96.7% |       449 |
| `pkustk14`   | vector |   512 |     77.6% |  14.7% |       96.7% |       449 |
| `pkustk14`   | vector |  1024 |     50.3% |  12.4% |       93.4% |       465 |
| `pkustk14`   | ell    |    32 |     48.9% |  22.2% |       91.9% |      1584 |
| `pkustk14`   | ell    |    64 |     92.2% |  24.3% |       84.1% |      1734 |
| `pkustk14`   | ell    |   128 |     91.8% |  21.7% |       84.7% |      1721 |
| `pkustk14`   | ell    |   256 |     92.2% |  15.5% |       88.0% |      1658 |
| `pkustk14`   | ell    |   512 |     93.5% |  12.0% |       91.0% |      1601 |
| `pkustk14`   | ell    |  1024 |     65.0% |   7.7% |       92.9% |      1567 |

<a id="table-a5"></a>

**Table A5. CPU baselines on the EPYC 7302P (harness timing).** GB/s uses the harness byte model.

| Matrix         | Sequential (ms) | Sequential GB/s | Best OpenMP     | OpenMP (ms) | OpenMP GB/s |
| :------------- | --------------: | --------------: | :-------------- | ----------: | ----------: |
| `dictionary28` |          0.5820 |             4.4 | 16 threads, row |      0.0353 |        72.5 |
| `D6-6`         |          0.4908 |             5.6 | 32 threads, row |      0.0390 |        69.9 |
| `bfly`         |          0.2035 |            13.5 | 16 threads, nnz |      0.0252 |       109.1 |
| `roadNet-CA`   |         18.0506 |             4.6 | 32 threads, nnz |      0.6349 |       129.4 |
| `pkustk14`     |         12.4807 |            14.4 | 32 threads, nnz |      0.4887 |       366.8 |
| `Ga3As3H12`    |          5.3644 |            13.4 | 32 threads, nnz |      0.2218 |       325.2 |

<a id="table-a6"></a>

**Table A6. GPU speedup over both CPU baselines (best GPU kernel per matrix, block-256 median of three runs).** $S=T_{cpu}/T_{gpu}$; "+ xfer" includes the H2D copy of `x` and the D2H copy of `y`.

| Matrix       | Best kernel | $T_{gpu}$ kernel (ms) | $T_{gpu}$ + transfer (ms) | Transfer share | $T_{seq}$ (ms) | $T_{omp}$ best (ms) | $S_{seq}$ kernel | $S_{seq}$ + xfer | $S_{omp}$ kernel | $S_{omp}$ + xfer |
| ------------ | ----------- | --------------------: | ------------------------: | -------------: | -------------: | ------------------: | ---------------: | ---------------: | ---------------: | ---------------: |
| dictionary28 | scalar      |                0.0116 |                     0.122 |            90% |          0.582 |              0.0353 |            50.0× |             4.8× |            3.03× |            0.29× |
| D6-6         | scalar      |                0.0092 |                     0.161 |            94% |          0.491 |              0.0390 |            53.2× |             3.0× |            4.22× |            0.24× |
| bfly         | ELL         |                0.0087 |                     0.111 |            92% |          0.204 |              0.0252 |            23.4× |             1.8× |            2.90× |            0.23× |
| roadNet-CA   | scalar      |                 0.262 |                     2.831 |            91% |          18.05 |               0.635 |            68.9× |             6.4× |            2.42× |            0.22× |
| pkustk14     | vector      |                 0.451 |                     0.747 |            40% |          12.48 |               0.489 |            27.7× |            16.7× |            1.08× |            0.65× |
| Ga3As3H12    | vector      |                 0.188 |                     0.312 |            40% |           5.36 |               0.222 |            28.6× |            17.2× |            1.18× |            0.71× |

## References

1. <a id="ref-1"></a>NVIDIA, GeForce RTX 4060 Family specifications (RTX 4060 Ti: 4,352 CUDA cores, 2.54 GHz boost clock, 22 shader TFLOPS, 128-bit memory interface). https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4060-4060ti/
2. <a id="ref-2"></a>NVIDIA, CUDA Programming Guide, Compute Capabilities, Table 30 "Device and Streaming Multiprocessor (SM) Information per Compute Capability" (compute capability 8.9: 24 resident blocks, 48 warps, 1,536 threads per SM). https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
3. <a id="ref-3"></a>AMD, AMD EPYC 7002 Series Processors data sheet, April 2020 (EPYC 7302P: 16 cores, 128 MB L3, eight DDR4-3200 memory channels, 204.8 GB/s theoretical memory bandwidth). https://www.amd.com/content/dam/amd/en/documents/products/epyc/amd-epyc-7002-series-datasheet.pdf
4. <a id="ref-4"></a>NVIDIA, NVIDIA Tesla V100 GPU Architecture whitepaper, 2017 (900 GB/s HBM2, 6 MB L2). https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf
