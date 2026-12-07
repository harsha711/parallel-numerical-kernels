# HW4 - SpMV in Apache Spark

**Name:** Harsha Vardhan Puvvadi  
**Unity ID:** hpuvvad  
**Measurement node:** ARC c10, AMD EPYC 9115 (Spark `local[N]`)

## Abstract

This report evaluates SpMV in PySpark with two ways of bringing `x` to the nonzeros of A: a plain `join` on the column key, and a broadcast of `x`. All 180 sweep runs on the six assigned matrices passed the sequential check at a relative L2 tolerance of `1e-8`. The join shuffle is the expensive one. It writes 75-189 MiB per SpMV on the three large matrices, and broadcast removes it completely, leaving only the `reduceByKey` shuffle at 0.8-25 MiB. At each matrix's best setting on 16 cores, broadcast is 1.7-5.4× faster than join. Partition count has an optimum: too few partitions make the Python workers spill to disk, which a rerun with a larger spill limit removed, and too many add about 43-67 ms for every extra task. At 16 cores and 16 partitions, speedup is 6.5-10.1× and efficiency 0.41-0.63. Spark is much slower than native code. The assignment expects Spark SpMV to be 10-100× slower than MPI/CUDA, but on the same node it is 503-12,428× slower than 16-thread OpenMP with broadcast and 2,581-22,383× slower with join. A cost ladder on one core shows a 17-246× gap between a plain Python loop and C CSR before Spark is involved, a further 5.5-16.5× for serialization and task machinery on the large matrices, and a 43-67 ms per-task floor that dominates the small ones. Sixteen-core broadcast beats a single-threaded Python loop on only two of six matrices, and sixteen-core join never does.

Throughout this report, _measured_ means taken directly from timers or Spark event logs. Explanations that I did not isolate by experiment are labelled as inference.

<a id="sec-1"></a>

## 1. Methods and implementation

### Hardware and software

All Spark runs and the native baselines in [Section 4](#sec-4) labelled c10 were made on ARC node **c10**. The configuration below was recorded at run time by `lscpu` and the Spark driver log.

| Item     | Value                                                            |
| -------- | ---------------------------------------------------------------- |
| Node     | ARC c10: AMD EPYC 9115, 16 cores, 1 thread per core, 125 GB RAM  |
| Software | Spark 3.5.0, Python 3.11.13, Java 8, driver heap 16 GB           |
| Mode     | `local[N]`, so shuffles use local disk and never cross a network |

### Datasets

The experiments use the six assigned matrices and no additional SuiteSparse matrices. Symmetric files are expanded by the harness, so nonzero counts describe the matrix that Spark actually processes.

| Matrix       |      Rows |      Cols | Nonzeros (expanded) |
| ------------ | --------: | --------: | ------------------: |
| D6-6         |   120,576 |    23,740 |             146,880 |
| dictionary28 |    52,652 |    52,652 |             178,076 |
| bfly         |    49,152 |    49,152 |             196,608 |
| Ga3As3H12    |    61,349 |    61,349 |           5,970,947 |
| pkustk14     |   151,926 |   151,926 |          14,836,504 |
| roadNet-CA   | 1,971,281 | 1,971,281 |           5,533,214 |

### Measurement procedure

- **Partition sweep:** 1, 2, 4, 8, 16, 32 partitions, at both 4 and 16 cores.
- **Core scaling:** 1, 2, 4, 8, 16 cores at 16 partitions.
- **Per configuration:** one Spark application, 1 warmup SpMV, then 5 timed SpMVs. Tables report the median.
- **Runs:** 180 applications, all `check: PASS` against the sequential result at a relative L2 tolerance of `1e-8`.
- **Spill test:** join at p=1 on 16 cores for `pkustk14` and `roadNet-CA`, rerun with `spark.python.worker.memory` raised from its 512 MB default [[1]](#ref-1) to 16 GB, using 3 timed SpMVs.
- **Native baselines on c10:** my C CSR and OpenMP CSR binaries, three runs each, median reported. They come from HW1-HW2 and were not rebuilt for c10.
- **Python baseline:** the sequential check in `spmv-spark.py` is a plain Python loop over the same `(row, col, val)` tuples, timed once in every application. It runs the same Python code as Spark's tasks, minus Spark, so it separates the cost of Python from the cost of Spark ([Table 9](#table-9)). Reported the median of its 30 timings per matrix, which stay within 1.3-7.9% of that median.

**Measurement quality.** The median spread within a configuration, (max - min) / median, was 4.7%. The worst was 36%, on small matrices at 16 cores where each SpMV lasts only about 200 ms ([Section 6](#sec-6)). Each configuration ran as one application, so run-to-run variation is not directly measured. There is one natural check: a 1-partition job cannot use more than one core per stage, and its 4-core and 16-core runs agree within 2.3% on all twelve matrix and scheme pairs.

### Implementation design

`make_matrix_rdd` calls `sc.parallelize(entries, partitions)`. The harness sorts entries by row, so each partition holds a contiguous block of rows. This matters for the shuffle results in [Section 2](#sec-2).

**Join.** A is keyed by column, joined with `x`, and the products are summed by row:

```python
a_rdd.map(lambda entry: (entry[1], (entry[0], entry[2])))
     .join(x_rdd, partitions)
     .map(lambda joined: (joined[1][0][0], joined[1][0][1] * joined[1][1]))
     .reduceByKey(add, partitions)
```

**Broadcast.** Each worker reads `x` locally, so no join is needed:

```python
a_rdd.map(lambda entry: (entry[0], entry[2] * x_broadcast.value[entry[1]]))
     .reduceByKey(add, partitions)
```

The number of partitions of A is the `--partitions` argument. It is also passed to `join` and `reduceByKey`. I chose broadcast over co-partitioning because `x` is small enough to copy to every worker, and it removes the join altogether.

**Lineage.** `toDebugString` shows the shuffle boundaries as `+-` indentation changes. These excerpts are from D6-6 at 4 partitions, shortened to the operation names:

```text
JOIN                                       BROADCAST
(4) PythonRDD                              (4) PythonRDD
 |  ShuffledRDD[13]       <- reduceByKey    |  ShuffledRDD[4]        <- reduceByKey
 +-(4) PairwiseRDD at reduceByKey           +-(4) PairwiseRDD at reduceByKey
    |  ShuffledRDD[9]     <- join              |  PythonRDD
    +-(8) PairwiseRDD at join                  |  ParallelCollectionRDD (cached A)
       |  UnionRDD (cached A + cached x)
```

Join has two shuffle boundaries and broadcast has one. The `(8)` is the union of 4 partitions of A and 4 of `x`, so join's first stage runs $2p$ tasks and each join SpMV runs $4p$ tasks in total ($2p$ + $p$ + $p$), against $2p$ for broadcast. The event logs agree: join runs 3 stages per SpMV (join, reduceByKey, collect) and broadcast runs 2 (reduceByKey, collect), in all 90 runs of each scheme, at every partition count and core count and on every matrix.

<a id="sec-2"></a>

## 2. Partitioning and shuffle study

This section uses five Spark terms:

- **Partition.** Spark splits an RDD into $p$ pieces called partitions. Each partition is processed by one task, so $p$ is the largest number of pieces of one step that can run at the same time.
- **Task and stage.** A stage is one step of the job, and it runs one task per partition. Tasks are what Spark places on cores. With 16 cores at most 16 tasks run at once, and the rest wait in a queue.
- **Shuffle.** Some operations need every record with the same key in the same partition. For example, all products for row $i$ must be in one place before they can be summed. Spark then has to move records between partitions. Each task of the earlier stage writes its records to local disk, sorted into $p$ buckets by key, and each task of the next stage reads its bucket from every writer. This move is a shuffle, and every shuffle ends a stage. Its cost grows with the number of bytes written and read.
- **Map-side combine.** Before shuffling, `reduceByKey` adds up the values that share a key inside each partition, so each partition sends at most one value per key [[2]](#ref-2).
- **Python worker and spill.** In PySpark each running task pairs a JVM thread with a Python worker process, which runs the lambdas on pickled batches of records. While grouping or aggregating, a worker may hold up to 512 MB by default [[1]](#ref-1). Beyond that it _spills_: it writes data to disk and reads it back later.

### Runtime vs partitions

**What is measured.** Each point in [Figure 1](#fig-1) (16 cores) and [Figure 2](#fig-2) (4 cores) is the median time of one SpMV for one partition count $p$. A and `x` are both split into $p$ partitions, and `join` and `reduceByKey` are also given $p$, so every stage runs $p$ tasks. [Table 1](#table-1) gives the 16-core values.

**What to expect.** Two effects pull in opposite directions:

- **More partitions help** by putting more cores to work, up to the core count, and by giving each Python worker less data, so it is less likely to spill.
- **More partitions hurt** because every task has a fixed cost before it does useful work. That cost is paid even when a task has almost nothing to do ([Table 5](#table-5) measures it at 43-67 ms per task).

Runtime should therefore fall at first and then rise. A large matrix gives each task more work to spread that fixed cost over, so its minimum should sit at a larger $p$ than a small matrix's, but not far past the core count.

<a id="fig-1"></a>

![Fig. 1: Median SpMV time vs partitions at 16 cores. Each panel has its own log scale. Values are in Table 1.](../plots/partitions_runtime_c16.png)

<a id="fig-2"></a>

![Fig. 2: Median SpMV time vs partitions at 4 cores. Each panel has its own log scale.](../plots/partitions_runtime_c4.png)

**Observations at 16 cores ([Figure 1](#fig-1)):**

- **Small matrices (D6-6, dictionary28, bfly) have a shallow U-shape with the minimum at p=4 for both schemes.** Going from 1 to 4 partitions saves 28-51%, but past 4 the runtime climbs, reaching about 1,050 ms for join and 420 ms for broadcast at p=32, 2.1-3.1× the minimum. There is too little work to divide, so extra partitions only add tasks.
- **Large matrices (Ga3As3H12, pkustk14, roadNet-CA) keep improving up to p=16.** Join falls 10-16× from p=1 to its best setting and broadcast falls 4.4-7×. Join's drop is steeper because it spills to disk at low p ([Table 3](#table-3)). roadNet-CA join is the only case whose best is p=32, but p=16 and p=32 differ by less than 0.2%.
- **Broadcast is faster than join at every partition count on every matrix.** The gap is widest at p=1 on the large matrices (8.7-17.5×), where join is spilling, and narrows at each scheme's best setting to 1.7-2.5× on the small matrices and 4.2-5.4× on the large ones.

**Observations at 4 cores ([Figure 2](#fig-2)):**

- **Broadcast is fastest at p=4 on all six matrices.** With more partitions than cores, extra tasks queue on the same four cores and add per-task cost without adding parallelism.
- **Join's best setting shifts with matrix size:** p=2 on D6-6 and dictionary28, p=4 on bfly and Ga3As3H12, p=8 on pkustk14 and p=32 on roadNet-CA. On pkustk14 and roadNet-CA, join spills at p≤4 ([Table 3](#table-3), 16-core runs), so partitions beyond the core count still pay off, as roadNet-CA keeps improving slightly up to p=32.
- **Up to p=4, the 4-core and 16-core times agree closely** (for example Ga3As3H12 broadcast at p=4: 652 vs 664 ms), since at most four tasks run per stage. Beyond p=4 the curves split, at p=16, pkustk14 broadcast takes 1,831 ms on 4 cores and 710 ms on 16, and the small matrices at p=32 take 1.7-2× as long on 4 cores as on 16.

<div style="page-break-before: always"></div>

<a id="table-1"></a>

**Table 1. Median ms per SpMV at 16 cores.**

| Matrix       | Scheme    |    p=1 |    p=2 |     p=4 |   p=8 |      p=16 |      p=32 |
| ------------ | --------- | -----: | -----: | ------: | ----: | --------: | --------: |
| D6-6         | join      |    554 |    392 | **333** |   358 |       576 |     1,046 |
|              | broadcast |    272 |    204 | **196** |   207 |       223 |       418 |
| dictionary28 | join      |    702 |    422 | **367** |   372 |       585 |     1,040 |
|              | broadcast |    236 |    202 | **170** |   209 |       212 |       419 |
| bfly         | join      |    751 |    443 | **366** |   397 |       582 |     1,052 |
|              | broadcast |    291 |    205 | **145** |   215 |       244 |       417 |
| Ga3As3H12    | join      | 18,175 | 10,001 |   3,276 | 2,149 | **1,821** |     2,283 |
|              | broadcast |  2,084 |  1,133 |     664 |   463 |   **429** |       573 |
| pkustk14     | join      | 45,333 | 23,940 |  14,408 | 4,695 | **3,805** |     4,233 |
|              | broadcast |  4,975 |  2,633 |   1,437 |   926 |   **710** |       893 |
| roadNet-CA   | join      | 62,574 | 34,733 |  11,425 | 6,147 |     3,937 | **3,932** |
|              | broadcast |  3,577 |  2,068 |   1,331 |   959 |   **816** |     1,036 |

Bold marks each row's fastest setting.

### Where each shuffle comes from

**Idea.** The two schemes differ in what they have to move. The lineage in [Section 1](#sec-1) shows two shuffles for join and one for broadcast:

| Operation              | Why it shuffles                                                          | Present in |
| ---------------------- | ------------------------------------------------------------------------ | ---------- |
| `join` on `col`        | Nonzeros and `x` entries with the same column must meet in one partition | Join only  |
| `reduceByKey` on `row` | Products for one row must be summed in one partition                     | Both       |

A small example shows why the schemes differ. Suppose row 0 has nonzeros $a$ in column 3 and $b$ in column 7.

- **Join:** $(0, 3, a)$ is keyed by column 3 and sent to the partition that holds $x_3$. $(0, 7, b)$ is sent to the partition that holds $x_7$. The products $a x_3$ and $b x_7$ therefore end up in two different partitions, and `reduceByKey` has to shuffle both of them to one place to add them up.
- **Broadcast:** both entries stay in the partition where row 0 was placed. $x_3$ and $x_7$ are read from that worker's own copy of `x`, and $a x_3 + b x_7$ is added up there. Only one number for row 0 leaves the partition.

**Prediction.**

- **`join` shuffle:** every nonzero moves once, along with every `x` entry. Its size should follow the nonzero count and should not depend on $p$, because the same records move whatever the number of buckets.
- **`reduceByKey` shuffle:** after map-side combine, each partition sends one partial sum per row it holds a piece of, so the size is roughly (rows) × (partial sums per row) × (bytes per record).
    - **Broadcast:** A is sorted by row, so about one partial sum per row. The size follows the row count and is flat in $p$.
    - **Join:** a row with $n$ nonzeros is scattered over up to $\min(p, n)$ partitions. The size should grow with $p$, then level off near the row length.
    - **At p=1** both schemes should write the same amount.

**Measurement.** Shuffle bytes written per stage come from the Spark event logs, and each value is per SpMV. Read bytes equal written bytes in every run, so only writes are shown. [Figure 3](#fig-3) shows each scheme's total, and [Table 2](#table-2) splits it by operation.

<a id="fig-3"></a>

![Fig. 3: Total shuffle bytes written per SpMV at 16 cores. Join's total is its join shuffle plus its reduceByKey shuffle; broadcast's total is its reduceByKey shuffle. Each panel has its own log scale.](../plots/shuffle_bytes_c16.png)

**Results from [Figure 3](#fig-3) (totals).**

- **Join writes far more than broadcast on every matrix at every p.** At p=16 the ratio is 6.4-10.4× on the three small matrices and 107-109× on Ga3As3H12 and pkustk14. On pkustk14, join writes 217 MiB per SpMV and broadcast writes 2 MiB.
- **roadNet-CA has the smallest gap, 7.2× at p=16.** Its broadcast shuffle is the largest of the six (25 MiB). It also has the most rows (1.97M), and the broadcast shuffle follows the row count.
- **Broadcast's line is almost flat, but join's rises with p** (pkustk14: 191 → 245 MiB from p=1 to p=32). [Table 2](#table-2) shows that the rise comes from join's `reduceByKey` shuffle, not from the join itself.

<a id="table-2"></a>

**Table 2. Shuffle bytes written per SpMV by operation at 16 cores (MiB).**

| Matrix       |   p | Join scheme: `join` | Join scheme: `reduceByKey` | Join scheme: total | Broadcast: `reduceByKey` (= total) | Partial sums per row (join ÷ broadcast `reduceByKey`) |
| ------------ | --: | ------------------: | -------------------------: | -----------------: | ---------------------------------: | ----------------------------------------------------: |
| D6-6         |   1 |                2.28 |                       0.65 |               2.93 |                               0.63 |                                                   1.0 |
|              |  16 |                2.60 |                       1.70 |               4.30 |                               0.67 |                                                   2.5 |
|              |  32 |                2.88 |                       1.90 |               4.78 |                               0.74 |                                                   2.6 |
| dictionary28 |   1 |                3.12 |                       0.50 |               3.62 |                               0.49 |                                                   1.0 |
|              |  16 |                3.59 |                       1.83 |               5.42 |                               0.52 |                                                   3.5 |
|              |  32 |                3.91 |                       2.11 |               6.02 |                               0.59 |                                                   3.6 |
| bfly         |   1 |                3.35 |                       0.62 |               3.97 |                               0.60 |                                                   1.0 |
|              |  16 |                3.72 |                       1.43 |               5.15 |                               0.65 |                                                   2.2 |
|              |  32 |                4.03 |                       1.53 |               5.56 |                               0.72 |                                                   2.1 |
| Ga3As3H12    |   1 |               75.04 |                       0.78 |              75.82 |                               0.76 |                                                   1.0 |
|              |  16 |               74.67 |                      11.35 |              86.02 |                               0.80 |                                                  14.2 |
|              |  32 |               75.44 |                      17.09 |              92.53 |                               0.87 |                                                  19.6 |
| pkustk14     |   1 |              188.56 |                       1.98 |             190.54 |                               1.95 |                                                   1.0 |
|              |  16 |              186.27 |                      30.81 |             217.08 |                               1.99 |                                                  15.5 |
|              |  32 |              187.39 |                      58.09 |             245.48 |                               2.07 |                                                  28.1 |
| roadNet-CA   |   1 |              114.86 |                      26.12 |             140.98 |                              25.64 |                                                   1.0 |
|              |  16 |              114.34 |                      68.82 |             183.16 |                              25.36 |                                                   2.7 |
|              |  32 |              115.41 |                      71.24 |             186.65 |                              25.42 |                                                   2.8 |

Broadcast sends about one partial sum per row, so the last column estimates how many partial sums join sends per row.

**Results from [Table 2](#table-2).**

- **On the large matrices the `join` shuffle does not change with p, as predicted.** pkustk14 writes 188.6, 186.3 and 187.4 MiB at p=1, 16 and 32, and all three large matrices stay within 1% from p=1 to p=32. On the small matrices it grows 20-26% from p=1 to p=32 (D6-6 2.28 → 2.88 MiB). _Inference:_ each map task writes a block for every reduce partition, and this fixed cost per block is visible only when the data is small. Per nonzero the join shuffle is 13.0-13.5 bytes on Ga3As3H12 and pkustk14 and 16-23 bytes on the other four. _Inference:_ the `x` entries are shuffled too, and they add relatively more where there are many columns per nonzero. roadNet-CA has 1.97M `x` entries for 5.5M nonzeros and the highest cost per nonzero (21.8 bytes).
- **Broadcast's `reduceByKey` shuffle follows the row count and is nearly flat in p, as predicted.** It is about 13.5 bytes per row on the three large matrices. D6-6 is lower per row (5.7 bytes) because 58% of its rows are empty and produce no output. Per non-empty row it is also about 13 bytes.
- **At p=1 both schemes write the same `reduceByKey` shuffle**, for example 1.98 vs 1.95 MiB on pkustk14, which confirms that the difference at higher p comes from how the products are spread across partitions.
- **Join's `reduceByKey` shuffle grows with p, and the partial-sums column shows it stops at the row length.** pkustk14 rows average 98 nonzeros, enough to reach every partition, and it sends 15.5 partial sums per row at p=16 and 28.1 at p=32, close to $p$. roadNet-CA rows average 2.8 nonzeros, and it levels off at 2.7-2.8 whatever the value of $p$. Ga3As3H12 sits in between (14.2 and 19.6) because 27% of its rows have fewer than 32 nonzeros. The small matrices, with 1.2-4 nonzeros per row, stay at 2.1-3.6. This matches the $\min(p, n)$ prediction.

**What co-partitioning would remove** (_reasoning, not measured_). Giving A and `x` the same partitioner would remove the `join` shuffle, because matching keys would already be in the same partition [[3]](#ref-3). It would not remove the `reduceByKey` shuffle. Since A would then be arranged by column rather than by row, I would expect that shuffle to look like the join scheme's growing column in [Table 2](#table-2), not broadcast's flat one.

### Why partition count has an optimum

**Too few partitions: Python spills to disk.**

**Idea.** Each task's Python worker holds roughly $1/p$ of a stage's data. Doubling $p$ halves each share, and once every share fits under the 512 MB limit, spill does not shrink gradually: it stops completely.

**Prediction.** At p=1 one task holds a stage's whole input, so the in-memory size it spills is a rough size for that stage's data. [Table 3](#table-3) sums the two shuffle stages; the join stage alone, from the per-stage event logs, is 1,080 MiB (Ga3As3H12), 2,666 MiB (pkustk14) and 1,760 MiB (roadNet-CA). Dividing by $p$ estimates each task's share:

- **Ga3As3H12:** about 540 MiB per task at p=2 (over the limit) and 270 MiB at p=4 (under), so spill should stop at p=4.
- **pkustk14:** about 667 MiB per task at p=4 (over) and 333 MiB at p=8 (under), so spill should stop at p=8.
- **roadNet-CA:** about 440 MiB per task at p=4, so spill should stop at p=4.
- **The small matrices and broadcast:** only a few MiB per task, so they should never spill.

**Measurement.** Spill per SpMV, summed over all tasks, from the Spark event logs. Spark reports each spill twice: the bytes written to disk, which are compressed and serialized, and the size the same data had in memory. [Table 3](#table-3) gives both, next to the median time. A 0 means no task spilled at all in that run.

<a id="table-3"></a>

**Table 3. Join at 16 cores: spill per SpMV and median time.**

| Matrix     |   p | Median time (ms) | Spill written to disk (MiB) | Same data's size in memory (MiB) |
| ---------- | --: | ---------------: | --------------------------: | -------------------------------: |
| Ga3As3H12  |   1 |           18,175 |                         132 |                            2,118 |
|            |   2 |           10,001 |                         135 |                            2,177 |
|            |   4 |            3,276 |                           0 |                                0 |
|            |   8 |            2,149 |                           0 |                                0 |
|            |  16 |            1,821 |                           0 |                                0 |
| pkustk14   |   1 |           45,333 |                         321 |                            5,220 |
|            |   2 |           23,940 |                         324 |                            5,268 |
|            |   4 |           14,408 |                         333 |                            5,119 |
|            |   8 |            4,695 |                           0 |                                0 |
|            |  16 |            3,805 |                           0 |                                0 |
| roadNet-CA |   1 |           62,574 |                         309 |                            3,450 |
|            |   2 |           34,733 |                         285 |                            2,940 |
|            |   4 |           11,425 |                          71 |                            1,522 |
|            |   8 |            6,147 |                           0 |                                0 |
|            |  16 |            3,937 |                           0 |                                0 |

**Results.**

- **Spill stops at the predicted partition count on Ga3As3H12 (p=4) and pkustk14 (p=8).** Both drop straight from full spill to 0, as expected from an on/off threshold.
- **roadNet-CA stops one step later than predicted.** At p=4 its join stage no longer spills, as predicted, but its `reduceByKey` stage still spills 71 MiB. That stage spilled 1,690 MiB at p=1, so its estimated share at p=4 is 423 MiB per task, under the limit, but the estimate does not count the rest of the worker's memory, so the task was probably near the limit. This was not isolated.
- **The biggest time drop on each matrix comes where spill stops.** pkustk14 falls 3.1× from p=4 to p=8 and Ga3As3H12 falls 3.1× from p=2 to p=4, more than the 2× that doubling parallelism alone could give. On these two matrices, the doublings where every task still spills give only 1.7-1.9×. A spill-limit rerun at p=4 would separate the two effects on pkustk14. roadNet-CA falls 3.0× from p=2 to p=4, where its join stage stops spilling.
- **The amount spilled hardly changes while spilling lasts.** pkustk14 spills 321-333 MiB at p=1, 2 and 4. The total that reaches disk depends on the whole stage's data, not on how it is split, as long as every task is over the limit. This is inference, not isolated.
- **Broadcast spilled nothing in any run, and the small matrices never spilled**, as predicted.

To test whether spill causes the slowdown, I reran the two worst cases at p=1 with `spark.python.worker.memory` raised from 512 MB to 16 GB:

<a id="table-4"></a>

**Table 4. Spill-limit test (join, p=1, 16 cores).**

| Matrix     | Default: spill (disk MiB) / ms | 16 GB limit: spill / ms | Time saved |
| ---------- | -----------------------------: | ----------------------: | ---------: |
| pkustk14   |                   321 / 45,333 |              0 / 30,363 |        33% |
| roadNet-CA |                   309 / 62,574 |              0 / 35,435 |        43% |

Spill fell to zero, runtime fell, and both runs still passed. Spill is therefore a cause of the slowdown at low p, though not the only one, since the 16 GB runs are still far slower than p=16. Anomaly 1 in [Section 6](#sec-6) follows from this.

**Too many partitions: every task has a cost.**

**Idea.** Every task pays a fixed cost before it does any useful work: Spark has to schedule it, send it to a worker, and start its Python side. On a small matrix each task has almost no work, so this fixed cost decides the runtime.

**Measurement.** On one core, tasks run one after another, so nothing runs in parallel. Splitting the same matrix into 16 partitions instead of 1 then does the same total work, just in more tasks, and the extra time is the cost of those extra tasks:

$$\text{cost per extra task}=\frac{T(\text{1 core}, p{=}16) - T(p{=}1)}{\text{number of extra tasks}}.$$

The $p{=}1$ run already uses only one core, because each stage has one task. Broadcast runs $2p$ tasks per SpMV, so 32 instead of 2 (30 extra). Join runs $4p$, so 64 instead of 4 (60 extra). For example, D6-6 broadcast takes 272 ms at p=1 and 1,648 ms on one core at p=16, so each of the 30 extra tasks costs $(1{,}648-272)/30 \approx 46$ ms.

<a id="table-5"></a>

**Table 5. Cost per extra task on one core (ms).**

| Matrix       | Broadcast | Join |
| ------------ | --------: | ---: |
| D6-6         |        46 |   55 |
| dictionary28 |        47 |   67 |
| bfly         |        43 |   65 |

**Results.**

- **Each extra task costs 43-67 ms.** A complete C SpMV on these matrices takes 0.1-0.5 ms ([Table 7](#table-7)), so a single task costs as much as 100-600 complete C SpMVs.
- **Join tasks cost more than broadcast tasks (55-67 vs 43-47 ms),** most likely because join tasks also read and write shuffle data. This was not isolated.
- **Unpacking the task itself is only a small part of the cost.** The event logs report it separately ("task deserialization"), and over all the tasks of a broadcast SpMV on these matrices it adds up to at most 56 ms. They do not break down the rest.
- **The cost is inside the tasks, not in the scheduler.** For D6-6 broadcast, executor run time rises from 225 ms at p=1 to 1,549 ms on one core at p=16, which covers almost all of the 1,375 ms difference. _Inference:_ the cost is Python-side work repeated per task, such as handing records to a Python worker and reading the cached partition, rather than Spark's scheduling. I did not test this directly, for example with an empty 16-task job.

**Conclusion: where the optimum comes from.**

- **Small matrices** never spill. Their best setting, p=4, is where splitting the work stops paying for the 43-67 ms each extra task adds.
- **Large matrices** spill below p=4 (Ga3As3H12) or p=8 (pkustk14, roadNet-CA), which is why runtime drops so sharply at first. Runtime keeps falling after spill stops, because more of the 16 cores get work, and reaches its minimum at p=16 (p=32 for roadNet-CA join). Avoiding spill is necessary, but the core count sets the optimum.
- **Join against broadcast:** the join shuffle moves every nonzero and broadcast has none, which accounts for most of the 1.7-5.4× gap at the best settings.

<a id="sec-3"></a>

## 3. Performance analysis

### Strong scaling

Speedup is $S(N)=T(1)/T(N)$, where $T(N)$ is the median SpMV time at $N$ cores and 16 partitions and $T(1)$ is the same scheme's 1-core time. Efficiency is $E(N)=S(N)/N$, with ideal value 1. The core sweep (1, 2, 4, 8, 16 cores) was run only at 16 partitions, for two reasons. First, strong scaling keeps everything fixed except the core count, so one partition count is used throughout. Second, 16 is the smallest partition count that gives every core a task at 16 cores; with $p$ partitions at most $p$ tasks run at once, so p=4 could never exceed 4× speedup. No run at p=16 spills either, which keeps spill out of the comparison.

<a id="fig-4"></a>

![Fig. 4: Speedup at 16 partitions against each scheme's own 1-core time. Values are in Table 6.](../plots/strong_scaling.png)

<a id="table-6"></a>

**Table 6. Speedup S(N) at 16 partitions, with efficiency E(N) in parentheses.** Bold marks the highest speedup at each core count (efficiency is speedup ÷ cores, so it is also the highest efficiency).

| Matrix       | Scheme    |         2 cores |         4 cores |         8 cores |         16 cores |
| ------------ | --------- | --------------: | --------------: | --------------: | ---------------: |
| D6-6         | join      |     1.82 (0.91) |     3.37 (0.84) |     6.01 (0.75) |      6.68 (0.42) |
|              | broadcast |     1.97 (0.98) |     3.51 (0.88) |     5.74 (0.72) |      7.39 (0.46) |
| dictionary28 | join      |     1.97 (0.99) |     3.57 (0.89) |     6.16 (0.77) |      8.03 (0.50) |
|              | broadcast |     1.98 (0.99) |     3.47 (0.87) |     5.59 (0.70) |      7.71 (0.48) |
| bfly         | join      |     1.97 (0.98) |     3.66 (0.92) |     6.36 (0.80) |      8.01 (0.50) |
|              | broadcast |     1.96 (0.98) |     3.58 (0.89) |     6.05 (0.76) |      6.48 (0.41) |
| Ga3As3H12    | join      |     1.98 (0.99) |     3.70 (0.92) |     6.19 (0.77) |      8.69 (0.54) |
|              | broadcast |     1.96 (0.98) |     3.69 (0.92) |     6.14 (0.77) |      8.12 (0.51) |
| pkustk14     | join      | **2.03 (1.01)** |     3.76 (0.94) |     6.43 (0.80) |      8.67 (0.54) |
|              | broadcast |     1.99 (1.00) | **3.92 (0.98)** | **6.87 (0.86)** | **10.10 (0.63)** |
| roadNet-CA   | join      |     1.93 (0.97) |     3.38 (0.84) |     5.52 (0.69) |      7.59 (0.47) |
|              | broadcast |     1.92 (0.96) |     3.41 (0.85) |     5.57 (0.70) |      7.23 (0.45) |

- **Up to 4 cores, scaling is close to ideal:** S = 1.8-2.0 at 2 cores and 3.4-3.9 at 4, with efficiency 0.84 or higher.
- **Efficiency drops steadily after that,** to 0.69-0.86 at 8 cores and 0.41-0.63 at 16. Going from 8 to 16 cores adds only 1.1-1.5× more speedup, against the ideal 2×.
- **The two schemes scale about the same.** Broadcast is faster in absolute time, not in how well it scales.
- **pkustk14 scales best at every core count.** It has the most nonzeros, so each task has the most work to spread its fixed cost over. Its broadcast run is the only one above 0.6 efficiency at 16 cores.

**This speedup flatters Spark.** The 1-core baseline is itself slow, so a good ratio does not mean good absolute performance. It is also not the best one-core time: on one core, p=16 pays for 30-60 extra tasks. Against a single-task run (p=1, which uses one core), 16-core broadcast at p=16 is only 1.1-1.2× faster on the three small matrices, and 4.4-7.0× on the large ones. [Section 4](#sec-4) covers absolute times.

**Why efficiency falls.** Total task run time grows as cores are added, which is measured directly. From 1 to 16 cores it grows by 1.25-1.84×. Wall time can be no less than total task time divided by the 16 cores, so speedup is capped at 16 divided by that growth factor. For pkustk14 join, the growth is 1.72×, giving a cap of 9.3 against a measured 8.67. Broadcast sits further below its cap ([Section 6](#sec-6)).

_Inference:_ each running task uses both a JVM thread and a Python worker process, so 16 task slots on 16 cores may oversubscribe the node. Shared memory bandwidth is another candidate, and so is clock speed, since one busy core can boost higher than sixteen. I did not separate these causes.

### Where the time goes inside one SpMV

[Figure 5](#fig-5) splits one SpMV into its stages.

<a id="fig-5"></a>

![Fig. 5: Per-stage wall time at 16 cores and 16 partitions. The two panels use different y-axis scales. Stages are named for the shuffle they write. The join stage keys A and x and writes the join shuffle. The reduceByKey stage reads it, multiplies, combines and writes the row shuffle. The collect stage reads that and returns results.](../plots/stage_breakdown.png)

- **The stage that does the join shuffling costs the most.** On pkustk14, join spends 2,647 ms in the join stage, and that stage does not exist in broadcast.
- **Even the multiply stage is slower under join.** On pkustk14 its reduceByKey stage takes 1,001 ms against 583 ms for broadcast. _Inference:_ it has to deserialize shuffled data, and also writes much more ([Table 2](#table-2)).
- **Small matrices have a floor.** Even at their best setting, no SpMV takes less than 145 ms ([Section 6](#sec-6)).
- **Time between stages is small.** At 16 cores and 16 partitions, the stage wall times add up to within 8-43 ms of the median on the small matrices, and within 235 ms on the large ones. The cost is mostly inside tasks rather than waiting between them.
- **JVM garbage collection is not the main cost.** Among stages with over 500 ms of task time, GC reaches at most 15.7%, and it is usually far lower.

**Conclusion.** Spark reaches 6.5-10.1× on 16 cores, with efficiency limited by task time that grows with core count. Inside one SpMV, the join stage is the largest single cost, and the time is spent in tasks, not in scheduling gaps.

<a id="sec-4"></a>

## 4. Cross-model comparison

### Same matrices across HW1-HW4

[Figure 6](#fig-6) and [Table 7](#table-7) put Spark next to my earlier implementations on the same matrices. Spark's points sit two to four orders of magnitude above every native parallel model ([Table 8](#table-8)).

<a id="fig-6"></a>

![Fig. 6: Time for one SpMV by model on a log scale, using each model's best configuration. Values are in Table 7.](../plots/cross_model.png)

<a id="table-7"></a>

**Table 7. Milliseconds per SpMV.** Spark uses its best partition count at 16 cores. MPI is the fastest of the HW1 communication schemes. CUDA is the fastest kernel and block size including host-device transfer. The Python loop is the median of the sequential check's timing over all 30 Spark applications of each matrix.

| Matrix       | MPI 16 ranks (HW1) | OpenMP 16 (HW2, c57) | OpenMP 16 (c10) | CUDA (HW3, c40) | C CSR 1 core (c10) | Python loop 1 core (c10) | Spark broadcast 16 | Spark join 16 |
| ------------ | -----------------: | -------------------: | --------------: | --------------: | -----------------: | -----------------------: | -----------------: | ------------: |
| D6-6         |              0.033 |                0.042 |          0.0158 |           0.161 |              0.137 |                    8.944 |                196 |           333 |
| dictionary28 |              0.029 |                0.031 |          0.0164 |           0.122 |              0.454 |                    7.868 |                170 |           367 |
| bfly         |              0.020 |                0.022 |          0.0253 |           0.111 |              0.108 |                    7.484 |                145 |           366 |
| Ga3As3H12    |              0.631 |                0.562 |          0.6103 |           0.312 |              2.575 |                      633 |                429 |         1,821 |
| pkustk14     |              1.146 |                1.327 |          1.4118 |           0.746 |              5.598 |                    1,065 |                710 |         3,805 |
| roadNet-CA   |              0.935 |                0.929 |          1.5235 |           2.831 |             10.183 |                      358 |                816 |         3,932 |

**Comparability limits:**

- **Hardware differs.** HW1 used a mix of `normal` partition nodes, HW2 used c57, and HW3 used c40. To remove this for at least one comparison, I reran my C CSR and OpenMP binaries on c10, three times each, and used the medians.
- **That rerun mattered.** C CSR on D6-6 takes 0.137 ms on c10 and 0.491 ms on the EPYC 7302P in HW3, so older results would make Spark look different by up to 3.6×.
- **Precision differs.** The C harnesses use float32, and this harness uses Python doubles. This effect was not measured.
- **Loop structure differs.** Native timings average 800 repeated iterations, while each Spark SpMV builds a new DAG and collects results to the driver.

<div style="page-break-before: always"></div>

<a id="table-8"></a>

**Table 8. How many times slower Spark is (16 cores, best partition count).** Values above 1 mean Spark is slower. Ratios are computed from unrounded times.

| Matrix       | Broadcast vs OpenMP 16 (c10) | Join vs OpenMP 16 (c10) | Broadcast vs MPI 16 | Broadcast vs CUDA | Broadcast vs C 1 core (c10) | Broadcast vs Python 1 core | Join vs Python 1 core |
| ------------ | ---------------------------: | ----------------------: | ------------------: | ----------------: | --------------------------: | -------------------------: | --------------------: |
| D6-6         |                       12,428 |                  21,057 |               5,915 |             1,222 |                       1,429 |                       21.9 |                  37.2 |
| dictionary28 |                       10,351 |                  22,383 |               5,794 |             1,396 |                         374 |                       21.6 |                  46.7 |
| bfly         |                        5,737 |                  14,480 |               7,368 |             1,308 |                       1,348 |                       19.4 |                  49.0 |
| Ga3As3H12    |                          703 |                   2,985 |                 680 |             1,376 |                         167 |                       0.68 |                  2.88 |
| pkustk14     |                          503 |                   2,695 |                 620 |               953 |                         127 |                       0.67 |                  3.57 |
| roadNet-CA   |                          536 |                   2,581 |                 873 |               288 |                          80 |                       2.28 |                 10.99 |

### Why Spark SpMV is this slow

**My measured gap is larger than the expected 10-100×.** Only one comparison against native code falls inside that range: broadcast on roadNet-CA against single-core C, at 80×. Two features of this setup likely contribute: this is PySpark, so every nonzero passes through Python, and the small matrices run into the per-task floor. I did not run a Scala version to separate how much is PySpark's.

To split the gap into layers, [Figure 7](#fig-7) and [Table 9](#table-9) normalize every model to nanoseconds per nonzero on one core.

<a id="fig-7"></a>

![Fig. 7: Cost per nonzero on one core, on a log scale. C and Python are tight loops. Spark uses 16 partitions. Values are in Table 9.](../plots/cost_ladder.png)

<a id="table-9"></a>

**Table 9. Nanoseconds per nonzero on one core, c10.** Spark columns use 16 partitions. Ratios are computed from unrounded values.

| Matrix       | C CSR | Python loop | Spark broadcast | Spark join | Python / C | Broadcast / Python | Join / broadcast |
| ------------ | ----: | ----------: | --------------: | ---------: | ---------: | -----------------: | ---------------: |
| D6-6         |   0.9 |        60.9 |        11,216.6 |   26,213.2 |        65× |               184× |             2.3× |
| dictionary28 |   2.5 |        44.2 |         9,200.3 |   26,375.8 |        17× |               208× |             2.9× |
| bfly         |   0.5 |        38.1 |         8,055.2 |   23,698.9 |        69× |               212× |             2.9× |
| Ga3As3H12    |   0.4 |       106.0 |           583.8 |    2,651.5 |       246× |               5.5× |             4.5× |
| pkustk14     |   0.4 |        71.8 |           483.5 |    2,224.4 |       190× |               6.7× |             4.6× |
| roadNet-CA   |   1.8 |        64.7 |         1,066.4 |    5,401.0 |        35× |              16.5× |             5.1× |

Read left to right, each column adds one layer of cost:

1. **Python loop vs C CSR (17-246×, measured).** Before Spark is involved at all, a Python loop over tuples is far slower than a C loop over packed float32 arrays. This gap combines the interpreter, the data layout and the precision, which I did not separate. It is the largest factor on the large matrices.
2. **Serialization and Spark's task machinery (5.5-16.5× on large matrices, measured as a total).** Records move between the JVM and Python workers in pickled batches, and A is deserialized from cache on each SpMV. The event logs measure the total, not each part. _Inference:_ this crossing is a large share of the total, since broadcast has no join shuffle yet still costs 5.5-16.5× a plain Python loop.
3. **Shuffle (4.5-5.1× on large matrices, measured).** Join adds a full shuffle of every nonzero. In this setup that is serialization, hash partitioning and local disk or memory, with no network.
4. **Per-task and per-stage floor (43-67 ms per task, measured).** A single task costs 100-600× a complete C SpMV on the small matrices. This is why Spark's slowdown is worst on the smallest matrices ([Table 8](#table-8)), where the floor is nearly all of the runtime: at 1 core and 16 partitions, 32 tasks at 46 ms is about 1.47 s of D6-6's 1.65 s.
5. **Memory limits (measured).** With too few partitions, Python spills to disk. Removing spill cut join's runtime by 33-43% ([Table 4](#table-4)).

**DAG scheduling.** Each SpMV builds and schedules a new DAG. In the data this shows up mainly as the per-task floor and the fixed 2-3 stages, not as idle time between stages. An iterative solver would pay this on every iteration, whereas MPI or OpenMP reuses its setup after one pass.

**Native kernels avoid all of this.** A compiled loop over `row_ptr`, `col_idx` and `vals` uses sub-nanosecond to a few nanoseconds per nonzero. There is no per-record object, no per-iteration scheduling, and MPI can limit communication to the boundary values that are actually needed (HW1's sparse exchange). MPI at 16 ranks crosses real node boundaries and still takes about 0.02-1.1 ms, while Spark here has no network at all and takes 145-816 ms.

**Spark's design is aimed elsewhere.** It targets data-parallel ETL, where the benefits I am not exercising here matter: fault tolerance through lineage, automatic spilling when data exceeds memory, and scaling across many machines [[3]](#ref-3). Spill is a good example. It is part of why p=1 is slow, but it also let the job finish correctly without tuning. A 46 ms task is negligible when a task processes a large block of data for minutes, and dominant when a whole C SpMV takes 0.1 ms.

**Does Spark beat one Python thread?** Only sometimes. Broadcast at 16 cores is faster than a single-threaded Python loop on Ga3As3H12 and pkustk14 (0.68× and 0.67× of its time) and slower on the other four. Join at 16 cores is slower on all six. No Spark configuration here beat single-core C on any matrix.

**Conclusion.** The gap to native code is a product of layers, not one cost. The Python loop is 17-246× slower than C CSR, Spark's task machinery and serialization multiply that by 5.5-16.5× on the large matrices, the join shuffle adds 4.5-5.1×, and on the small matrices a fixed per-task floor dominates everything else.

<a id="sec-5"></a>

## 5. Per-matrix results

| Matrix       | Best join / broadcast at 16 cores (ms, p) | Behaviour                                                                                                                                                  |
| ------------ | ----------------------------------------: | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| D6-6         |                     333 (p=4) / 196 (p=4) | Small and rectangular. Dominated by the task floor, so few partitions win.                                                                                 |
| dictionary28 |                     367 (p=4) / 170 (p=4) | Same pattern as D6-6. Largest slowdown of join against OpenMP (22,383×).                                                                                   |
| bfly         |                     366 (p=4) / 145 (p=4) | Small with a uniform structure. Lowest absolute Spark time, and the noisiest at 16 cores (speedup 6.48).                                                   |
| Ga3As3H12    |                 1,821 (p=16) / 429 (p=16) | Large. Spill at p≤2. Beats Python only with broadcast.                                                                                                     |
| pkustk14     |                 3,805 (p=16) / 710 (p=16) | Largest nnz and largest join shuffle (189 MiB). Spill at p≤4. Best broadcast scaling (10.1×), and the only E above 0.6.                                    |
| roadNet-CA   |                 3,932 (p=32) / 816 (p=16) | Most rows, so the largest `reduceByKey` shuffle, even under broadcast (25 MiB). The only matrix whose join is fastest at p=32, though p=16 is within 0.2%. |

<a id="sec-6"></a>

## 6. Observed anomalies

1. **Fewer cores beat more cores on roadNet-CA.** Join at 1 core and 16 partitions takes 29,885 ms, against 62,574 ms at 16 cores and 1 partition. The 1-partition run spills 309 MiB to disk and the 16-partition run spills nothing ([Table 3](#table-3)). Removing spill at p=1 cut the time to 35,435 ms ([Table 4](#table-4)), so spill accounts for most of the inversion. The remaining gap was not isolated.
2. **Broadcast scales further below its task-time cap than join.** On roadNet-CA, broadcast reaches S(16) = 7.23 against a cap of 11.0 from task-time growth, while pkustk14 join reaches 8.67 against 9.3. Something besides task time costs broadcast time, such as task skew or waiting at stage boundaries. Per-task timelines would separate these.
3. **The collect stage has a floor of about 90 ms.** At 16 cores and 16 partitions it takes 87-98 ms on the three small matrices and on Ga3As3H12, whose matrix is over 30 times larger. Collect returns one value per row, though, and Ga3As3H12 has fewer rows (61k) than D6-6 (121k). Above the floor it grows with rows: 117-138 ms on pkustk14 (152k rows) and 178-282 ms on roadNet-CA (1.97M rows). No SpMV takes less than 145 ms even at its best setting, consistent with the per-task floor in [Table 5](#table-5).
4. **OpenMP at 1 thread is about 2× slower than sequential C on c10 on four of six matrices** (1.8-2.1×, for example 10.5 against 5.6 ms on pkustk14). On D6-6 and dictionary28 the two are equal within 3%. They are separate binaries from different homeworks, and I did not investigate further. Table 7 uses the 16-thread OpenMP time, so this does not affect the Spark comparison.

<a id="sec-7"></a>

## 7. Conclusions and limits

1. **The join shuffle is the dominant avoidable cost.** It moves 13-23 bytes per nonzero, nearly independent of partition count. Broadcasting `x` removes it, leaving one `reduceByKey` shuffle that scales with rows, and makes SpMV 1.7-5.4× faster at each matrix's best setting.
2. **Partition count trades spill against per-task cost.** On the large matrices, join with fewer than 4-8 partitions makes the Python workers spill to disk, and removing spill saved 33-43%. Each extra task costs 43-67 ms, so the small matrices, which never spill, are fastest at 4 partitions.
3. **Spark scales modestly.** Speedup on 16 cores is 6.5-10.1×, with efficiency 0.41-0.63, limited by task time that grows 1.25-1.84× as cores are added.
4. **The gap to native code is 80-22,383×, not 10-100×** (80× against one core of C at best, up to 22,383× against 16-thread OpenMP). It is a product of the Python-loop vs C gap, JVM-Python serialization and task machinery, the join shuffle, and a fixed per-task floor that dominates the small matrices. Sixteen-core Spark beats a one-thread Python loop on only two matrices, and never beats one core of C.
5. **Spark's costs buy properties this kernel does not need.** Lineage-based fault tolerance, automatic spill and multi-machine scaling made the job robust without tuning, but a 46 ms task is pure overhead next to a 0.1 ms C SpMV.

All runs use one node in local mode. With no network, shuffle costs here are a lower bound on what a real cluster would pay. The cross-model comparisons use different hardware and precision ([Section 4](#sec-4)), and only the c10 baselines are on the same node. Co-partitioning was not implemented, so its effect is reasoned from [Table 2](#table-2), not measured. The per-layer split in [Table 9](#table-9) is a sequence of totals, so serialization, scheduling and Python worker costs inside tasks are not separately measured. The per-task cost is derived from a comparison of two configurations, not reported directly by Spark. Each configuration ran as one application, so run-to-run variation is not measured.

## References

1. <a id="ref-1"></a>Apache Spark 3.5.0, Configuration, `spark.python.worker.memory` (default 512m: memory per Python worker during aggregation, above which data spills to disk). https://spark.apache.org/docs/3.5.0/configuration.html
2. <a id="ref-2"></a>Apache Spark 3.5.0, PySpark API, `RDD.reduceByKey` (merges values locally on each mapper before sending results to a reducer). https://spark.apache.org/docs/3.5.0/api/python/reference/api/pyspark.RDD.reduceByKey.html
3. <a id="ref-3"></a>Apache Spark 3.5.0, RDD Programming Guide, "Shuffle operations" and "RDD Persistence". https://spark.apache.org/docs/3.5.0/rdd-programming-guide.html
