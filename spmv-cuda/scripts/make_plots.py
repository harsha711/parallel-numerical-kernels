# /// script
# requires-python = ">=3.9"
# dependencies = ["pandas", "matplotlib", "tabulate"]
# ///
"""Figures and tables for the HW3 report, from a run_hw3.sh results directory.

No GPU needed:

    uv run scripts/make_plots.py results/full

Writes PNGs and summary.md into <results>/figures/.
"""

import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RES = Path(sys.argv[1] if len(sys.argv) > 1 else "results/full")
FIG = RES / "figures"
FIG.mkdir(exist_ok=True)

KERNELS = ["scalar", "vector", "ell"]
COLORS = {"scalar": "#1f77b4", "vector": "#ff7f0e", "ell": "#2ca02c"}
CONTRAST = ["roadNet-CA", "pkustk14"]   # the pair Report 1 asks for
# FP32 lanes per SM and boost clock are architecture/spec values the run cannot
# measure; override them for another GPU (V100/A100: 64 lanes; V100 1.53 GHz,
# A100 1.41 GHz). Defaults are the RTX 4060 Ti (Ada, 2.535 GHz rated boost).
FP32_LANES_PER_SM = int(os.environ.get("FP32_LANES_PER_SM", 128))
BOOST_GHZ = float(os.environ.get("BOOST_GHZ", 2.535))

md = []   # summary.md


def table(df, title):
    md.append(f"\n## {title}\n")
    md.append(df.to_markdown(index=False, floatfmt=".4g"))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    md.append(f"\n![{name}]({name})\n")


# ------------------------------------------------------------------ load
def mname(path):
    return Path(str(path)).stem


sweep = pd.read_csv(RES / "gpu_sweep.csv")
sweep = sweep[sweep["check"].isin(["PASS", "SKIP"])].copy()
sweep["matrix"] = sweep["matrix"].map(mname)

rep = pd.read_csv(RES / "gpu_repeat.csv") if (RES / "gpu_repeat.csv").exists() else None
if rep is not None:
    rep = rep[rep["check"] == "PASS"].copy()
    rep["matrix"] = rep["matrix"].map(mname)

rows = pd.read_csv(RES / "rowstats.csv")
cpu = pd.read_csv(RES / "cpu.csv") if (RES / "cpu.csv").exists() else None

bw = pd.read_csv(RES / "bandwidth.csv")
bw_peak = float(bw.loc[bw.test == "theoretical_peak", "gbytes"].iloc[0])
bw_meas = float(bw.loc[bw.test != "theoretical_peak", "gbytes"].max())

env = (RES / "env.txt").read_text() if (RES / "env.txt").exists() else ""
gpu_name = re.search(r"\n([^,\n]+), \d+ MiB", env)
gpu_name = gpu_name.group(1) if gpu_name else "GPU"
# SM count and L2 size as the device reported them to bw_test on this run
dev = (RES / "logs" / "bw_test.err")
dev = dev.read_text() if dev.exists() else ""
m_sm = re.search(r"(\d+) SMs", dev)
m_l2 = re.search(r"L2 ([\d.]+) MB", dev)
if not (m_sm and m_l2):
    sys.exit(f"{RES}/logs/bw_test.err missing SM count / L2 size; rerun run_hw3.sh bandwidth step")
N_SM = int(m_sm.group(1))
L2_BYTES = float(m_l2.group(1)) * 2**20
FP32_PEAK_GFLOPS = N_SM * FP32_LANES_PER_SM * 2 * BOOST_GHZ

mats = [m for m in rows["matrix"] if m in set(sweep["matrix"])]

md.append(f"# HW3 results summary\n\nGPU: **{gpu_name}**. DRAM peak {bw_peak:.0f} GB/s "
          f"(theoretical), {bw_meas:.0f} GB/s measured (STREAM-style, 1 GiB arrays). "
          f"{N_SM} SMs, L2 {L2_BYTES / 2**20:.0f} MB (device query). FP32 peak "
          f"{FP32_PEAK_GFLOPS:.0f} GFLOP/s = {N_SM} SMs x {FP32_LANES_PER_SM} lanes x 2 x {BOOST_GHZ} GHz "
          f"(lanes and clock from the spec sheet).\n")

# ------------------------------------------------------------------ matrix stats
table(rows, "Matrix row-length statistics (as the harness sees them)")
md.append("\n`cv` = std/mean of row length. `warp_ineff` = work a thread-per-row warp "
          "does (32 x longest row in the warp) / work needed; 1.0 means no divergence. "
          "`short_rows_pct` = rows with < 32 nnz (idle lanes for warp-per-row).\n")

# ------------------------------------------------------------------ block sweep
fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
for ax, m in zip(axes.flat, mats):
    d = sweep[sweep.matrix == m]
    for k in KERNELS:
        dk = d[d.kernel == k].sort_values("block")
        if len(dk):
            ax.plot(dk.block, dk.ms_kernel * 1000, "o-", color=COLORS[k], label=k)
    ax.set_xscale("log", base=2)
    ax.set_title(m)
    ax.set_ylabel("kernel time (us)")
    ax.set_xticks([32, 64, 128, 256, 512, 1024])
    ax.set_xticklabels([32, 64, 128, 256, 512, 1024])
axes.flat[0].legend()
for ax in axes[-1]:
    ax.set_xlabel("threads per block")
fig.suptitle("Block-size sweep, kernel-only time (lower is better)")
save(fig, "block_sweep_all.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, m in zip(axes, CONTRAST):
    d = sweep[sweep.matrix == m]
    for k in KERNELS:
        dk = d[d.kernel == k].sort_values("block")
        ax.plot(dk.block, dk.gbytes, "o-", color=COLORS[k], label=k)
    ax.axhline(bw_peak, ls="--", c="gray", lw=1)
    ax.axhline(bw_meas, ls=":", c="gray", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks([32, 64, 128, 256, 512, 1024])
    ax.set_xticklabels([32, 64, 128, 256, 512, 1024])
    ax.set_title(m)
    ax.set_xlabel("threads per block")
    ax.set_ylabel("effective GB/s")
axes[0].legend()
fig.suptitle(f"roadNet-CA vs pkustk14 (dashed: peak {bw_peak:.0f}, dotted: measured {bw_meas:.0f} GB/s)")
save(fig, "block_sweep_contrast.png")

piv = sweep.pivot_table(index=["matrix", "kernel"], columns="block", values="ms_kernel").reset_index()
table(piv, "Kernel-only time (ms) by block size")

# ------------------------------------------------------------------ kernel comparison
b256 = (rep.groupby(["matrix", "kernel"]).agg(ms=("ms_kernel", "median"), ms_std=("ms_kernel", "std"),
                                              ms_xfer=("ms_with_transfer", "median"),
                                              gbytes=("gbytes", "median"), gflops=("gflops", "median"),
                                              xfer_pct=("transfer_pct", "median"))
        .reset_index()) if rep is not None and len(rep) else \
       (sweep[sweep.block == 256].rename(columns={"ms_kernel": "ms", "ms_with_transfer": "ms_xfer",
                                                  "transfer_pct": "xfer_pct"})
        .assign(ms_std=0.0)[["matrix", "kernel", "ms", "ms_std", "ms_xfer", "gbytes", "gflops", "xfer_pct"]])

best = sweep.loc[sweep.groupby(["matrix", "kernel"]).ms_kernel.idxmin(),
                 ["matrix", "kernel", "block", "ms_kernel", "gbytes", "gflops"]]
table(best, "Best block size per matrix and kernel")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
w = 0.27
for i, k in enumerate(KERNELS):
    d = b256[b256.kernel == k].set_index("matrix").reindex(mats)
    x = range(len(mats))
    axes[0].bar([j + (i - 1) * w for j in x], d.ms * 1000, w, yerr=d.ms_std * 1000,
                color=COLORS[k], label=k)
    axes[1].bar([j + (i - 1) * w for j in x], d.gbytes, w, color=COLORS[k], label=k)
for ax in axes:
    ax.set_xticks(range(len(mats)))
    ax.set_xticklabels(mats, rotation=20)
axes[0].set_yscale("log")
axes[0].set_ylabel("kernel time (us, log)")
axes[1].axhline(bw_peak, ls="--", c="gray", lw=1, label=f"peak {bw_peak:.0f} GB/s")
axes[1].set_ylabel("effective GB/s (harness traffic model)")
axes[0].legend()
axes[1].legend()
fig.suptitle("Scalar vs vector vs ELL at block 256")
save(fig, "kernel_compare.png")
md.append("\nBars above the DRAM peak are matrices whose working set fits in L2 "
          f"({L2_BYTES / 2**20:.0f} MB), so repeated SpMVs are served from cache. ELL GB/s also "
          "counts padding slots, which are real loads but cheap ones.\n")

# ------------------------------------------------------------------ roofline
fig, ax = plt.subplots(figsize=(7, 5))
ai_line = [0.005, 10]
ax.plot(ai_line, [min(FP32_PEAK_GFLOPS, bw_peak * a) for a in ai_line], "k--", lw=1,
        label=f"DRAM peak {bw_peak:.0f} GB/s")
ax.plot(ai_line, [min(FP32_PEAK_GFLOPS, bw_meas * a) for a in ai_line], "k:", lw=1,
        label=f"measured {bw_meas:.0f} GB/s")
traffic = sweep.assign(traffic=sweep.gbytes * 1e9 * sweep.ms_kernel / 1e3)
pts = traffic.loc[traffic.groupby(["matrix", "kernel"]).ms_kernel.idxmin()].copy()
pts["ai"] = 2 * pts.nnz / pts.traffic
markers = dict(zip(mats, "os^Dvp"))
for _, r in pts.iterrows():
    in_l2 = r.traffic < L2_BYTES
    ax.scatter(r.ai, r.gflops, color=COLORS[r.kernel], marker=markers.get(r.matrix, "o"),
               facecolors="none" if in_l2 else COLORS[r.kernel], s=60)
for m in mats:
    ax.scatter([], [], marker=markers[m], color="gray", label=m)
for k in KERNELS:
    ax.scatter([], [], marker="s", color=COLORS[k], label=k)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("arithmetic intensity (flop/byte, harness traffic model)")
ax.set_ylabel("GFLOP/s")
ax.set_xlim(0.005, 1)
ax.set_title(f"GPU roofline, best block per point ({gpu_name})\nhollow = working set fits in L2")
ax.legend(fontsize=7, ncol=2)
save(fig, "roofline.png")

pts["pct_of_peak_bw"] = 100 * pts.gbytes / bw_peak
pts["fits_L2"] = pts.traffic < L2_BYTES
table(pts[["matrix", "kernel", "block", "ai", "gflops", "gbytes", "pct_of_peak_bw", "fits_L2"]],
      "Roofline points (best block)")

# ------------------------------------------------------------------ speedup
if cpu is not None and len(cpu):
    seq = cpu[cpu.impl == "csr_seq"].set_index("matrix").ms
    omp = cpu[cpu.impl.str.startswith("omp_csr")].groupby("matrix").ms.min()   # best threads/partition
    sp = b256.copy()
    sp["T_cpu_seq_ms"] = sp.matrix.map(seq)
    sp["T_cpu_omp_ms"] = sp.matrix.map(omp)
    sp["S_seq_kernel"] = sp.T_cpu_seq_ms / sp.ms
    sp["S_seq_xfer"] = sp.T_cpu_seq_ms / sp.ms_xfer
    sp["S_omp_kernel"] = sp.T_cpu_omp_ms / sp.ms
    sp["S_omp_xfer"] = sp.T_cpu_omp_ms / sp.ms_xfer
    table(sp[["matrix", "kernel", "ms", "ms_xfer", "xfer_pct", "T_cpu_seq_ms", "T_cpu_omp_ms",
              "S_seq_kernel", "S_seq_xfer", "S_omp_kernel", "S_omp_xfer"]],
          "Speedup S = T_cpu / T_gpu at block 256 (kernel only vs with H2D+D2H)")
    table(cpu, "CPU baselines")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    for ax, base, title in [(axes[0], "seq", "vs sequential CSR (1 core)"),
                            (axes[1], "omp", "vs OpenMP CSR (best threads and partition)")]:
        for i, k in enumerate(KERNELS):
            d = sp[sp.kernel == k].set_index("matrix").reindex(mats)
            x = range(len(mats))
            ax.bar([j + (i - 1) * w for j in x], d[f"S_{base}_kernel"], w, color=COLORS[k], label=f"{k} kernel only")
            ax.bar([j + (i - 1) * w for j in x], d[f"S_{base}_xfer"], w, color="none",
                   edgecolor="k", hatch="//", lw=0.5)
        ax.axhline(1, c="k", lw=0.8)
        ax.set_yscale("log")
        ax.set_xticks(range(len(mats)))
        ax.set_xticklabels(mats, rotation=20)
        ax.set_title(title)
    axes[0].set_ylabel("speedup (log); hatched = with H2D+D2H")
    axes[0].legend(fontsize=8)
    save(fig, "speedup.png")

# ------------------------------------------------------------------ divergence vs variance
d = b256.pivot(index="matrix", columns="kernel", values="ms").reset_index().merge(rows, on="matrix")
d["scalar_over_vector"] = d.scalar / d.vector
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(d.warp_ineff, d.scalar_over_vector)
for _, r in d.iterrows():
    ax.annotate(r.matrix, (r.warp_ineff, r.scalar_over_vector), fontsize=8)
ax.axhline(1, c="gray", lw=0.8)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("warp inefficiency of thread-per-row (from row lengths)")
ax.set_ylabel("t_scalar / t_vector (>1: vector wins)")
ax.set_title("Row-length variance vs which CSR kernel wins")
save(fig, "variance_vs_kernel.png")
table(d[["matrix", "mean", "cv", "max", "warp_ineff", "short_rows_pct", "scalar", "vector", "ell",
         "scalar_over_vector"]], "Row-length variance vs kernel time (ms, block 256)")

# ------------------------------------------------------------------ Nsight Compute
ncu_path = RES / "ncu.csv"
if ncu_path.exists() and ncu_path.stat().st_size > 0:
    n = pd.read_csv(ncu_path)
    n["value"] = pd.to_numeric(n["Metric Value"].astype(str).str.replace(",", ""), errors="coerce")
    w_ = n.pivot_table(index=["kernel", "matrix", "block"], columns="Metric Name", values="value").reset_index()
    ren = {
        "smsp__thread_inst_executed_per_inst_executed.ratio": "threads_per_warp_inst",
        "l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio": "sectors_per_req",
        "dram__bytes_read.sum": "dram_read_B",
        "dram__bytes_write.sum": "dram_write_B",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram_pct_peak",
        "lts__t_sector_hit_rate.pct": "L2_hit_pct",
        "sm__warps_active.avg.pct_of_peak_sustained_active": "achieved_occupancy_pct",
        "sm__maximum_warps_per_active_sm.pct": "theoretical_occupancy_pct",
        "gpu__time_duration.sum": "ncu_time_ns",
        "smsp__sass_average_branch_targets_threads_uniform.pct": "branch_uniform_pct",
    }
    w_ = w_.rename(columns=ren)
    w_["warp_efficiency_pct"] = 100 * w_.threads_per_warp_inst / 32
    w_.to_csv(FIG / "ncu_wide.csv", index=False)
    cols = [c for c in ["kernel", "matrix", "block", "warp_efficiency_pct", "branch_uniform_pct",
                        "sectors_per_req", "L2_hit_pct", "dram_read_B", "dram_pct_peak",
                        "achieved_occupancy_pct", "theoretical_occupancy_pct", "ncu_time_ns"] if c in w_]
    n256 = w_[w_.block == 256]
    table(n256[cols], "Nsight Compute at block 256 (one cold-cache launch)")
    md.append("\n`warp_efficiency_pct` = active threads per executed warp instruction / 32 "
              "(divergence). `sectors_per_req` = 32-byte sectors per global load request: "
              "a full warp of contiguous 4-byte loads needs 4, every lane in its own sector needs 32. "
              "Values below 4 mean most lanes were idle (rows shorter than 32 in warp-per-row), "
              "not better-than-perfect coalescing. The `x[col]` gather is included in all kernels.\n")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for i, k in enumerate(KERNELS):
        dk = n256[n256.kernel == k].set_index("matrix").reindex(mats)
        x = range(len(mats))
        axes[0].bar([j + (i - 1) * w for j in x], dk.warp_efficiency_pct, w, color=COLORS[k], label=k)
        axes[1].bar([j + (i - 1) * w for j in x], dk.sectors_per_req, w, color=COLORS[k], label=k)
    axes[0].set_ylabel("warp execution efficiency (%)")
    axes[1].set_ylabel("sectors per global load request")
    axes[1].axhline(4, ls="--", c="gray", lw=1)
    for ax in axes:
        ax.set_xticks(range(len(mats)))
        ax.set_xticklabels(mats, rotation=20)
        ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.suptitle("Divergence (left) and coalescing (right), block 256")
    save(fig, "ncu_divergence_coalescing.png")

    # predicted vs measured divergence for the thread-per-row kernels
    pr = n256.merge(rows[["matrix", "warp_ineff"]], on="matrix")
    pr["predicted_pct"] = 100 / pr.warp_ineff
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for k in ["scalar", "ell"]:
        d_ = pr[pr.kernel == k]
        ax.scatter(d_.predicted_pct, d_.warp_efficiency_pct, color=COLORS[k], label=k, s=50)
        if k == "scalar":
            for _, r in d_.iterrows():
                ax.annotate(r.matrix, (r.predicted_pct, r.warp_efficiency_pct), fontsize=7,
                            xytext=(3, 3), textcoords="offset points")
    ax.annotate("ELL: ~100% on every matrix (fixed trip count K)", (28, 92), fontsize=7,
                color=COLORS["ell"])
    ax.plot([0, 100], [0, 100], "k--", lw=0.8)
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 105)
    ax.set_xlabel("predicted from row lengths: 100 / warp_ineff (%)")
    ax.set_ylabel("measured warp execution efficiency (%)")
    ax.set_title("Thread-per-row divergence: row lengths predict it")
    ax.legend(loc="lower right")
    save(fig, "warp_eff_predicted.png")
    table(pr[pr.kernel == "scalar"][["matrix", "warp_ineff", "predicted_pct", "warp_efficiency_pct"]],
          "Scalar kernel: predicted vs measured warp efficiency")

    # roofline on measured DRAM bytes (cold-cache single launch under ncu)
    nnz = rows.set_index("matrix").nnz
    w_["dram_B"] = w_.dram_read_B + w_.dram_write_B
    w_["ai_dram"] = 2 * w_.matrix.map(nnz) / w_.dram_B
    w_["gflops_ncu"] = 2 * w_.matrix.map(nnz) / w_.ncu_time_ns
    w_["dram_GBs"] = w_.dram_B / w_.ncu_time_ns
    r256 = w_[w_.block == 256]
    ridge = FP32_PEAK_GFLOPS / bw_peak
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, full in zip(axes, [True, False]):
        xs = [1e-3, 1e3] if full else [0.008, 0.5]
        import numpy as np
        xx = np.logspace(np.log10(xs[0]), np.log10(xs[1]), 200)
        ax.plot(xx, np.minimum(FP32_PEAK_GFLOPS, bw_peak * xx), "k--", lw=1,
                label=f"roof: min({FP32_PEAK_GFLOPS / 1000:.1f} TFLOP/s, {bw_peak:.0f} GB/s x AI)")
        ax.plot(xx, np.minimum(FP32_PEAK_GFLOPS, bw_meas * xx), "k:", lw=1,
                label=f"measured {bw_meas:.0f} GB/s")
        for _, r in r256.iterrows():
            ax.scatter(r.ai_dram, r.gflops_ncu, color=COLORS[r.kernel],
                       marker=markers.get(r.matrix, "o"), s=50)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*xs)
        ax.set_xlabel("arithmetic intensity on measured DRAM bytes (flop/byte)")
        ax.set_ylabel("GFLOP/s")
        if full:
            ax.axvline(ridge, c="gray", lw=0.6)
            ax.annotate(f"ridge {ridge:.0f} flop/B", (ridge, 30), fontsize=8, rotation=90,
                        xytext=(3, 0), textcoords="offset points")
            ax.set_title("Full roofline")
        else:
            ax.set_ylim(1, 200)
            ax.set_title("Zoom on the SpMV region")
    for m in mats:
        axes[1].scatter([], [], marker=markers[m], color="gray", label=m)
    for k in KERNELS:
        axes[1].scatter([], [], marker="s", color=COLORS[k], label=k)
    axes[0].legend(fontsize=7, loc="upper left")
    axes[1].legend(fontsize=7, ncol=2, loc="lower right")
    fig.suptitle("GPU roofline with Nsight Compute DRAM bytes, block 256")
    save(fig, "roofline_dram.png")
    r256 = r256.assign(pct_theoretical=100 * r256.dram_GBs / bw_peak,
                       pct_measured=100 * r256.dram_GBs / bw_meas)
    table(r256[["kernel", "matrix", "dram_B", "ai_dram", "gflops_ncu", "dram_GBs",
                "pct_theoretical", "pct_measured", "dram_pct_peak"]],
          "Measured DRAM traffic and bandwidth (Nsight Compute, block 256)")

    sw = w_[w_.matrix.isin(CONTRAST)]
    if sw.block.nunique() > 1:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, m in zip(axes, CONTRAST):
            for k in KERNELS:
                dk = sw[(sw.matrix == m) & (sw.kernel == k)].sort_values("block")
                ax.plot(dk.block, dk.achieved_occupancy_pct, "o-", color=COLORS[k], label=k)
            ax.set_xscale("log", base=2)
            ax.set_xticks([32, 64, 128, 256, 512, 1024])
            ax.set_xticklabels([32, 64, 128, 256, 512, 1024])
            ax.set_title(m)
            ax.set_xlabel("threads per block")
            ax.set_ylabel("achieved occupancy (%)")
        axes[0].legend()
        save(fig, "ncu_occupancy_block.png")
        table(sw[cols].sort_values(["matrix", "kernel", "block"]), "Nsight Compute block sweep")

(FIG / "summary.md").write_text("\n".join(md) + "\n")
print(f"wrote {FIG}/summary.md and {len(list(FIG.glob('*.png')))} figures")
