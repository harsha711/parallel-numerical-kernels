#!/usr/bin/env python3
"""Build every report figure and table from measured results; nothing here is typed in by hand.

Usage: python tools/make_plots.py [results/c10] [plots]
Reads spark.csv, shuffle.csv and event-logs/ from the results directory, plus the
HW1-HW3 result files next to this homework. Writes PNGs and CSV tables to the output.
"""

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from event_metrics import log_files

ROOT = HERE.parent
COURSE = ROOT.parents[2]
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/c10"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "plots"
MATRICES = ("D6-6", "dictionary28", "bfly", "Ga3As3H12", "pkustk14", "roadNet-CA")
PARTITIONS = (1, 2, 4, 8, 16, 32)
CORES = (1, 2, 4, 8, 16)
SCALE_P = 16
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SCHEME = {
    "join": dict(color="#2a78d6", marker="o", linestyle="-", label="join"),
    "broadcast": dict(color="#eb6834", marker="s", linestyle="--", label="broadcast"),
}
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
MARKERS = "osD^vP"

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.dpi": 170,
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "lines.markersize": 5, "axes.axisbelow": True,
})


def short(path):
    return Path(path).stem


def read_csv(path):
    with open(path) as stream:
        return list(csv.DictReader(stream))


def write_table(name, fields, rows):
    with open(OUT / name, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def cores_of(row):
    return int(row["master"].split("[")[1].rstrip("]"))


def load_runs():
    runs = {}
    for row in read_csv(RESULTS / "spark.csv"):
        key = (short(row["matrix"]), row["scheme"], cores_of(row), int(row["partitions"]))
        runs[key] = row
    return runs


def load_shuffle():
    """Mean per-SpMV event metrics by app, over the measure-* groups only."""
    groups = defaultdict(list)
    for row in read_csv(RESULTS / "shuffle.csv"):
        if row["job_group"].startswith("measure-"):
            groups[row["app_id"]].append(row)
    return {
        app: {key: statistics.mean(float(row[key]) for row in rows) for key in rows[0] if key not in ("app_id", "job_group")}
        for app, rows in groups.items()
    }


def load_stage_bytes():
    """Per-app, per-operation costs of one SpMV (mean over measure-* groups).

    Operation is the stage name before " at ": join, reduceByKey or collect.
    """
    split = {}
    for path in log_files(RESULTS / "event-logs"):
        app, stage_names, stage_group = None, {}, {}
        groups = set()
        totals = defaultdict(lambda: defaultdict(float))
        with open(path) as stream:
            for line in stream:
                event = json.loads(line)
                kind = event["Event"]
                if kind == "SparkListenerApplicationStart":
                    app = event["App ID"]
                elif kind == "SparkListenerJobStart":
                    group = event["Properties"].get("spark.jobGroup.id", "")
                    for info in event["Stage Infos"]:
                        stage_names[info["Stage ID"]] = info["Stage Name"].split(" at ")[0]
                        stage_group[info["Stage ID"]] = group
                elif kind == "SparkListenerStageCompleted":
                    info = event["Stage Info"]
                    if stage_group.get(info["Stage ID"], "").startswith("measure-"):
                        groups.add(stage_group[info["Stage ID"]])
                        totals[stage_names[info["Stage ID"]]]["wall_ms"] += info["Completion Time"] - info["Submission Time"]
                elif kind == "SparkListenerTaskEnd" and stage_group.get(event["Stage ID"], "").startswith("measure-"):
                    metrics = event.get("Task Metrics") or {}
                    record = totals[stage_names[event["Stage ID"]]]
                    record["write"] += metrics.get("Shuffle Write Metrics", {}).get("Shuffle Bytes Written", 0)
                    record["tasks"] += 1
                    record["run_ms"] += metrics.get("Executor Run Time", 0)
                    record["gc_ms"] += metrics.get("JVM GC Time", 0)
                    record["spill_disk"] += metrics.get("Disk Bytes Spilled", 0)
                    record["spill_memory"] += metrics.get("Memory Bytes Spilled", 0)
        split[app] = {name: {key: value / len(groups) for key, value in record.items()} for name, record in totals.items()}
    return split


def table_stage_costs(runs, stage_bytes):
    """One row per run and operation: wall time, task count, GC and spill."""
    rows = []
    for (matrix, scheme, cores, partitions), run in sorted(runs.items()):
        for operation, record in stage_bytes.get(run["app_id"], {}).items():
            rows.append((matrix, scheme, cores, partitions, operation, round(record["wall_ms"]), round(record["tasks"]), round(record["run_ms"]), round(record["gc_ms"]), round(record["write"] / 2**20, 2), round(record["spill_disk"] / 2**20, 1), round(record["spill_memory"] / 2**20, 1)))
    write_table("stage_costs.csv", ("matrix", "scheme", "cores", "partitions", "operation", "wall_ms", "tasks", "task_run_ms", "gc_ms", "shuffle_write_mib", "spill_disk_mib", "spill_memory_mib"), rows)


def plot_stage_breakdown(runs, stage_bytes, cores=16, partitions=16):
    """Stacked per-stage wall time at the largest fair configuration."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=False)
    fig.suptitle(f"Per-stage wall time of one SpMV, {cores} cores, {partitions} partitions", x=0.01, ha="left", fontsize=11)
    colors = {"join": SERIES[0], "reduceByKey": SERIES[1], "collect": SERIES[2]}
    for axis, scheme in zip(axes, SCHEME):
        bottoms = [0.0] * len(MATRICES)
        for operation, color in colors.items():
            values = []
            for matrix in MATRICES:
                run = runs.get((matrix, scheme, cores, partitions))
                values.append(stage_bytes.get(run["app_id"], {}).get(operation, {}).get("wall_ms", 0) if run else 0)
            if any(values):
                axis.bar(range(len(MATRICES)), values, 0.7, bottom=bottoms, color=color, label=operation, edgecolor="#fcfcfb", linewidth=1)
                bottoms = [b + v for b, v in zip(bottoms, values)]
        axis.set_title(scheme)
        axis.set_xticks(range(len(MATRICES)), MATRICES, fontsize=7.5)
        axis.grid(axis="x", visible=False)
        axis.set_ylabel("ms")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "stage_breakdown.png")
    plt.close(fig)


def facet(title):
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.2), sharex=True)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    return fig, axes.flatten()


def plain_log_ticks(axis):
    """Label 1/2/5 steps as plain numbers so narrow log panels stay readable."""
    axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}" if value >= 1 else f"{value:g}"))
    axis.yaxis.set_minor_locator(NullLocator())
    # Start the axis at a labelled 1/2/5 step so the lowest line never sits below every label.
    low, high = axis.get_ylim()
    exponent = math.floor(math.log10(low))
    steps = [m * 10.0**e for e in (exponent - 1, exponent) for m in (1, 2, 5)]
    axis.set_ylim(max(s for s in steps if s <= low), high)


def finish(fig, name, handles=None, labels=None):
    for axis in fig.axes:
        if axis.get_yscale() == "log" and name.startswith(("partitions", "shuffle")):
            plain_log_ticks(axis)
    if handles:
        fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / name)
    plt.close(fig)


def plot_partitions(runs, cores):
    fig, axes = facet(f"Median SpMV time vs partitions, {cores} cores")
    for axis, matrix in zip(axes, MATRICES):
        for scheme, style in SCHEME.items():
            points = [(p, float(runs[matrix, scheme, cores, p]["median_ms"])) for p in PARTITIONS if (matrix, scheme, cores, p) in runs]
            if points:
                axis.plot(*zip(*points), **style)
        axis.set(title=matrix, xscale="log", yscale="log")
        axis.set_xticks(PARTITIONS, [str(p) for p in PARTITIONS])
        axis.minorticks_off()
    for axis in axes[3:]:
        axis.set_xlabel("partitions")
    for axis in axes[::3]:
        axis.set_ylabel("ms (log)")
    finish(fig, f"partitions_runtime_c{cores}.png", *axes[0].get_legend_handles_labels())


def plot_shuffle(runs, shuffle, cores):
    fig, axes = facet(f"Shuffle bytes written per SpMV vs partitions, {cores} cores")
    table = []
    for axis, matrix in zip(axes, MATRICES):
        for scheme, style in SCHEME.items():
            points = []
            for p in PARTITIONS:
                run = runs.get((matrix, scheme, cores, p))
                if run and run["app_id"] in shuffle:
                    metrics = shuffle[run["app_id"]]
                    points.append((p, metrics["shuffle_write_bytes"] / 2**20))
                    table.append((matrix, scheme, cores, p, int(metrics["stages"]), round(metrics["shuffle_write_bytes"] / 2**20, 2), round(metrics["shuffle_read_bytes"] / 2**20, 2)))
            if points:
                axis.plot(*zip(*points), **style)
        axis.set(title=matrix, xscale="log", yscale="log")
        axis.set_xticks(PARTITIONS, [str(p) for p in PARTITIONS])
        axis.minorticks_off()
    for axis in axes[3:]:
        axis.set_xlabel("partitions")
    for axis in axes[::3]:
        axis.set_ylabel("MiB (log)")
    finish(fig, f"shuffle_bytes_c{cores}.png", *axes[0].get_legend_handles_labels())
    write_table(f"shuffle_c{cores}.csv", ("matrix", "scheme", "cores", "partitions", "stages", "write_mib", "read_mib"), table)


def table_stage_split(runs, stage_bytes, cores):
    rows = []
    for matrix in MATRICES:
        for scheme in SCHEME:
            for p in PARTITIONS:
                run = runs.get((matrix, scheme, cores, p))
                split = stage_bytes.get(run["app_id"]) if run else None
                if split is not None:
                    written = {name: record["write"] / 2**20 for name, record in split.items()}
                    rows.append((matrix, scheme, p, round(written.get("join", 0), 2), round(written.get("reduceByKey", 0), 2), run["nnz"], run["rows"]))
    write_table(f"shuffle_by_operation_c{cores}.csv", ("matrix", "scheme", "partitions", "join_write_mib", "reduceByKey_write_mib", "nnz", "rows"), rows)


def plot_scaling(runs):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4), sharey=True)
    fig.suptitle(f"Strong scaling at {SCALE_P} partitions (speedup vs own 1-core time)", x=0.01, ha="left", fontsize=11)
    table = []
    for axis, scheme in zip(axes, SCHEME):
        for index, matrix in enumerate(MATRICES):
            times = {c: float(runs[matrix, scheme, c, SCALE_P]["median_ms"]) for c in CORES if (matrix, scheme, c, SCALE_P) in runs}
            for c, ms in times.items():
                speedup = times[1] / ms if 1 in times else None
                table.append((matrix, scheme, c, round(ms, 1), speedup and round(speedup, 2), speedup and round(speedup / c, 3)))
            if 1 in times:
                axis.plot(list(times), [times[1] / ms for ms in times.values()], color=SERIES[index], marker=MARKERS[index], label=matrix)
        axis.plot(CORES, CORES, color=MUTED, linestyle=":", linewidth=1.2, label="ideal")
        axis.set(title=scheme, xscale="log", yscale="log", xlabel="executor cores")
        axis.set_xticks(CORES, [str(c) for c in CORES])
        axis.set_yticks(CORES, [str(c) for c in CORES])
        axis.minorticks_off()
    axes[0].set_ylabel("speedup")
    handles, labels = axes[0].get_legend_handles_labels()
    if labels:
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(OUT / "strong_scaling.png")
    plt.close(fig)
    write_table("scaling.csv", ("matrix", "scheme", "cores", "median_ms", "speedup", "efficiency"), table)


def native_baselines():
    """Best ms per SpMV by (model, matrix). Earlier homeworks; different nodes, float32."""
    base = defaultdict(dict)
    for row in read_csv(COURSE / "hw1/SpMV/analysis/results/results.csv"):
        if row["ranks"] == "16":
            current = base["MPI, 16 ranks (HW1)"].get(row["matrix"], float("inf"))
            base["MPI, 16 ranks (HW1)"][row["matrix"]] = min(current, float(row["ms_per_iter"]))
    for row in read_csv(COURSE / "hw2/hw2/SpMV/report/median_scaling.csv"):
        if row["kernel"] == "spmv_omp_csr" and row["threads"] == "16":
            base["OpenMP CSR, 16 threads (HW2)"][row["name"]] = float(row["ms"])
    for row in read_csv(COURSE / "hw3/SpMV-hw3/SpMV/results/full/cpu.csv"):
        if row["impl"] == "csr_seq":
            base["C CSR, 1 core (HW3)"][row["matrix"]] = float(row["ms"])
    for row in read_csv(COURSE / "hw3/SpMV-hw3/SpMV/results/full/gpu_sweep.csv"):
        name = short(row["matrix"])
        current = base["CUDA, best kernel + transfer (HW3)"].get(name, float("inf"))
        base["CUDA, best kernel + transfer (HW3)"][name] = min(current, float(row["ms_with_transfer"]))
    same_node = RESULTS.parent / "c10-native/cpu.csv"
    if same_node.exists():
        for row in read_csv(same_node):
            if row["impl"] == "csr_seq":
                base["C CSR, 1 core (c10)"][row["matrix"]] = float(row["ms"])
            elif row["impl"] == "omp_csr" and row["threads"] == "16":
                base["OpenMP CSR, 16 threads (c10)"][row["matrix"]] = float(row["ms"])
    return base


def python_baseline(runs):
    """Median of the sequential Python check over every application of each matrix."""
    return {m: statistics.median(float(r["sequential_ms"]) for k, r in runs.items() if k[0] == m) for m in MATRICES}


def plot_cross_model(runs):
    base = native_baselines()
    spark = {}
    for scheme in SCHEME:
        spark[f"Spark {scheme}, 16 cores"] = {
            m: min((float(runs[m, scheme, 16, p]["median_ms"]) for p in PARTITIONS if (m, scheme, 16, p) in runs), default=None)
            for m in MATRICES
        }
    python_seq = python_baseline(runs)
    # The HW3 C time is only a hardware reference in the text; Table 7 uses the c10 rerun.
    models = {name: values for name, values in base.items() if name != "C CSR, 1 core (HW3)"}
    models["Python loop, 1 core (c10)"] = python_seq
    models.update(spark)
    order = sorted(models, key=lambda name: statistics.mean(v for v in models[name].values() if v) if any(models[name].values()) else 0)

    fig, axis = plt.subplots(figsize=(9.2, 4.2))
    axis.set_title("Time for one SpMV by programming model (best configuration for each model)", loc="left", fontsize=11)
    for index, matrix in enumerate(MATRICES):
        xs, ys = [], []
        for position, name in enumerate(order):
            value = models[name].get(matrix)
            if value:
                xs.append(position)
                ys.append(value)
        axis.scatter(xs, ys, color=SERIES[index], marker=MARKERS[index], s=34, label=matrix, edgecolor="#fcfcfb", linewidth=0.6, zorder=3)
    axis.set_yscale("log")
    axis.set_ylabel("ms per SpMV (log)")
    axis.set_xticks(range(len(order)), [name.replace(", ", ",\n", 1).replace(" (", "\n(") for name in order], fontsize=7)
    axis.legend(frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "cross_model.png")
    plt.close(fig)

    rows = [[matrix] + [(round(models[name][matrix], 4) if models[name].get(matrix) else "") for name in order] for matrix in MATRICES]
    write_table("cross_model_ms.csv", ["matrix"] + order, rows)


def plot_cost_ladder(runs):
    """Single-core ladder: what each added software layer costs per nonzero."""
    c_seq = native_baselines().get("C CSR, 1 core (c10)") or native_baselines()["C CSR, 1 core (HW3)"]
    python_seq = python_baseline(runs)
    rows = []
    for matrix in MATRICES:
        run_b = runs.get((matrix, "broadcast", 1, SCALE_P))
        run_j = runs.get((matrix, "join", 1, SCALE_P))
        if not (run_b and run_j):
            continue
        nnz = int(run_b["nnz"])
        per_nnz = lambda ms: 1e6 * ms / nnz
        rows.append((matrix, nnz, per_nnz(c_seq[matrix]), per_nnz(python_seq[matrix]), per_nnz(float(run_b["median_ms"])), per_nnz(float(run_j["median_ms"]))))
    if not rows:
        return
    write_table("cost_ladder_ns_per_nnz.csv", ("matrix", "nnz", "c_csr", "python_loop", "spark_broadcast", "spark_join"), [[r[0], r[1]] + [round(v, 1) for v in r[2:]] for r in rows])
    fig, axis = plt.subplots(figsize=(9.2, 3.8))
    axis.set_title(f"Cost of each software layer on one core, {SCALE_P} partitions (ns per nonzero)", loc="left", fontsize=11)
    labels = ("C CSR", "Python loop", "Spark broadcast", "Spark join")
    width = 0.2
    for index, label in enumerate(labels):
        offsets = [position + (index - 1.5) * width for position in range(len(rows))]
        axis.bar(offsets, [row[index + 2] for row in rows], width * 0.9, color=SERIES[index], label=label)
    axis.set_yscale("log")
    axis.set_ylabel("ns per nonzero (log)")
    axis.set_xticks(range(len(rows)), [row[0] for row in rows])
    axis.grid(axis="x", visible=False)
    axis.legend(frameon=False, ncol=4, loc="upper left")
    axis.margins(y=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "cost_ladder.png")
    plt.close(fig)


def table_overheads(runs, shuffle):
    """Where the task time goes for the best configuration of each scheme at 16 cores."""
    rows = []
    for (matrix, scheme, cores, partitions), run in sorted(runs.items()):
        metrics = shuffle.get(run["app_id"])
        if metrics:
            rows.append((matrix, scheme, cores, partitions, round(float(run["median_ms"]), 1), round(float(run["sequential_ms"]), 1), round(metrics["executor_run_ms"]), round(metrics["executor_deserialize_ms"]), round(metrics["result_serialize_ms"]), int(metrics["stages"]), round(metrics["shuffle_write_bytes"] / 2**20, 2)))
    write_table("all_runs.csv", ("matrix", "scheme", "cores", "partitions", "median_ms", "python_seq_ms", "executor_run_ms", "executor_deserialize_ms", "result_serialize_ms", "stages", "shuffle_write_mib"), rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    assert all(row["check"] == "PASS" for row in runs.values()), "a run failed its correctness check"
    shuffle = load_shuffle()
    stage_bytes = load_stage_bytes()
    for cores in (4, 16):
        plot_partitions(runs, cores)
        plot_shuffle(runs, shuffle, cores)
        table_stage_split(runs, stage_bytes, cores)
    plot_scaling(runs)
    plot_cross_model(runs)
    plot_cost_ladder(runs)
    table_overheads(runs, shuffle)
    table_stage_costs(runs, stage_bytes)
    plot_stage_breakdown(runs, stage_bytes)
    print(f"{len(runs)} runs, all PASS; wrote {OUT}")


if __name__ == "__main__":
    main()
