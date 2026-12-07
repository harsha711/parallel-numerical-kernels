#!/bin/bash
# HW3 experiment driver. Run from SpMV/ on an ARC GPU node (inside salloc):
#
#   nohup bash scripts/run_hw3.sh > run_hw3.log 2>&1 &
#
# Collects everything the report needs into one results directory, so the
# analysis can be done later without a GPU:
#
#   env.txt          GPU / CPU / CUDA versions, peak DRAM bandwidth
#   bandwidth.csv    measured device bandwidth (copy kernel), roofline ceiling
#   rowstats.csv     per-matrix row-length statistics (divergence, ELL padding)
#   gpu_sweep.csv    every matrix x kernel x block size (Report 1 and 2)
#   gpu_repeat.csv   block 256 repeated REPEATS times, for error bars
#   cpu.csv          sequential CSR and OpenMP CSR baselines (T_cpu)
#   ncu.csv          Nsight Compute counters: divergence, coalescing, DRAM bytes
#   sources.sha256   hashes of the kernels, harness and binaries that were measured
#   failures.txt     every run that failed or produced no usable output
#   logs/            raw output of every run
#
# Exits nonzero if any measurement failed, so a bad run cannot pass silently.
#
# Each step can be skipped with SKIP_<STEP>=1 (BUILD BW STATS SWEEP REPEAT CPU NCU).

set -u
cd "$(dirname "$0")/.."

export PATH=/usr/local/cuda/bin:$PATH

GPU_ARCH=${GPU_ARCH:-sm_89}                       # RTX 4060 Ti; sm_70 on V100
MATS=${MATS:-"dictionary28 D6-6 bfly roadNet-CA pkustk14 Ga3As3H12"}
KERNELS=${KERNELS:-"scalar vector ell"}
BLOCKS=${BLOCKS:-"32 64 128 256 512 1024"}
REPEATS=${REPEATS:-3}
OMP_BIN=${OMP_BIN:-$HOME/hw2/spmv_omp_csr}        # HW2 OpenMP CSR baseline
OMP_THREADS=${OMP_THREADS:-"1 8 16 32"}         # 8 = HW2 main config
NCU_MATS=${NCU_MATS:-$MATS}                       # matrices profiled at block 256
NCU_SWEEP_MATS=${NCU_SWEEP_MATS:-"roadNet-CA pkustk14"}   # profiled at every block

OUT=${OUT:-results/$(hostname)-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT/logs"
echo "results -> $OUT"

step() { echo; echo "=== $(date +%T) $* ==="; }
mtx()  { echo "matrices/$1.mtx"; }

FAILS=0
fail() { FAILS=$((FAILS + 1)); echo "  FAIL: $*"; echo "$*" >> "$OUT/failures.txt"; }
: > "$OUT/failures.txt"
mkdir -p "$OUT/logs/gpu"

# ---------------------------------------------------------------- build
if [ "${SKIP_BUILD:-0}" != 1 ]; then
    step "build (GPU_ARCH=$GPU_ARCH)"
    make clean >/dev/null
    make all GPU_ARCH="$GPU_ARCH" > "$OUT/logs/build.log" 2>&1 || {
        echo "build failed, see $OUT/logs/build.log"; exit 1; }
    nvcc -O3 -arch="$GPU_ARCH" -o scripts/bw_test scripts/bw_test.cu \
        >> "$OUT/logs/build.log" 2>&1 || echo "bw_test build failed (non-fatal)"
fi

for m in $MATS; do
    [ -f "$(mtx "$m")" ] || { echo "missing $(mtx "$m")"; exit 1; }
done

# what exactly was measured
sha256sum src/*.cu src/*.c include/*.h Makefile scripts/*.sh scripts/*.cu \
    spmv_csr spmv_cuda_scalar spmv_cuda_vector spmv_cuda_ell "$OMP_BIN" \
    > "$OUT/sources.sha256" 2>> "$OUT/logs/hash.err"

# ---------------------------------------------------------------- environment
step "environment"
{
    echo "host: $(hostname)   date: $(date)   job: ${SLURM_JOB_ID:-none}"
    echo; nvidia-smi
    echo; nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,clocks.max.memory,pcie.link.gen.max,pcie.link.width.max --format=csv
    echo; nvcc --version
    echo; lscpu
    # DRAM peak = memory clock (MHz) * 2 (DDR) * bus width (bits) / 8
    echo; echo "bus width (bits): $(nvidia-smi -q | grep -i 'Bus Width' | head -1)"
} > "$OUT/env.txt" 2>&1

# ---------------------------------------------------------------- bandwidth
if [ "${SKIP_BW:-0}" != 1 ] && [ -x scripts/bw_test ]; then
    step "device bandwidth"
    scripts/bw_test > "$OUT/bandwidth.csv" 2> "$OUT/logs/bw_test.err" \
        && grep -q "^triad," "$OUT/bandwidth.csv" || fail "bw_test (see logs/bw_test.err)"
    cat "$OUT/bandwidth.csv"
fi

# ---------------------------------------------------------------- row stats
# Row lengths as the harness sees them: symmetric files store one triangle and
# the harness mirrors every off-diagonal entry, so count both (i,j) and (j,i).
#   cv          = std/mean of row length (row-length variance, normalized)
#   warp_ineff  = sum over 32-row warps of max(len) / sum of len
#                 work a thread-per-row warp does vs the work it needs
#                 (1.0 = no divergence)
#   short_rows  = % rows with < 32 nnz (idle lanes in warp-per-row)
if [ "${SKIP_STATS:-0}" != 1 ]; then
    step "row-length statistics"
    echo "matrix,rows,cols,nnz,mean,std,cv,min,max,empty_rows,short_rows_pct,warp_ineff,ell_slots,ell_pad_pct" \
        > "$OUT/rowstats.csv"
    for m in $MATS; do
        awk -v name="$m" '
            NR==1 { sym = (tolower($0) ~ /symmetric/); next }
            /^%/  { next }
            !hdr  { rows=$1; cols=$2; hdr=1; next }
            { len[$1-1]++; nnz++; if (sym && $1!=$2) { len[$2-1]++; nnz++ } }
            END {
                mn=1e18; mx=0; s=0; s2=0; empty=0; short=0
                for (i=0;i<rows;i++) { l=len[i]+0; s+=l; s2+=l*l
                    if (l<mn) mn=l; if (l>mx) mx=l; if (l==0) empty++; if (l<32) short++ }
                mean=s/rows; var=s2/rows-mean*mean; sd=(var>0)?sqrt(var):0
                wmax=0; wsum=0
                for (w=0; w<rows; w+=32) { m=0
                    for (i=w;i<w+32 && i<rows;i++) if (len[i]+0>m) m=len[i]+0
                    wmax+=m*((rows-w<32)?rows-w:32) }
                slots=rows*mx
                printf "%s,%d,%d,%d,%.3f,%.3f,%.3f,%d,%d,%d,%.2f,%.3f,%.0f,%.2f\n",
                    name, rows, cols, nnz, mean, sd, (mean>0)?sd/mean:0, mn, mx,
                    empty, 100*short/rows, (s>0)?wmax/s:0, slots, 100*(slots-nnz)/slots
            }' "$(mtx "$m")" >> "$OUT/rowstats.csv"
    done
    column -s, -t "$OUT/rowstats.csv"
fi

CSV_HEADER=$(./spmv_cuda_scalar --csv-header)

run_gpu() {   # kernel matrix block csvfile tag
    local k=$1 m=$2 b=$3 f=$4 tag=$5 line raw
    raw="$OUT/logs/gpu/${tag}_${k}_${m}_b$b.out"
    # keep the full stdout; the matrix reader prints a progress line before the CSV row
    ./spmv_cuda_"$k" "$(mtx "$m")" --block="$b" --csv > "$raw" 2>> "$OUT/logs/gpu_errors.log"
    local rc=$?
    line=$(grep "^matrices/" "$raw" | tail -1)
    if [ -n "$line" ]; then
        echo "$k,$line" >> "$f"
        echo "  $k $m block=$b -> $(echo "$line" | cut -d, -f9,13,18)"
        # harness exits nonzero on FAIL; check both
        [ "$rc" = 0 ] && [ "$(echo "$line" | cut -d, -f18)" = PASS ] \
            || fail "gpu $tag $k $m block=$b: rc=$rc check=$(echo "$line" | cut -d, -f18)"
    else
        echo "$k,$(mtx "$m"),,,,$b,,,,,,,,,,,,,SETUP_FAIL(rc=$rc)," >> "$f"
        fail "gpu $tag $k $m block=$b: no CSV row (rc=$rc), see $raw and logs/gpu_errors.log"
    fi
}

# ---------------------------------------------------------------- block sweep
if [ "${SKIP_SWEEP:-0}" != 1 ]; then
    step "GPU sweep: kernels x matrices x blocks"
    echo "kernel,$CSV_HEADER" > "$OUT/gpu_sweep.csv"
    for m in $MATS; do for k in $KERNELS; do for b in $BLOCKS; do
        run_gpu "$k" "$m" "$b" "$OUT/gpu_sweep.csv" sweep
    done; done; done
fi

# ---------------------------------------------------------------- repeats
if [ "${SKIP_REPEAT:-0}" != 1 ]; then
    step "GPU repeats at block 256 (x$REPEATS)"
    echo "rep,kernel,$CSV_HEADER" > "$OUT/gpu_repeat.csv"
    for r in $(seq 1 "$REPEATS"); do
        for m in $MATS; do for k in $KERNELS; do
            tmp=$(mktemp); echo -n > "$tmp"
            run_gpu "$k" "$m" 256 "$tmp" "rep$r"
            sed "s/^/$r,/" "$tmp" >> "$OUT/gpu_repeat.csv"; rm -f "$tmp"
        done; done
    done
fi

# ---------------------------------------------------------------- CPU baselines
if [ "${SKIP_CPU:-0}" != 1 ]; then
    step "CPU baselines"
    echo "matrix,impl,threads,ms,gflops,gbytes" > "$OUT/cpu.csv"
    parse_cpu() {  # matrix impl threads logfile
        local row
        row=$(grep -E "benchmarking" "$4" | tail -1 | \
            sed -nE 's/.*:[[:space:]]*([0-9.]+) ms \([[:space:]]*([0-9.]+) GFLOP\/s[[:space:]]+([0-9.]+) GB\/s.*/\1,\2,\3/p')
        if [ -z "$row" ]; then
            fail "cpu $2 t=$3 $1: no timing line, see $4"; return
        fi
        # sequential spmv_csr has no check; the OpenMP harness prints PASS/FAIL
        if [ "$2" != csr_seq ] && ! grep -q "correctness: PASS" "$4"; then
            fail "cpu $2 t=$3 $1: correctness not PASS, see $4"; return
        fi
        echo "$1,$2,$3,$row" >> "$OUT/cpu.csv"
    }
    for m in $MATS; do
        log="$OUT/logs/cpu_csr_$m.log"
        ./spmv_csr "$(mtx "$m")" > "$log" 2>&1
        parse_cpu "$m" csr_seq 1 "$log"
        if [ -x "$OMP_BIN" ]; then
            for t in $OMP_THREADS; do
                log="$OUT/logs/cpu_omp_${m}_t$t.log"
                OMP_NUM_THREADS=$t OMP_PROC_BIND=close OMP_PLACES=cores \
                    "$OMP_BIN" "$(mtx "$m")" > "$log" 2>&1
                parse_cpu "$m" omp_csr "$t" "$log"
                # HW2's best CSR policy on the high-variance matrices
                log="$OUT/logs/cpu_omp_nnz_${m}_t$t.log"
                OMP_NUM_THREADS=$t OMP_PROC_BIND=close OMP_PLACES=cores \
                    "$OMP_BIN" "$(mtx "$m")" --partition=nnz > "$log" 2>&1
                parse_cpu "$m" omp_csr_nnz "$t" "$log"
            done
        fi
        tail -n +2 "$OUT/cpu.csv" | grep "^$m," | sed 's/^/  /'
    done
fi

# ---------------------------------------------------------------- Nsight Compute
# smsp__thread_inst_executed_per_inst_executed.ratio : avg active threads per
#     warp instruction (32 = no divergence)          -> warp divergence
# sectors / requests on global loads : 4 = fully coalesced 32-bit loads,
#     32 = every lane in its own sector               -> coalescing
# dram__bytes_read/write : real DRAM traffic (L2 hits excluded)
NCU_METRICS=gpu__time_duration.sum,\
smsp__thread_inst_executed_per_inst_executed.ratio,\
smsp__sass_average_branch_targets_threads_uniform.pct,\
l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio,\
dram__bytes_read.sum,dram__bytes_write.sum,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
lts__t_sector_hit_rate.pct,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
sm__maximum_warps_per_active_sm.pct

run_ncu() {  # kernel matrix block
    local k=$1 m=$2 b=$3 tmp
    tmp=$(mktemp)
    # --no-check: the first launch is the warm-up; profile exactly that one
    ncu --csv --print-units base --launch-count 1 --metrics "$NCU_METRICS" \
        ./spmv_cuda_"$k" "$(mtx "$m")" --block="$b" --iters=1 --no-check \
        > "$tmp" 2> "$OUT/logs/ncu_${k}_${m}_b$b.err"
    # keep only ncu's CSV rows (they start with a quote), tag with the run
    local rows expect
    rows=$(grep '^"' "$tmp" | tail -n +2)
    expect=$(echo "$NCU_METRICS" | tr ',' '\n' | grep -c .)
    if [ "$(echo "$rows" | grep -c .)" -eq "$expect" ]; then
        echo "$rows" | sed "s/^/$k,$m,$b,/" >> "$OUT/ncu.csv"
    else
        fail "ncu $k $m block=$b: $(echo "$rows" | grep -c .) of $expect metrics, see logs/ncu_${k}_${m}_b$b.err"
    fi
    rm -f "$tmp"
}

if [ "${SKIP_NCU:-0}" != 1 ] && command -v ncu >/dev/null; then
    step "Nsight Compute counters"
    hdr=$(ncu --csv --print-units base --launch-count 1 --metrics gpu__time_duration.sum \
            ./spmv_cuda_scalar "$(mtx dictionary28)" --iters=1 --no-check 2>/dev/null \
          | grep '^"' | head -1)
    echo "kernel,matrix,block,$hdr" > "$OUT/ncu.csv"
    for m in $NCU_MATS; do for k in $KERNELS; do
        echo "  ncu $k $m block=256"; run_ncu "$k" "$m" 256
    done; done
    for m in $NCU_SWEEP_MATS; do for k in $KERNELS; do for b in $BLOCKS; do
        [ "$b" = 256 ] && continue
        echo "  ncu $k $m block=$b"; run_ncu "$k" "$m" "$b"
    done; done; done
fi

step "done -> $OUT"
ls -la "$OUT"
if [ "$FAILS" -gt 0 ]; then
    echo "$FAILS measurement(s) FAILED, see $OUT/failures.txt"
    exit 1
fi
echo "all measurements passed"
