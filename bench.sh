#!/bin/sh
# bench.sh - compares sequential, OpenMP, MPI and hybrid runs.
#
# Each mode uses the same number of cores (CORES, default 4):
#   sequential  1 rank  x 1 thread
#   openmp      1 rank  x CORES threads
#   mpi         CORES ranks x 1 thread
#   hybrid      2 ranks x 2 threads
#
# Each run is repeated REPEATS times; the fastest time is used.
# Output: printed table and bench_results.csv.
#
# Usage: N=512 STEPS=300 ./bench.sh      (mpirun and ./hydro must be ready)

N=${N:-512}
STEPS=${STEPS:-300}
CORES=${CORES:-4}
REPEATS=${REPEATS:-3}
SCENARIO=${SCENARIO:-dam}
STATE=bench_state.txt

# run_mode NAME RANKS THREADS -> prints: NAME RANKS THREADS best_time comm_time
run_mode() {
    name=$1; ranks=$2; threads=$3
    best=""; bestcomm=""
    i=0
    while [ $i -lt "$REPEATS" ]; do
        line=$(OMP_NUM_THREADS=$threads mpirun -np "$ranks" ./hydro "$N" "$STEPS" "$threads" "$SCENARIO" "$STATE" | grep RESULT)
        t=$(echo "$line" | sed 's/.* time=\([^ ]*\) .*/\1/')
        c=$(echo "$line" | sed 's/.* comm=\([^ ]*\) .*/\1/')
        if [ -z "$best" ] || awk "BEGIN{exit !($t < $best)}"; then
            best=$t; bestcomm=$c
        fi
        i=$((i + 1))
    done
    echo "$name $ranks $threads $best $bestcomm"
}

{
    run_mode sequential 1 1
    run_mode openmp 1 "$CORES"
    run_mode mpi "$CORES" 1
    run_mode hybrid 2 2
} > bench_raw.txt

awk -v N="$N" -v steps="$STEPS" -v cores="$CORES" '
BEGIN {
    printf "name,ranks,threads,cores,time_s,speedup,efficiency,comm_pct\n" > "bench_results.csv"
    printf "HydroSim benchmark: N=%d, steps=%d, cores=%d\n", N, steps, cores
    printf "%-11s %5s %7s %9s %8s %10s %10s\n", "mode", "ranks", "threads", "time(s)", "speedup", "efficiency", "comm(%)"
}
{
    name = $1; ranks = $2; threads = $3; t = $4; comm = $5
    if (name == "sequential") base = t
    cores_used = ranks * threads
    speedup = base / t
    eff = speedup / cores_used
    comm_pct = 100 * comm / t
    printf "%-11s %5d %7d %9.4f %8.2f %10.2f %10.1f\n", name, ranks, threads, t, speedup, eff, comm_pct
    printf "%s,%d,%d,%d,%.4f,%.3f,%.3f,%.2f\n", name, ranks, threads, cores_used, t, speedup, eff, comm_pct >> "bench_results.csv"
}' bench_raw.txt

rm -f bench_raw.txt
echo "Saved: bench_results.csv"
