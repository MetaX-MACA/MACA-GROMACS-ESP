#!/bin/bash
# Run the complete MACA-GROMACS-ESP benchmark suite.
#
# Every .tpr in benchmarks/systems/ is run in the GPU and CPU variants of
# its own method (ESP tpars: esp_gpu + esp_cpu; PME tpars: pme_gpu +
# pme_cpu) through run_md.sh, so outputs land in benchmarks/test/.
# Failures are collected and reported; the run continues. After all runs,
# a performance summary is extracted from the mdrun logs.
#
# Usage:
#   run_all.sh [mode ...]     default modes: esp_gpu esp_cpu pme_gpu pme_cpu
#
# Examples:
#   benchmarks/scripts/run_all.sh                 # full suite
#   benchmarks/scripts/run_all.sh esp_gpu pme_gpu # GPU-only comparison
#
# Environment (passed through to run_md.sh):
#   GMX        gmx executable to use                   (default: gmx)
#   NTOMP_CPU  OpenMP threads for CPU runs             (default: 64)
#   NTOMP_GPU  OpenMP threads for GPU runs             (default: 16)
#   GPU_NSTEPS MD steps for GPU perf runs              (default: 1000)
#   CPU_NSTEPS MD steps for CPU perf runs              (default: 100)
#   NSTEPS     override step count for all modes       (optional)
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BENCH_DIR=$(dirname "$SCRIPT_DIR")
SYSTEMS_DIR="$BENCH_DIR/systems"
RUN_DIR="$BENCH_DIR/test"

if [ "$#" -gt 0 ]; then
    for mode in "$@"; do
        case "$mode" in
            esp_gpu|esp_cpu|pme_gpu|pme_cpu) ;;
            *)
                printf 'Unknown mode: %s\nValid modes: esp_gpu esp_cpu pme_gpu pme_cpu\n' "$mode" >&2
                exit 2
                ;;
        esac
    done
    MODES=("$@")
else
    MODES=(esp_gpu esp_cpu pme_gpu pme_cpu)
fi

runs=()   # "system|tpr|mode" entries, in execution order
for tpr in "$SYSTEMS_DIR"/*/*.tpr; do
    [ -f "$tpr" ] || continue
    base=$(basename "$tpr" .tpr)
    system=$(basename "$(dirname "$tpr")")
    case "$base" in
        *esp*) method=esp ;;
        *pme*) method=pme ;;
        *)
            echo "[skip] $system/$base: cannot tell ESP from PME by filename" >&2
            continue
            ;;
    esac
    for mode in "${MODES[@]}"; do
        case "$mode" in
            "${method}_gpu"|"${method}_cpu") runs+=("$system|$tpr|$mode") ;;
            *) : ;;  # mode does not apply to this tpr's method
        esac
    done
done

if [ "${#runs[@]}" -eq 0 ]; then
    echo "No benchmark inputs found for modes: ${MODES[*]}" >&2
    exit 1
fi

mkdir -p "$RUN_DIR"
echo "================================================================"
echo "[run_all] ${#runs[@]} runs: ${MODES[*]}"
echo "[run_all] outputs: $RUN_DIR"
echo "================================================================"

failures=()
for entry in "${runs[@]}"; do
    IFS='|' read -r system tpr mode <<< "$entry"
    base=$(basename "$tpr" .tpr)
    echo
    echo "----------------------------------------------------------------"
    echo "[run_all] $system / $base / $mode"
    echo "----------------------------------------------------------------"
    if ! GMX="${GMX:-gmx}" NTOMP_CPU="${NTOMP_CPU:-64}" NTOMP_GPU="${NTOMP_GPU:-16}" \
            GPU_NSTEPS="${GPU_NSTEPS:-1000}" CPU_NSTEPS="${CPU_NSTEPS:-100}" \
            NSTEPS="${NSTEPS:-}" \
            bash "$SCRIPT_DIR/run_md.sh" "$tpr" "$mode"; then
        failures+=("$system/$base/$mode")
        echo "[run_all] FAILED: $system/$base/$mode" >&2
    fi
done

echo
echo "================================================================"
echo "[run_all] performance summary (ns/day from mdrun logs)"
echo "================================================================"
printf "%-28s %-10s %s\n" "run" "status" "ns/day"
for entry in "${runs[@]}"; do
    IFS='|' read -r system tpr mode <<< "$entry"
    base=$(basename "$tpr" .tpr)
    log="$RUN_DIR/${base}_${mode}.log"
    status=ok
    perf="-"
    if [ -f "$log" ]; then
        perf=$(awk '/^Performance:/ {print $2; exit}' "$log")
        [ -n "$perf" ] || { perf="-"; status=no-perf-line; }
    else
        status=missing-log
    fi
    for f in "${failures[@]:-}"; do
        [ "$f" = "$system/$base/$mode" ] && status=FAILED
    done
    printf "%-28s %-10s %s\n" "$system/${base}_${mode}" "$status" "$perf"
done

if [ "${#failures[@]}" -gt 0 ]; then
    echo
    echo "[run_all] ${#failures[@]} run(s) failed:" >&2
    printf '  %s\n' "${failures[@]}" >&2
    exit 1
fi
echo
echo "[run_all] all runs completed"
