#!/bin/bash
# Run a benchmark from the MACA-GROMACS-ESP benchmarks tree.
#
# Usage:
#   run_md.sh <input.tpr> <mode>
#
# All runs execute inside benchmarks/test/ (created automatically), so
# output files never land in the repository root. The input path may be
# relative to the caller's working directory.
#
# Modes:
#   esp_gpu      ESP electrostatics on GPU (CUDA or MACA build), all eligible
#                tasks on GPU (-nb gpu -esp gpu -bonded gpu -update gpu)
#   esp_cpu      ESP electrostatics on CPU, PME must stay on CPU (GROMACS
#                requires PME-side CPU when -esp cpu); NB may be on GPU:
#                -nb gpu -esp cpu
#   pme_gpu      Reference PME on GPU: -nb gpu -pme gpu -bonded gpu -update gpu
#   pme_cpu      Reference PME fully on CPU
#   force_check  Single-point force evaluation (nsteps 0), for the accuracy
#                protocol in benchmarks/README.md
#
# System-specific options are added automatically (see benchmarks/README.md):
#   water  -bonded cpu   (bonded interactions can only run on CPU for this system;
#                        a fixed -nstlist is not supported and is dropped)
#   tyk2   -nbfe gpu     (FEP nonbonded kernels on GPU; GPU modes only)
#
# Environment:
#   GMX        gmx executable to use                   (default: gmx)
#   NTOMP_CPU  OpenMP threads for CPU runs             (default: 64)
#   NTOMP_GPU  OpenMP threads for GPU runs             (default: 16)
#   GPU_NSTEPS MD steps for GPU perf runs              (default: 1000)
#   CPU_NSTEPS MD steps for CPU perf runs              (default: 100)
#   NSTEPS     override step count for all modes       (optional)
set -euo pipefail

TPR=${1:?usage: run_md.sh <input.tpr> <mode: esp_gpu|esp_cpu|pme_gpu|pme_cpu|force_check>}
MODE=${2:?mode required}
GMX=${GMX:-gmx}
NTOMP_CPU=${NTOMP_CPU:-64}
NTOMP_GPU=${NTOMP_GPU:-16}
GPU_NSTEPS=${GPU_NSTEPS:-1000}
CPU_NSTEPS=${CPU_NSTEPS:-100}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RUN_DIR="$SCRIPT_DIR/../test"
mkdir -p "$RUN_DIR"

# Resolve the input before switching into the run directory.
TPR=$(realpath -s "$TPR")
BASE=$(basename "$TPR" .tpr)
SYSTEM=$(basename "$(dirname "$TPR")")

case "$MODE" in
    esp_gpu)
        args=(-nb gpu -esp gpu -bonded gpu -update gpu -nsteps "${NSTEPS:-$GPU_NSTEPS}" -nstlist 100)
        ntomp=$NTOMP_GPU
        ;;
    esp_cpu)
        args=(-nb cpu -esp cpu -nsteps "${NSTEPS:-$CPU_NSTEPS}" -nstlist 100)
        ntomp=$NTOMP_CPU
        ;;
    pme_gpu)
        args=(-nb gpu -pme gpu -bonded gpu -update gpu -nsteps "${NSTEPS:-$GPU_NSTEPS}" -nstlist 100)
        ntomp=$NTOMP_GPU
        ;;
    pme_cpu)
        args=(-nb cpu -pme cpu -nsteps "${NSTEPS:-$CPU_NSTEPS}")
        ntomp=$NTOMP_CPU
        ;;
    force_check)
        # nstfout writes forces; keep the trajectory for analysis.
        # Single-point evaluation runs on the CPU side either way.
        args=(-nsteps 0 -nstfout 1)
        ntomp=$NTOMP_CPU
        ;;
    *)
        echo "unknown mode: $MODE" >&2; exit 2
        ;;
esac

common=(-ntmpi 1 -ntomp "$ntomp" -notunepme -noconfout -dlb yes -pin on -v)
if [ "$MODE" = force_check ]; then
    common=(-ntmpi 1 -ntomp "$ntomp" -notunepme)
fi

case "$SYSTEM" in
    water)
        # Bonded interactions can only run on CPU for this system: override
        # the -bonded gpu of the GPU modes, and add the flag to modes that
        # would otherwise leave bonded on the (default) NB device.
        for i in "${!args[@]}"; do
            if [ "${args[$i]}" = "-bonded" ] && [ "${args[$((i + 1))]}" = "gpu" ]; then
                args[$((i + 1))]=cpu
            fi
        done
        if [[ "${args[*]}" != *"-bonded"* ]]; then
            args+=(-bonded cpu)
        fi
        # A fixed -nstlist is not supported for this system; let mdrun tune it.
        filtered=()
        skip_next=0
        for a in "${args[@]}"; do
            if [ "$skip_next" -eq 1 ]; then skip_next=0; continue; fi
            if [ "$a" = "-nstlist" ]; then skip_next=1; continue; fi
            filtered+=("$a")
        done
        args=("${filtered[@]}")
        ;;
    tyk2)
        case "$MODE" in
            esp_gpu|pme_gpu|force_check) args+=(-nbfe gpu) ;;
        esac
        ;;
esac

cd "$RUN_DIR"
echo "[run] ($SYSTEM/$MODE) $GMX --nobackup mdrun -s $TPR -deffnm ${BASE}_${MODE} ${args[*]} ${common[*]}"
exec "$GMX" --nobackup mdrun -s "$TPR" -deffnm "${BASE}_${MODE}" \
    "${args[@]}" "${common[@]}"
