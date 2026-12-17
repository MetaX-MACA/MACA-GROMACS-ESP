# Benchmarks

Input files, run scripts and reference results for ESP-on-GPU evaluations.
All performance comparisons are done **at matched accuracy** — every
configuration listed in `results/` passed a single-point force-error check
(see "Accuracy protocol" below) before its performance was recorded.

## Systems

| System  | Atoms | ESP input | PME input | Notes |
|---|---|---|---|---|
| water   | ~4M  | `systems/water/nvt-esp-9cut-p8-1e-5.tpr`  | `systems/water/nvt-pme-9cut-p4-1e-5.tpr` | 4M-water box, strict accuracy (needs ESP order 8); bonded must run on CPU (`-bonded cpu`) and a fixed `-nstlist` is not supported — both handled automatically |
| lyso    | ~1M  | `systems/lyso/esp-o6-128.tpr`             | `systems/lyso/pme-o4-r5-448.tpr`          | Lysozyme in water |
| litfsi  | ~1M  | `systems/litfsi/esp-o8-128.tpr`           | `systems/litfsi/pme-o4-r5.tpr`            | Concentrated electrolyte (dense charges) |
| rna     | ~1.2M| `systems/rna/rna_esp_o6.tpr`              | `systems/rna/rna_pme_o4.tpr`              | RNA in water |
| tyk2    | ~37k | `systems/tyk2/tyk2_esp_o4_r5.tpr` (lp)    | `systems/tyk2/tyk2_pme.tpr` (lp)          | FEP benchmark, two accuracy tiers; needs `-nbfe gpu` (added automatically) |
|         |      | `systems/tyk2/tyk2_esp_o6.tpr` (hp)       | `systems/tyk2/tyk2_pme_160.tpr` (hp)      | lp = 5e-4, hp = 1e-4 force-error target |

ESP runs use dramatically coarser FFT grids than PME (e.g. Lyso 128³ vs 448³)
at equal or better force accuracy — that is the main point of the algorithm.

**Why these systems?** Water, Lyso, LiTFSI and RNA are established
literature benchmark systems and support the GPU integration/update path
(`-update gpu`), so the timings reflect a GPU-resident pipeline without
intensive CPU-side computation diluting the comparison. TYK2 is a classic
protein-ligand FEP benchmark — a major application direction of GROMACS —
and exercises the GPU-resident FEP path together with ESP.

## Quick start

All runs execute inside `benchmarks/test/` (created automatically on
first use), so output files stay out of the repository tree; the input
path may be relative to wherever you invoke the script from.

```bash
# Performance run (ESP on GPU)
benchmarks/scripts/run_md.sh benchmarks/systems/lyso/esp-o6-128.tpr esp_gpu

# Performance run (PME on GPU, same system)
benchmarks/scripts/run_md.sh benchmarks/systems/lyso/pme-o4-r5-448.tpr pme_gpu

# Single-point force evaluation for accuracy checking (nsteps = 0)
benchmarks/scripts/run_md.sh benchmarks/systems/lyso/esp-o6-128.tpr force_check
```

The script appends the system-specific options automatically:
`-bonded cpu` for water, `-nbfe gpu` for tyk2 (GPU modes). Results
appear as `<input>_<mode>.*` in `benchmarks/test/`.

To run the whole suite in one go (every tpr in its GPU and CPU mode,
with a performance summary at the end):

```bash
benchmarks/scripts/run_all.sh                 # all modes (24 runs)
benchmarks/scripts/run_all.sh esp_gpu pme_gpu # GPU-only comparison (12 runs)
```

Environment knobs: `GMX` (path to `gmx`, default `gmx`),
`NTOMP_CPU` (OpenMP threads for CPU runs, default 64),
`NTOMP_GPU` (OpenMP threads for GPU runs, default 16),
`GPU_NSTEPS` (default 1000), `CPU_NSTEPS` (default 100),
`NSTEPS` (optional override for both).

Reference numbers are in `results/speedups.csv` (accuracy-matched
ESP-GPU/PME-GPU speedup ratios on NVIDIA A100 and MetaX C500) and
`results/accuracy.csv` (force errors); the corresponding figures
(`esp-perf-*.svg`) are rendered in the top-level README. Raw
trajectories are not shipped in this repository.

## Accuracy protocol

Accuracy is measured as the **relative RMS force error**
δF = sqrt( sum|F − F_ref|² / sum|F_ref|² ) against a high-order PME
reference evaluated on the same starting configuration
(`mdrun -nsteps 0`, forces written every step). Energy error is *not* a
substitute: it can hide 1–2 orders of magnitude of force error.

- water reference: PME o8 / 768³ / rtol 1e-7
- lyso, litfsi: PME o12 / 1152³ / rtol 1e-9
- tyk2: PME o8 / fs 0.05 / rtol 1e-9
- rna: PME o8 / 560³ / rtol 1e-6

The acceptance target is δF ≲ 1e-4 (TYK2 lp tier: 5e-4). ESP configuration
selection — interpolation order paired with `ewald_rtol` — is enforced at
runtime and by `gmx espify`; see the top-level README.

## Hardware used for the reference numbers

| Platform | GPU | CPU |
|---|---|---|
| NVIDIA A100 | A100-40G, CUDA (12.9) | AMD EPYC 7543 128-core |
| MetaX C500  | C500, MACA (3.10.2) | AMD EPYC 7543 128-core |
