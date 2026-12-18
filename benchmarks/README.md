# Benchmarks

Input files, run scripts and reference results for ESP-on-GPU evaluations.
Each ESP/PME performance pair uses the same nominal force-error target.
The [accuracy protocol](#accuracy-protocol) describes the single-point
measurements and the configurations that exceeded their targets.

## Systems

| System  | Atoms | ESP input | PME input | Notes |
|---|---|---|---|---|
| water   | ~4M  | `systems/water/esp-o8-192.tpr`          | `systems/water/pme-o4-768.tpr`          | 4M-water box, strict accuracy (needs ESP order 8); bonded must run on CPU (`-bonded cpu`) and a fixed `-nstlist` is not supported — both handled automatically |
| lyso    | ~1M  | `systems/lyso/esp-o6-128.tpr`           | `systems/lyso/pme-o4-448.tpr`           | Lysozyme in water |
| litfsi  | ~1M  | `systems/litfsi/esp-o8-128.tpr`         | `systems/litfsi/pme-o4-576.tpr`         | Concentrated electrolyte (dense charges) |
| rna     | ~1.2M| `systems/rna/esp-o6-144.tpr`            | `systems/rna/pme-o4-320.tpr`            | RNA in water |
| tyk2    | ~44k | `systems/tyk2/esp-o4-lp-48.tpr` (lp)    | `systems/tyk2/pme-o4-lp-96.tpr` (lp)    | FEP benchmark, two accuracy tiers; both GPU modes use `-nbfe gpu` |
|         |      | `systems/tyk2/esp-o6-hp-48.tpr` (hp)    | `systems/tyk2/pme-o4-hp-192.tpr` (hp)   | lp = 5e-4, hp = 1e-4 force-error target |

For Lyso, ESP uses a 128³ grid and PME uses a 448³ grid. Their respective
GPU force errors in [accuracy.csv](results/accuracy.csv) are 7.15e-5
and 7.03e-5. The difference in measured error varies across systems.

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
benchmarks/scripts/run_md.sh benchmarks/systems/lyso/pme-o4-448.tpr pme_gpu
```

The `esp_gpu` and `esp_cpu` modes pass `-esp gpu` and `-esp cpu` to
`mdrun`, respectively. The `pme_gpu` and `pme_cpu` modes leave ESP off.

For both TYK2 accuracy tiers, the script selects these FEP options
automatically. The throughput comparison includes the difference in
where the integration update runs.

| TYK2 mode | FEP and update options |
|---|---|
| `pme_gpu` (GROMACS v2026.4 baseline) | `-nbfe gpu -update cpu` |
| `esp_gpu` | `-nbfe gpu -update gpu` |

For the other systems, both GPU modes use `-update gpu`. Water also
uses `-bonded cpu`. Results appear as `<input>_<mode>.*` in `benchmarks/test/`.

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

Reference numbers are in `results/speedups.csv` (end-to-end ESP-GPU/PME-GPU
throughput ratios on NVIDIA A100 and MetaX C500) and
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

The nominal δF target is 1e-4 for all configurations except TYK2 lp
(5e-4). In [accuracy.csv](results/accuracy.csv), ESP exceeds the target
for water on GPU (1.12e-4) and RNA on CPU (1.06e-4) and GPU (1.07e-4).
Both TYK2 lp GPU configurations meet the target, with δF of 4.60e-4
for ESP and 2.03e-4 for PME. The CSV provides one GPU column per method.
The [accuracy figure](results/esp-perf-accuracy-A100-C500.svg) shows
the two GPU platforms separately.

The input parameter `ewald_rtol` controls the electrostatic splitting.
Its value alone does not predict the measured δF or set a lower bound
on it. See the [grid scan](../README.md#force-error-grid-scan) for the
observed minima at fixed `ewald_rtol`.

## Hardware used for the reference numbers

| Platform | GPU | CPU |
|---|---|---|
| NVIDIA A100 | A100-40G, CUDA (12.9) | AMD EPYC 7543 32-core |
| MetaX C500  | C500, MACA (3.10.2) | AMD EPYC 7543 32-core |
