# MACA-GROMACS-ESP

ESP (Ewald Summation with **Prolates**) long-range electrostatics for
GROMACS, on CPU and GPU — including a port of the GPU path to MetaX MACA
GPUs. This repository is a fork of GROMACS 2026.4; the ESP feature stack
is the set of commits on top of the upstream `v2026.4` tag.

The ESP method was introduced by Liang et al., *Accelerating molecular
dynamics simulations using fast Ewald summation with prolates*
(*Nature Communications* 17, 6681, [2026](https://doi.org/10.1038/s41467-026-73232-8)),
with a reference CPU implementation in
[GROMACS-ESP](https://github.com/lu1and10/Ewald-Splitting-with-Prolates).


## Why ESP?

ESP replaces the erfc/Gaussian splitting of PME with a splitting built from
**prolate spheroidal wave functions (PSWF)**:

| | PME | ESP |
|---|---|---|
| Real-space kernel | erfc(βr)/r | (1−S(r/rc))/r, S = PSWF splitting |
| Reciprocal kernel | Gaussian exp(−π²m²/β²) | band-limited Ŝ(m), exactly zero beyond the bandwidth |
| GPU interpolation | B-spline, **order locked to 4** | PSWF spread window, **orders 4, 6 and 8 supported** |

Two practical consequences:

1. **Coarser FFT grids at equal accuracy.** The band-limited reciprocal
   kernel allows grid spacings 2–4× larger. Example: Lysozyme (1M atoms)
   runs at 128³ with ESP order 6 vs 448³ with PME order 4 — 43× fewer grid
   points — at the same force accuracy. 
2. **A cheaper path to the accuracy floor on GPU.** At a fixed
   `ewald_rtol`, both PME and ESP bottom out at the real-space truncation
   error (~rtol) — neither goes below it without tightening rtol. What
   differs is the cost of getting there. PME-on-GPU stops at order 4
   (higher orders are not implemented on GPUs), so the only accuracy knob
   is grid refinement: slow (the order-4 error coefficient is small),
   2–4× more FFT points per extra digit, and saturating early in FP32
   round-off. ESP's GPU orders 6/8 cut the interpolation error *and*
   relax the grid-spacing requirement, so it reaches ~10⁻⁵ relative RMS
   force error (the rtol floor region) on grids 64× smaller
   (e.g. 144³ on LiTFSI) — and its much smaller grids accumulate
   proportionally less single-precision noise along the way.

All performance numbers below are **at matched accuracy**: every
configuration sits on or within ~10% of its single-point relative RMS
force-error target (δF ≈ 1e-4, TYK2 loose tier 5e-4; water/RNA ESP-GPU
read slightly high at 1.06–1.12e-4 — see
[`benchmarks/results/accuracy.csv`](benchmarks/results/accuracy.csv))
against a high-order PME reference before being benchmarked.
Details: [`benchmarks/README.md`](benchmarks/README.md). In this
accuracy-matched comparison, ESP-GPU is **1.22×–2.95×** faster than
PME-GPU on A100 and **1.23×–2.49×** faster on C500.

## Performance summary

ESP-GPU vs PME-GPU at matched accuracy (same accuracy tier, original PME
workflow). Full data in
[`benchmarks/results/`](benchmarks/results):

| System | Precision target | A100 | C500 |
|---|---|---|---|
| Lyso (1M)    | 1e-4 | **2.18×** | **1.51×** |
| LiTFSI (1M)  | 1e-4 | **2.48×** | **2.03×** |
| water (4M)   | 1e-4 | **1.52×** | **1.50×** |
| RNA (1.2M)   | 1e-4 | **1.22×** | **1.23×** |
| TYK2 lp(37k) | 5e-4 | **2.21×** | **2.11×** |
| TYK2 hp(37k) | 1e-4 | **2.95×** | **2.49×** |

![ESP-GPU vs PME-GPU speedups on A100 and C500](benchmarks/results/esp-perf-speedup-gpus.svg)

*Accuracy-matched ESP-GPU/PME-GPU speedup on NVIDIA A100 and MetaX C500
(grouped by GPU model; dashed line at 1×). TYK2 bars include the FEP
GPU-resident workflow contribution, since ESP GPU runs are GPU-resident
while the PME baseline is the original workflow.*

ESP-GPU vs ESP-CPU speedups. The performance of ESP-CPU is measured with
the run-script defaults (single MPI rank, 64 OpenMP threads on a 128-core
AMD EPYC 7543), while the ESP-GPU runs use 16 OpenMP threads (GPU-side
timing is insensitive to the host thread count) on Nvidia A100.

| System | ESP config | ESP-CPU → ESP-GPU (ns/day, A100) | speedup (A100) |
|---|---|---|---|
| Lyso (1M)    | o6, 128³ | 5.940 → 27.669  | **4.7×** |
| LiTFSI (1M)  | o8, 128³ | 7.190 → 24.422  | **3.4×** |
| water (4M)   | o8, 192³ | 1.369 → 4.432   | **3.2×** |
| RNA (1.2M)   | o6, 144³ | 4.540 → 23.092  | **5.1×** |
| TYK2 lp(37k) | o4, 48³  | 52.02 → 419.58  | **8.1×** |
| TYK2 hp(37k) | o6, 48³  | 48.754 → 345.60 | **7.1×** |

Because ESP's coarse grids make the reciprocal-space work light,
ESP-CPU is relatively fast — the GPU speedup of ESP (3.2×–8.1×) is much
smaller than PME's on the same systems, where the CPU baseline is held
back by fine grids.

![ESP speedups on A100](benchmarks/results/esp-perf-speedup-A100.svg)

*A100: orange bars — ESP-GPU vs ESP-CPU (GPU acceleration of the same
algorithm); blue bars — ESP-GPU vs PME-GPU (the algorithm advantage on
GPU). TYK2 PME baselines use the original workflow.*

## Repository layout

```
MACA-GROMACS-ESP/
├── gromacs/      GROMACS 2026.4 fork (full upstream history) + ESP stack.
│                 The ESP changes: git log --oneline v2026.4..esp-stack
├── benchmarks/   Benchmark inputs (tpr), run scripts, reference results
├── LICENSE       LGPL-2.1 (GROMACS library core license)
├── NOTICE.md     Upstream attribution, modification list, trademarks
└── CONTRIBUTING.md
```

## Building

Requirements and general build flow are the same as upstream GROMACS
(see `gromacs/INSTALL`). ESP adds no extra dependencies for the CUDA
build.

### NVIDIA GPU (CUDA)

```bash
cmake -S gromacs -B build -DGMX_GPU=CUDA -DCMAKE_BUILD_TYPE=Release \
      -DGMX_BUILD_UNITTESTS=ON
cmake --build build -j 8
```

### MetaX GPU (MACA)

The MACA backend builds on the CUDA code path through the MACA toolchain.
It requires a separately installed
[MACA SDK](https://developer.metax-tech.com/softnova) (headers and the
`cucc` device compiler, available from the
[MetaX software portal](https://developer.metax-tech.com/softnova));
nothing from the SDK is bundled here.

```bash
cmake_maca -S gromacs -B build -DGMX_GPU=CUDA -DCMAKE_BUILD_TYPE=Release \
      -DGMX_BUILD_UNITTESTS=ON -DGMX_GPU_MACA=ON
cmake_maca --build build -j 8
```

## Testing

The ESP implementation is covered by dedicated accuracy tests in the
unit-test suite, alongside the standard GROMACS test battery:

- **ESP moduli accuracy** (`pmebsplinetest`): the ESP spline-modulus
  calculation is checked against precomputed reference values for
  multiple interpolation orders and grid sizes.
- **PME/ESP energy reproduction** (`mdrun-test`, suite
  `ReproducesEnergies/PmeTest`): short mdrun runs reproduce reference
  energies with ESP enabled (`-esp cpu`/`-esp gpu`), in the same
  reproduction framework as the standard PME tests.
- **ESP-vs-PME accuracy** (`PmeEspAccuracyTest.EspMatchesPmeWithinTolerances`):
  ESP forces match PME forces within tight tolerances, with looser
  GPU tolerances for the `-esp gpu` cases.

To build and run the tests:

```bash
cd build
make tests -j 8 && make test
```

(Configure the build with `-DGMX_BUILD_UNITTESTS=ON` — see
[Building](#building). For a MACA build, use `make_maca`.)

## Usage

ESP is off by default; PME behavior is unchanged. It is enabled with the
`-esp` mdrun option:

```bash
# ESP electrostatics on GPU (spread/gather/solve on device; FFT on GPU or CPU)
gmx mdrun -s topol.tpr -nb gpu -esp gpu -bonded gpu -update gpu

# ESP electrostatics on CPU (PME must also be on CPU in this mode)
gmx mdrun -s topol.tpr -esp cpu

# Off (default): standard PME
gmx mdrun -s topol.tpr
```

Free-energy (FEP) calculations are supported, including the GPU-resident
FEP path (see commit "FEP GPU resident"; the FEP GPU kernels build on
the GPU-accelerated FEP implementation of Chen & Yang, *ACS Omega*
10(22), 22858–22873, [2025](https://doi.org/10.1021/acsomega.5c00151)).
For FEP systems (e.g. TYK2), pass `-nbfe gpu` so the FEP nonbonded
kernels run on the GPU:

```bash
gmx mdrun -s fep.tpr -nb gpu -nbfe gpu -esp gpu -bonded gpu -update gpu
```

Interpolation order and `ewald_rtol` must be paired — the pair determines
the accuracy tier, and mismatched combinations are rejected at runtime.
Rules of thumb (enforced in `esp_parameters.h`):

| target force accuracy | ESP order | ewald_rtol |
|---|---|---|
| ~5e-4 (loose)  | 4 | ≥ 5e-4 |
| ~1e-4 (typical) | 6 | 1e-5…2e-4 |
| ~1e-5 (strict, large systems) | 8 | ≤ 1e-5 |

### Helper tools

#### `gmx espify` — convert a PME tpr to an equivalent-accuracy ESP setup

If you have an existing tpr file based on the original PME method, you can
convert it to an equivalent-accuracy ESP setup using the espify tool. By
default it keeps `ewald_rtol` and `rcoulomb` from the input tpr, selects
the lowest validated ESP interpolation order for that accuracy target, and
recomputes the Fourier spacing and FFT grid dimensions. No re-running
`grompp` is needed.

```bash
gmx espify -s pme.tpr -o esp.tpr

# Run the converted tpr (ESP on GPU)
gmx mdrun -s esp.tpr -nb gpu -esp gpu -bonded gpu -update gpu
```

- `-order <int>`: override the automatically selected ESP interpolation
  order.
- `-rtol <real>`: override the accuracy target `ewald_rtol` from the input
  file.
- `-dense`: optimize for dense, strongly-charged systems (e.g. pure water,
  ionic liquids), where high-frequency force content is significant; uses
  order 8 and a band-edge-hugging grid spacing.

Run `gmx espify -h` for the full list of input/output options.

#### `gmx adjust-estat` — patch electrostatics settings in an existing tpr

Use `gmx adjust-estat` to change one or more electrostatics parameters of
an existing tpr directly — for example when sweeping `ewald_rtol` or the
grid spacing during accuracy calibration — without converting the method
or re-running `grompp`. Passing `-fs` recomputes the FFT grid dimensions.
At least one of the four options below must be specified.

```bash
gmx adjust-estat -s topol.tpr -o patched.tpr -rtol 1e-5
```

- `-order <int>`: new value for `pme-order`.
- `-rtol <real>`: new value for `ewald_rtol`.
- `-fs <real>`: new value for `fourierspacing` (nm); recomputes the FFT
  grid.
- `-rcoul <real>`: new value for `rcoulomb` (nm).

Run `gmx adjust-estat -h` for the full list of input/output options.


## Benchmarks

[`benchmarks/`](benchmarks) contains paired ESP/PME inputs for five
systems (water 4M, lysozyme 1M, LiTFSI 1M, RNA 1.2M, TYK2 37k), a
parameterized run script, and reference accuracy results plus
accuracy-matched ESP-GPU/PME-GPU speedup ratios for NVIDIA A100 and
MetaX C500.

System selection: **water**, **Lyso**, **LiTFSI** and **RNA** are established literature
benchmark systems that also support the GPU integration/update path
(`-update gpu`), so the timings reflect the full GPU-resident pipeline
rather than being diluted by intensive CPU-side computation. **TYK2** is
included as a classic protein-ligand FEP benchmark — a key application
direction of GROMACS — and exercises the GPU-resident FEP path together
with ESP.

```bash
benchmarks/scripts/run_md.sh benchmarks/systems/lyso/esp-o6-128.tpr esp_gpu
```

## Accuracy methodology

ESP's selling point is accuracy-per-grid-point, so all comparisons use
the **relative RMS force error** δF = √(Σ|F−F_ref|²/Σ|F_ref|²) from a
single-point evaluation (`nsteps 0`) against a high-order PME reference —
never energy error alone, which can hide 1–2 orders of magnitude of force
error. The protocol and reference baselines are documented in
[`benchmarks/README.md`](benchmarks/README.md).

![Relative RMS force error per system (A100 and C500)](benchmarks/results/esp-perf-accuracy-A100-C500.svg)

*Per-system relative RMS force error against high-order PME references
(log scale), for CPU runs and GPU runs on both platforms. The horizontal
lines are the acceptance thresholds on the measured δF (blue: 1e-4, red:
5e-4 for the TYK2 loose tier) — not the `ewald_rtol` set in the input
files, which is tighter for PME (1e-5; 1e-6 on TYK2) and equal to or
looser for ESP (1e-4–5e-4), reflecting that rtol bounds the splitting
tail rather than the realized force error. All configurations sit on or
within ~10% above their target line (water/RNA ESP-GPU slightly exceed
1e-4, see `benchmarks/results/accuracy.csv`).*

**On GPU, ESP saturates at a lower force error — on vastly smaller
grids.** PME on GPU is capped at interpolation order 4, so tightening the
error means refining the grid — which saturates early in FP32 noise,
well above the real-space floor set by `ewald_rtol` (the scan below
never reaches the ~1e-5 floor at rtol 1e-5). ESP supports orders 6/8 on
GPU: on 4 of the 5 systems, ESP order 8 achieves a **1.5–1.6× lower
force-error saturation than order-4 PME using 59×–512× fewer grid
points**. Two effects compound: the order-8 spread window pushes the
interpolation error lower, and the much smaller grids accumulate less
single-precision round-off in the grid solve. Water is the exception
only because single-precision noise (~1e-4) masks the difference
between the two methods.

Practical accuracy saturation per system (saturation scan at rtol 1e-5;
PME at its GPU-capped order 4, ESP at order 8; water measured on CPU due
to single-precision noise):

| System | PME best δF | PME grid | ESP best δF | ESP grid | accuracy ratio | ESP grid points |
|---|---|---|---|---|---|---|
| RNA    | 3.75e-5 | 560³  | **2.38e-5** | 144³ | 1.6× better | 1/59  |
| water  | 5.56e-5 | 768³  | 8.57e-5     | 192³ | tie (noise-limited) | 1/64  |
| Lyso   | 6.13e-5 | 672³  | **3.84e-5** | 128³ | 1.6× better | 1/145 |
| LiTFSI | 4.47e-5 | 1152³ | **2.73e-5** | 144³ | 1.6× better | 1/512 |
| TYK2   | 4.68e-5 | 288³  | **3.06e-5** | 48³  | 1.5× better | 1/216 |

![Accuracy saturation per system](benchmarks/results/esp-perf-accuracy-saturation-bars.svg)

*Best achievable force accuracy per system in FP32 (saturation scan;
grid size that reaches it annotated on the bars). PME on GPU is capped
at order 4 and saturates at a level set by order-4 interpolation and
FP32 round-off on huge grids — still above the ~rtol real-space floor.
ESP order 8 saturates lower (higher-order window plus less round-off
accumulated on small grids) at orders-of-magnitude coarser resolution
(water is single-precision-noise limited, the two methods tie within
the noise band).*


## License and attribution

This is a fork of [GROMACS](https://www.gromacs.org) (base: v2026.4).
Licensing follows upstream: LGPL-2.1-or-later for the library core (see
[`LICENSE`](LICENSE)); per-file headers prevail where they differ. See
[`NOTICE.md`](NOTICE.md) for the modification list and trademark notices.

## Citation

If you use this code, please cite all of the following (see
[`CITATION.cff`](CITATION.cff) for machine-readable metadata):

1. **The ESP algorithm**: J. Liang, L. Lu, A. Barnett, L. Greengard,
   S. Jiang, *Accelerating molecular dynamics simulations using fast
   Ewald summation with prolates*, *Nature Communications* 17, 6681
   (2026). [doi:10.1038/s41467-026-73232-8](https://doi.org/10.1038/s41467-026-73232-8)
2. **The reference ESP implementation**:
   [GROMACS-ESP](https://github.com/lu1and10/Ewald-Splitting-with-Prolates)
   (Flatiron Institute) — the ESP CPU implementation in this repository
   is ported from it (see the Provenance section in `NOTICE.md`).
3. **GROMACS** — the upstream package this is a fork of
   (see `gromacs/CITATION.cff` and
   [gromacs.org/articles.html](https://www.gromacs.org/articles.html)).
4. **The FEP GPU implementation**: Y. Chen and J. Yang, *Acceleration of
   the GROMACS Free-Energy Perturbation Calculations on GPUs*, *ACS
   Omega* 10(22), 22858–22873 (2025).
   [doi:10.1021/acsomega.5c00151](https://doi.org/10.1021/acsomega.5c00151)
5. **This repository** — for the ESP GPU/MACA implementation and benchmarks
   (fill in the DOI in `CITATION.cff` once assigned).
