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
| GPU interpolation | B-spline, **order locked to 4** | PSWF spread window, **orders 6 and 8 supported** |

Two practical consequences:

1. **Coarser FFT grids at equal accuracy.** The band-limited reciprocal
   kernel allows grid spacings 3–4× larger. Example: Lysozyme (1M atoms)
   runs at 128³ with ESP order 6 vs 448³ with PME order 4 — 91× fewer grid
   points — at the same force accuracy. 
2. **A higher accuracy ceiling on GPU.** PME-on-GPU stops at order 4 (higher orders are not implemented on GPUs), so
   improving accuracy means refining the grid — which hits the erfc
   real-space error floor regardless. ESP orders 6/8 reach ~10⁻⁵ relative
   RMS force error on grids 64× smaller (e.g. 144³ on LiTFSI).

All performance numbers below are **at matched accuracy**: every
configuration passed a single-point relative RMS force-error check
(δF ≲ 1e-4) against a high-order PME reference before being benchmarked.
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

ESP-GPU vs ESP-CPU speedups. The performance of ESP-CPU is measured at 64 CPU-cores, while the ESP-GPU is measured at Nvidia A100.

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
- **PME/ESP energy reproduction** (`MdrunMpi*RankPmeTests`): short mdrun
  runs reproduce reference energies with ESP enabled, in the same
  reproduction framework as the standard PME tests.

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
(log scale), for CPU runs and GPU runs on both platforms. Every
configuration used in the performance comparisons sits at or below its
target line (blue: 1e-4, red: 5e-4 for the TYK2 loose tier).*

**On GPU, ESP lifts the accuracy ceiling as well as lowering the cost.**
PME on GPU is capped at interpolation order 4, so tightening the error
means refining the grid — until it hits the real-space erfc-splitting
floor and further refinement buys nothing. ESP supports orders 6/8 on
GPU: on 4 of the 5 systems, ESP order 8 achieves a **1.5–1.6× lower
force-error floor than order-4 PME using 59×–512× fewer grid points**.
Water is the exception only because single-precision noise (~1e-4)
masks the difference between the two methods.

Accuracy ceiling per system (saturation scan at rtol 1e-5; PME at its
GPU-capped order 4, ESP at order 8; water measured on CPU due to
single-precision noise):

| System | PME best δF | PME grid | ESP best δF | ESP grid | accuracy ratio | ESP grid points |
|---|---|---|---|---|---|---|
| RNA    | 3.75e-5 | 560³  | **2.38e-5** | 144³ | 1.6× better | 1/59  |
| water  | 5.56e-5 | 768³  | 8.57e-5     | 192³ | tie (noise-limited) | 1/64  |
| Lyso   | 6.13e-5 | 672³  | **3.84e-5** | 128³ | 1.6× better | 1/145 |
| LiTFSI | 4.47e-5 | 1152³ | **2.73e-5** | 144³ | 1.6× better | 1/512 |
| TYK2   | 4.68e-5 | 288³  | **3.06e-5** | 48³  | 1.5× better | 1/216 |

![Accuracy ceiling per system](benchmarks/results/esp-perf-accuracy-ceiling-bars.svg)

*Best achievable force accuracy per system (saturation scan; grid size
that reaches it annotated on the bars). PME on GPU is capped at order 4
and saturates at the erfc-splitting floor; ESP order 8 reaches a lower
floor on grids that are orders of magnitude coarser (water is
single-precision-noise limited, the two methods tie within the noise
band).*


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
