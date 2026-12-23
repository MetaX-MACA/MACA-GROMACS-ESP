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
| Reciprocal-space screening factor (nonzero modes) | Gaussian exp(−π²m²/β²) | PSWF-based factor, set to zero outside the selected band in this implementation |
| GPU interpolation | B-spline, **order locked to 4** | PSWF spread window, **orders 4, 6 and 8 supported** |

Here, S is the normalized integral of the splitting PSWF, and m is the
magnitude of the spatial frequency in cycles per unit length. The
[ESP paper](https://doi.org/10.1038/s41467-026-73232-8) describes the
frequency band in terms of a tolerance ε. The solver explicitly sets
the screening factor to zero when 2πm r_c / c > 1, where r_c is the
real-space cutoff and c is the PSWF bandwidth parameter.

ESP can use **coarser FFT grids at comparable force error**. For example,
on Lyso, order-6 ESP uses 128³ grid points and order-4 PME uses 448³.
That gives PME about 43 times as many points. The reported GPU relative
RMS force errors are 7.15e-5 for ESP and 7.03e-5 for PME.

The GPU implementation also supports higher interpolation orders for ESP.
In a separate [grid scan](#force-error-grid-scan), order-8 ESP achieved
lower minimum force errors than order-4 PME on four of the five GPU
benchmarks. Water was the exception.

## Performance summary

Each ESP/PME pair shares a **nominal force-error target**. Measured
errors vary. In [accuracy.csv](benchmarks/results/accuracy.csv), ESP-GPU
exceeds the target by 12% for water and 7% for RNA. For TYK2 lp, both
methods meet the 5e-4 target, with GPU errors of 4.60e-4 for ESP and
2.03e-4 for PME.

Across the listed configurations, ESP-GPU throughput was **1.22–2.95×**
that of the original PME-GPU workflow on A100 and **1.23–2.49×** on C500.
See the [benchmark protocol](benchmarks/README.md) and
[reference results](benchmarks/results).

| System | Nominal δF target | A100 | C500 |
|---|---|---|---|
| Lyso (1M)    | 1e-4 | **2.18×** | **1.51×** |
| LiTFSI (1M)  | 1e-4 | **2.48×** | **2.03×** |
| water (4M)   | 1e-4 | **1.52×** | **1.50×** |
| RNA (1.2M)   | 1e-4 | **1.22×** | **1.23×** |
| TYK2 lp(44k) | 5e-4 | **2.21×** | **2.11×** |
| TYK2 hp(44k) | 1e-4 | **2.95×** | **2.49×** |

![ESP-GPU vs PME-GPU speedups on A100 and C500](benchmarks/results/esp-perf-speedup-gpus.svg)

*End-to-end ESP-GPU/PME-GPU throughput ratios on NVIDIA A100 and MetaX C500
(grouped by GPU model, dashed line at 1×). Both TYK2 workflows use
`-nbfe gpu`. The GROMACS v2026.4 PME baseline uses `-update cpu`, while
ESP uses `-update gpu`. The TYK2 ratios include this difference in
update placement.*

ESP-GPU vs ESP-CPU speedups. The performance of ESP-CPU is measured with
the run-script defaults (one MPI rank and 64 OpenMP threads on a host
with 32 physical cores per AMD EPYC 7543 processor), while the ESP-GPU
runs use 16 OpenMP threads (GPU-side timing is insensitive to the host thread count) on Nvidia A100.

| System | ESP config | ESP-CPU → ESP-GPU (ns/day, A100) | speedup (A100) |
|---|---|---|---|
| Lyso (1M)    | o6, 128³ | 5.940 → 27.669  | **4.7×** |
| LiTFSI (1M)  | o8, 128³ | 7.190 → 24.422  | **3.4×** |
| water (4M)   | o8, 192³ | 1.369 → 4.432   | **3.2×** |
| RNA (1.2M)   | o6, 144³ | 4.540 → 23.092  | **5.1×** |
| TYK2 lp(44k) | o4, 48³  | 52.02 → 419.58  | **8.1×** |
| TYK2 hp(44k) | o6, 48³  | 48.754 → 345.60 | **7.1×** |

Because ESP's coarse grids make the reciprocal-space work light,
ESP-CPU is relatively fast — the GPU speedup of ESP (3.2×–8.1×) is much
smaller than PME's on the same systems, where the CPU baseline is held
back by fine grids.

![ESP speedups on A100](benchmarks/results/esp-perf-speedup-A100.svg)

*A100 throughput ratios. Orange compares ESP-GPU with ESP-CPU. Blue
compares ESP-GPU with PME-GPU using the original PME workflow, including
the workflow differences described above for TYK2.*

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
  reproduction framework as the standard PME tests. The `-esp gpu` cases
  use a looser energy tolerance.
- **ESP-vs-PME accuracy** (`PmeEspAccuracyTest.EspMatchesPmeWithinTolerances`):
  this CPU-only test compares energies and forces for two trajectory
  frames. The tolerances depend on the build precision.

To build and run the tests:

```bash
cd build
make tests -j 8 && make test
```

(Configure the build with `-DGMX_BUILD_UNITTESTS=ON` — see
[Building](#building). For a MACA build, use `make_maca`.)

## Usage

> [!IMPORTANT]
> **ESP is disabled by default (`-esp off`).** To enable it, pass
> **`-esp cpu`** or **`-esp gpu`** to `gmx mdrun` on every ESP run.
> This applies even to a TPR generated by `gmx espify` or named `esp-*.tpr`.
> If you omit `-esp`, `mdrun` uses standard PME for these inputs.

```bash
# ESP electrostatics on GPU (spread/gather/solve on device; FFT on GPU or CPU)
gmx mdrun -s topol.tpr -nb gpu -esp gpu -bonded gpu -update gpu

# ESP electrostatics on CPU (PME must also be on CPU in this mode)
gmx mdrun -s topol.tpr -esp cpu

# Off (default): standard PME
gmx mdrun -s topol.tpr
```

> [!NOTE]
> On MetaX GPUs, enabling the analytical Ewald nonbonded kernel
> (`GMX_GPU_NB_ANA_EWALD`) gives higher performance, while on NVIDIA A100
> the tabulated Ewald kernel (`GMX_GPU_NB_TAB_EWALD` (default)) is more efficient;
> this difference comes from the hardware.

Free-energy (FEP) calculations are supported, including the GPU-resident
FEP path (see commit "FEP GPU resident"; the FEP GPU kernels build on
the GPU-accelerated FEP implementation of Chen & Yang, *ACS Omega*
10(22), 22858–22873, [2025](https://doi.org/10.1021/acsomega.5c00151)).
For FEP systems (e.g. TYK2), pass `-nbfe gpu` so the FEP nonbonded
kernels run on the GPU:

```bash
gmx mdrun -s fep.tpr -nb gpu -nbfe gpu -esp gpu -bonded gpu -update gpu
```

Use the following order and `ewald_rtol` combinations as starting points.
The runtime rejects some combinations and warns about others. Verify the
force error for your system and grid against a converged reference.

| target force accuracy | ESP order | ewald_rtol |
|---|---|---|
| ~5e-4 (loose)  | 4 | ≥ 5e-4 |
| ~1e-4 (typical) | 6 | 1e-5…2e-4 |
| ~1e-5 (strict, large systems) | 8 | ≤ 1e-5 |

### Helper tools

#### `gmx espify` — select ESP settings for an existing PME tpr

By default, `gmx espify` keeps `ewald_rtol` and `rcoulomb` from the input
tpr, selects an ESP interpolation order using calibrated rules, and
recomputes the Fourier spacing and FFT grid dimensions. Preserving the
splitting tolerance does not guarantee the same RMS force error. No
re-running `grompp` is needed.

```bash
gmx espify -s pme.tpr -o esp.tpr

# Run the converted tpr (ESP on GPU)
gmx mdrun -s esp.tpr -nb gpu -esp gpu -bonded gpu -update gpu
```

- `-order <int>`: override the automatically selected ESP interpolation
  order.
- `-rtol <real>`: override the splitting tolerance `ewald_rtol` from the input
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
systems (water 4M, lysozyme 1M, LiTFSI 1M, RNA 1.2M, TYK2 44k), a
parameterized run script, and reference accuracy results plus
ESP-GPU/PME-GPU throughput ratios for configurations with the same
nominal force-error target on NVIDIA A100 and MetaX C500.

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

*Single-point relative RMS force errors against high-order PME references
on a logarithmic scale. The blue line marks the nominal target of 1e-4.
The red line marks the 5e-4 target for TYK2 lp. The GPU columns in
[accuracy.csv](benchmarks/results/accuracy.csv) give one value per method
and system, while the figure shows A100 and C500 separately.*

For PME, `ewald_rtol` sets the relative strength of the direct-space
Coulomb potential at the cutoff through erfc(β r_c) ≈ `ewald_rtol`
([GROMACS documentation](https://manual.gromacs.org/documentation/current/user-guide/mdp-options.html#mdp-ewald-rtol)).
ESP uses this tolerance to select the PSWF splitting parameter. Neither
definition sets a lower bound on the measured relative RMS force error.
The result also depends on the configuration, cutoff, grid, interpolation
order and numerical precision.

### Force-error grid scan

A separate GPU scan compared order-4 PME with order-8 ESP on all five
systems at a fixed `ewald_rtol` of 1e-5. The table gives the lowest observed δF for each method and the grid at which it was observed. These grids can differ from those used for the performance measurements.

For RNA, Lyso, LiTFSI and TYK2, the lowest observed ESP errors were
**35–39% lower** than the corresponding PME errors. The PME grids
contained about **59–512 times** as many points. **Water was the
exception:** ESP reached 8.57e-5 on a 192³ grid, **54.1% higher** than
the PME minimum of 5.56e-5 on a 768³ grid.

| System | Device | PME min δF | PME grid | ESP min δF | ESP grid | ESP δF vs PME | Grid points (PME/ESP) |
|---|---|---:|---:|---:|---:|---:|---:|
| RNA    | GPU | 3.75e-5 | 560³  | 2.38e-5 | 144³ | −36.5% | 59×  |
| Lyso   | GPU | 6.13e-5 | 672³  | 3.84e-5 | 128³ | −37.4% | 145× |
| LiTFSI | GPU | 4.47e-5 | 1152³ | 2.73e-5 | 144³ | −38.9% | 512× |
| TYK2   | GPU | 4.68e-5 | 288³  | 3.06e-5 | 48³  | −34.6% | 216× |
| Water  | GPU | 5.56e-5 | 768³  | 8.57e-5 | 192³ | +54.1% | 64×  |

![Lowest observed relative RMS force errors in the GPU grid scan](benchmarks/results/esp-perf-accuracy-saturation-bars.svg)

*Each bar shows the lowest observed error and its grid dimensions for
one GPU system and method.*

**Why might water behave differently?** One possible contributor is
round-off during GPU charge spreading. Both methods use single-precision
[`atomicAdd`](gromacs/src/gromacs/ewald/pme_spread.cu#L160) to accumulate
charge contributions at each grid point. The order of concurrent additions
can vary, and floating-point sums depend on that order.

Liquid water has a high number density of sites carrying partial charges.
With the coarser ESP grid and wider order-8 window, more contributions
overlap at each grid point on average. Cancellation between positive and
negative contributions may make the resulting grid charges more sensitive
to rounding. The scan alone cannot establish how much this affects δF.
A controlled comparison using a fixed summation order or higher-precision
accumulation would help test this hypothesis.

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
5. **[MACA-GROMACS-ESP](https://github.com/MetaX-MACA/MACA-GROMACS-ESP)** —
   for the ESP GPU/MACA implementation and benchmarks.
