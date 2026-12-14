# MACA-GROMACS-ESP Notice

This repository is a fork of [GROMACS](https://www.gromacs.org) with the
ESP (Ewald Summation with Prolates) long-range electrostatics method
implemented on CPU and GPU (CUDA and MetaX MACA backends).

## Upstream base

- Upstream project: GROMACS, the molecular simulation package
  (https://gitlab.com/gromacs/gromacs)
- Base version: **GROMACS 2026.4** (upstream release commit `6c69f720aa`,
  tag `v2026.4`)
- The complete upstream history is preserved under `gromacs/`; the ESP
  changes are the commits on top of `v2026.4`, visible with:
  `git log --oneline v2026.4..esp-stack`

## Modifications

The commits on top of v2026.4 (newest first) add:

- ESP CPU implementation with runtime `-esp cpu|off` option
- Unit tests for ESP electrostatics
- ESP CUDA implementation: GPU spread/gather/solve and grid calibration
- `gmx adjust-estat`: patch electrostatics settings in a tpr file
- ESP support for free-energy (FEP) calculations, including GPU-resident
  bonded FEP and stochastic dynamics integrator on GPU
- `gmx espify`: convert PME settings to equivalent-accuracy ESP settings
- MetaX MACA backend support (`-DGMX_GPU_MACA`) with 64-lane warp
  adaptations of the CUDA kernels

## Provenance: the ESP algorithm and reference implementation

ESP (Ewald Summation with Prolates) was introduced by Jiuyang Liang,
Libin Lu, Alex Barnett, Leslie Greengard and Shidong Jiang (Flatiron
Institute, Simons Foundation):

- Paper: "Accelerating molecular dynamics simulations using fast Ewald
  summation with prolates", *Nature Communications* 17, 6681 (2026),
  https://doi.org/10.1038/s41467-026-73232-8
- Reference CPU implementation (GROMACS fork):
  https://github.com/lu1and10/Ewald-Splitting-with-Prolates (esp_dev branch)

**The ESP CPU implementation in this repository is a port of the
Flatiron reference implementation** (the commits on top of v2026.4 state
this explicitly). This covers the ESP code paths in
`gromacs/src/gromacs/ewald/` (PSWF spread/gather/solve, spline-modulus
calculation, grid calibration), the real-space ESP correction kernels
(`gromacs/src/gromacs/nbnxm/simd_coulomb_functions.h`), the force-table
integration (`gromacs/src/gromacs/tables/`), the PSWF evaluation core
(`gromacs/src/gromacs/math/pswf.cpp` and `pswf.h`), and the
ESP parameter-selection helpers (`esp_parameters.h`). On top of the
port, this fork adds the runtime `-esp cpu|gpu|off` switch, the ESP
CUDA implementation with orders 6/8, FEP support, the MetaX MACA
backend, and the `gmx espify` / `gmx adjust-estat` tools.

The Flatiron reference implementation is licensed LGPL-2.1-or-later;
all derived code here remains under the same terms. Please cite the
paper and the reference implementation when using this software
(see `CITATION.cff`).

## Copyright and licensing

- GROMACS is copyright its authors, with the project initiated by
  Erik Lindahl, Berk Hess and David van der Spoel.
- This fork follows the upstream GROMACS licensing: the GROMACS library
  core is licensed under the **GNU Lesser General Public License v2.1 or
  later** (see `LICENSE`); individual files that carry a different header
  (e.g. GPL-2.0-or-later) keep their original license.
- The ESP modifications are copyright MetaX and licensed under the same
  terms as the files they modify.

## Trademarks

"GROMACS" is a trademark of the GROMACS development team. This fork is not
endorsed by or affiliated with the GROMACS project. "MetaX" and "MACA" are
trademarks of MetaX Integrated Circuits (Shanghai) Co., Ltd.; the MACA
backend in this repository requires the separately distributed MACA
software stack and does not bundle any part of it.
