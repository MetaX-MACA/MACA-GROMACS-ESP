# MACA-GROMACS-ESP Notice

This repository is a fork of [GROMACS](https://www.gromacs.org) with the ESP (Ewald Summation with Prolates) long-range electrostatics method implemented on CPU and GPU (CUDA and MetaX MACA backends).

This repository is NOT an official GROMACS release. It is independently maintained and modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. ("MetaX").

## Upstream base

- Upstream project: GROMACS, the molecular simulation package
  (https://gitlab.com/gromacs/gromacs)
- Base version: **GROMACS 2026.4** (upstream release commit `6c69f720aa`, tag `v2026.4`)
- The complete upstream history is preserved under `gromacs/`; the ESP
  changes are the commits on top of `v2026.4`, visible with:
  `git log --oneline v2026.4..esp-stack`

## Modifications

The commits on top of v2026.4 add:

- ESP CPU implementation with runtime `-esp cpu|off` option
- Unit tests for ESP electrostatics
- ESP CUDA implementation: GPU spread/gather/solve and grid calibration
- `gmx adjust-estat`: patch electrostatics settings in a tpr file
- ESP support for free-energy (FEP) calculations, including GPU-resident
  bonded FEP
- GPU-resident stochastic dynamics (SD) integrator updates and
  constraints, adapted from the upstream GROMACS `gpu-update-sd`
  branch (see below)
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
- Reference CPU implementation (GROMACS fork, `esp_dev` branch):
  https://github.com/lu1and10/Ewald-Splitting-with-Prolates

**The ESP CPU implementation in this repository is a port of the
this reference implementation**. This covers the ESP code paths in
`gromacs/src/gromacs/ewald/` (PSWF spread/gather/solve, spline-modulus
calculation, grid calibration), the real-space ESP correction kernels
(`gromacs/src/gromacs/nbnxm/simd_coulomb_functions.h`), the force-table
integration (`gromacs/src/gromacs/tables/`), the PSWF evaluation core
(`gromacs/src/gromacs/math/pswf.cpp` and `pswf.h`), and the
ESP parameter-selection helpers (`esp_parameters.h`). On top of the
port, this fork adds the runtime `-esp cpu|gpu|off` switch, the ESP
CUDA implementation with orders 6/8, FEP support, the MetaX MACA
backend, and the `gmx espify` / `gmx adjust-estat` tools.

The reference implementation is licensed LGPL-2.1-or-later; all code derived from it remains under the same terms. Please cite the paper and the reference implementation when using this software
(see `CITATION.cff`).

## Provenance: GPU stochastic dynamics (SD) support

The GPU implementation of the stochastic dynamics (SD) integrator update
and constraint paths is adapted from the unmerged upstream GROMACS branch
`gpu-update-sd`:

- Branch: https://gitlab.com/gromacs/gromacs/-/tree/gpu-update-sd
- Relevant commits: `420d633` ("Enable SD integrator updates and
  constraints on GPU", Magnus Lundborg, 2021), `f5be6d7` ("Started
  working on SYCL implementation", 2022), and `5cf02ea` ("Do not allow
  updates on other than CUDA GPUs for now.", 2022)
- Authors: Magnus Lundborg and the GROMACS Authors (see
  `gromacs/AUTHORS`)

That branch code is licensed LGPL-2.1-or-later, consistent with the rest
of this repository. Files ported from the branch retain their GROMACS
copyright notices, and MetaX adaptations are marked with modification
notices in the file headers. This covers the GPU random and distribution
headers (`gromacs/src/gromacs/random/threefry_cuda.h`,
`gromacs/src/gromacs/random/tabulatednormaldistribution_cuda.h`), the
Langevin/SD GPU integrator (`gromacs/src/gromacs/mdlib/langevin_gpu.h`,
`langevin_gpu_internal.cu`), and the corresponding changes to the GPU
update/constraint and task-assignment code.

## Copyright and licensing

- GROMACS is copyright its authors, with the project initiated by
  Erik Lindahl, Berk Hess and David van der Spoel.
- This fork follows the upstream GROMACS licensing: the GROMACS library
  core is licensed under the **GNU Lesser General Public License v2.1 or
  later** (see `gromacs/COPYING`). Files and components distributed 
  under other licenses, as indicated in their file headers or accompanying
  license files, remain subject to their respective terms.
- Copyright in pre-existing code remains with its respective holders. 
  MetaX claims copyright only in its own original contributions to this fork.
- MetaX licenses its modifications to existing files under the same 
  terms as the files they modify. Unless otherwise indicated, MetaX 
  licenses its original code in new files under `LGPL-2.1-or-later`.

## Trademarks

All trademarks mentioned in this repository belong to their respective owners. "GROMACS" is used solely to identify the upstream project; this fork is not endorsed by or affiliated with the GROMACS project.

## MACA software stack

The MACA backend in this repository relies on the separately distributed MACA software stack, which is not bundled with this repository. The MACA software stack is governed by its own applicable license terms. No license to the MACA software stack is granted under this Notice.
