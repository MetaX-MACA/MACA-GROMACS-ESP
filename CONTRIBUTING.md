# Contributing

Contributions are welcome. A few notes specific to this repository:

## Scope

- `gromacs/` is a fork of upstream GROMACS (base: v2026.4) plus the ESP
  feature stack. Changes that are not ESP-related should ideally go
  upstream to [GROMACS](https://gitlab.com/gromacs/gromacs) first and be
  backported here, to keep the fork diff reviewable:
  `git log --oneline v2026.4..HEAD -- gromacs/`
- `benchmarks/` holds inputs, scripts and reference results. New reference
  numbers must follow the accuracy protocol in `benchmarks/README.md`
  (single-point relative RMS force error against a high-order PME
  reference at matched accuracy).

## Ground rules

- Keep GROMACS coding conventions and the existing file header style; new
  files should carry a header consistent with the surrounding GROMACS code.
- The repository follows the upstream GROMACS licensing (LGPL-2.1-or-later
  for the library core, per-file headers otherwise — see `NOTICE.md`).
  Contributions are accepted under those same terms.
- Do not commit machine-specific paths, cluster hostnames, or binary
  simulation outputs (`.trr`, `.edr`, `.log`) to `benchmarks/`.

## Development setup

Build instructions are in the top-level `README.md`. Run the ESP unit
tests after changing ewald code:

```bash
cd gromacs/build && make -j tests
```
