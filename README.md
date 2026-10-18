# CuDAFLOW

**CUDA-based discrete-adjoint CFD.** A single-precision GPU finite-volume RANS/LES solver
with an exact **discrete adjoint** whose residual derivatives are produced by
`cuad`, a source-to-source automatic-differentiation compiler for CUDA. The adjoint drives
gradient-based **shape optimization**, **inverse design**, and **field inversion (FIML)**
directly from Python.

> **Latest CuAD:** the AD compiler is now developed as a separate repository,
> **[CuAD](https://github.com/SEUNGHYUN-JOO/CuAD)** (CUDA Automatic Differentiation).
> The copy in `cuad/` is the version this solver's committed AD sources were generated with
> and is kept for reproducibility. It has known defects that can silently give wrong
> derivatives (e.g. `c ? a : b` in reverse mode, a one-sided `if` inside a function, user
> functions nested in expressions, `copysign`), which are fixed in CuAD. Use CuAD for new work
> and refer to its repository for documentation and updates.

## Features

- **Flow solver (GPU, FP32):** structured multiblock, overset/chimera, AUSMPW+ with up to
  5th-order MUSCL / eMLP-VC reconstruction, full viscous fluxes, Spalart–Allmaras (RANS) and
  SA-DDES/IDDES/Vreman (LES), implicit red-black / line (DADI) smoothing and pseudo-time
  multigrid, dual-time unsteady.
- **Exact discrete adjoint:** every amplified derivative in the gradient chain — the Jacobian
  ∂R/∂Q, the objective seed ∂J/∂Q, the mesh sensitivity ∂R/∂X and the wall-distance term
  ∂R/∂wd — is produced by `cuad` AD (not finite difference). The ill-conditioned RANS adjoint
  amplifies any FD term, so exact derivatives are what make the shape gradient usable.
- **`cuad` — CUDA AD compiler:** Tapenade-style forward (tangent) and reverse (adjoint) mode
  via Clang LibTooling; handles arrays, structs, cross-call, `atomicAdd` and 2-D array access.
  The latest version is maintained as [CuAD](https://github.com/SEUNGHYUN-JOO/CuAD).
- **Optimization front-end (Python):** objectives `cd, cl, cf, cp, qw` and design variables
  (FFD control points or the SA field β), driven by pyOptSparse. Objective and constraints are
  plain Python callables of the CFD functionals.
- **PETSc adjoint solve:** the assembled block Jacobian is solved in double precision with
  GMRES + ILU (the only FP64 part; the flow stays FP32).

## Requirements

- NVIDIA GPU + CUDA toolkit (`nvcc`), compute capability ≥ 8.0 (edit `-arch=sm_86` in the
  `Makefile` for your card).
- [PETSc](https://petsc.org) (real, optimized build) + an MPI (OpenMPI). Set the paths in the
  `Makefile` (`PETSC_DIR`, `PETSC_ARCH`) or the environment.
- Python 3 with `numpy` and (for optimization) `pyoptsparse` — only needed for the optimizer.
- (Only to regenerate the AD sources) Clang/LLVM dev libraries, to build `cuad`.

## Build

```bash
make -j                       # -> ./cudaflow
```

The cuad-generated AD sources (`src/cuad_*_d.cuh`, `src/cuad_*_b.cuh`) are committed, so the
solver builds out of the box. To regenerate them after editing a `cuad` input:

```bash
cd cuad && ./build.sh                       # -> cuad/cuad (Clang LibTooling)
./cuad/cuad    src/cuad_flux_src.cu > src/cuad_flux_d.cuh
./cuad/cuad -r src/cuad_flux_src.cu > src/cuad_flux_b.cuh
make
```

## Run a case

```bash
./cudaflow case/plate_sk_bcm/plate_sk_lex.cfg
```

A `.cfg` is `key = value` lines (grid, BC, Mach, AoA, scheme, turbulence, adjoint options, …).
Output is base64-binary VTK: volume `*.vts/.vtm` and a wall surface `*_surf.vtp` (Cp + Cf),
readable in ParaView.

## Validation

| Case | Configuration | Result |
|---|---|---|
| Schubauer–Klebanoff flat plate | SA-BCM transition, M = 0.3, LE-refined grid | Skin friction matches the S&K transitional experiment |
| Axisymmetric Mach-7 SWBLI (Kussoy) | Spalart–Allmaras, Re = 57 000 / cm | Wall pressure / heating within ~1–2% of WIND-US SA |
| ONERA M6 transonic wing | M = 0.84, α = 3.06°, multiblock, eMLP-VC | λ-shock captured; Cp in line with CFL3D / FUN3D |

Schubauer–Klebanoff transitional flat plate — skin friction (`case/plate_sk_bcm`):

![Schubauer–Klebanoff flat plate skin friction](case/plate_sk_bcm/plate_sk_cf.png)

Kussoy Mach-7 axisymmetric SWBLI, 20° flare — wall pressure and heat transfer (`case/aswbli_m7`):

![Mach-7 SWBLI wall pressure and heating](case/aswbli_m7/aswbli_val.png)

ONERA M6 transonic wing — chordwise Cp at seven span stations (`case/onera_m6`):

![ONERA M6 chordwise Cp](case/onera_m6/m6Lconv_cp_clean.png)

Each figure is regenerated from the case's `.cf`/solution output by the `post_*.py` script in
that directory.

## Regression

Short freestream-preservation and restart-and-check solves, plus adjoint checks, compared to
golden metrics:

```bash
python3 regression/run_regression.py            # all tiers
python3 regression/run_regression.py --tier 0,1 # fast tiers (run on every change)
python3 regression/run_regression.py --list
```

The **adjoint** cases (`adj_naca`, `fiml_naca`) check the AD-Jacobian assembly consistency
`||gJac·q − dR|| ≈ 3.6e-4`, the PETSc adjoint convergence, and — for FIML — that the loss
actually descends. All grids for tiers 0–1 are included, so they run out of the box.

## Adjoint optimization

Enable the exact AD adjoint in the `.cfg`:

```
adjoint = 1   adj_ad = 1   adj_petsc = 1   mf_adjoint = 0   sens_p = 7
order = 3     limiter = none            # scheme currently covered by the cuad extraction
```

- **Shape optimization** (drag min with a lift floor), from Python:
  ```bash
  python3 opt/optimize_naca.py --grad adjoint --niter 8000 --nx 5 --ny 2 --cl-min 0.2
  ```
  Design variables = FFD control-point displacements; objective/constraints are Python
  callables of `{cd, cl}`; gradients come from the exact adjoint via the `ffd_eval` hook.
- **Inverse design** (match a target `cf`/`cp`): dump a target with `cf_target_out`, then run
  with `objective = cf` (or `cp`) and `obj_ref = target.bin` — `ffd_eval` reports the match
  functional and its exact-AD shape gradient.
- **Field inversion (FIML):** `objective = cf`, `obj_ref = experiment.bin`, `fiml = <steps>`
  — recovers the SA correction field β with the exact adjoint ψ each iteration.

## Repository layout

```
src/         GPU solver + discrete adjoint (CUDA/C++) + committed cuad-generated AD sources
cuad/        CUDA source-to-source AD compiler (bundled copy; latest: github.com/SEUNGHYUN-JOO/CuAD)
opt/         Python optimization front-end (fvopt.py) + worked example (optimize_naca.py)
regression/  regression harness (run_regression.py, metrics, golden, cases)
case/        example cases: plate_sk_bcm, aswbli_m7, onera_m6 (+ NACA grids)
tools/       plotting utilities
```

Large volume grids/solutions are **not** stored in the repo; regenerate example grids with the
`gen*.py` / `convert*.py` scripts in each `case/` directory.

## License

CuDAFLOW is released under the GNU General Public License v3.0 — see [`LICENSE`](LICENSE).

## Contact

**Seunghyun Joo** — M.S. student, Aerospace Vehicle Design Laboratory,
Department of Aerospace Engineering, Seoul National University — chlrh45351@gmail.com

Questions, bug reports and collaboration proposals are welcome — please use the GitHub issue
tracker for anything reproducible, or e-mail for the rest.
