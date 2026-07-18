#!/usr/bin/env python3
"""shape optimization of NACA 0012 on cudaflow, driven by cuad/cudaflow
adjoint gradients through the fvopt Python front-end.

Example: minimize drag (CD) subject to a lift floor (CL >= target), with FFD
control-point y-displacements as the design variables.  Everything below —
objective, constraint, design-variable bounds — is plain Python, exactly the
degrees of freedom a design engineer expects.
"""
import os, argparse
from fvopt import CuDAFlowOpt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--niter", type=int, default=1500)
    ap.add_argument("--nx", type=int, default=5)
    ap.add_argument("--ny", type=int, default=2)
    ap.add_argument("--maxit", type=int, default=10)
    ap.add_argument("--cl-min", type=float, default=0.06)
    ap.add_argument("--mf", type=int, default=1)   # matrix-free adjoint (low memory)
    ap.add_argument("--grad", choices=["adjoint", "fd"], default="fd")
    ap.add_argument("--fd-step", type=float, default=1e-3)
    ap.add_argument("--bound", type=float, default=0.004)  # max FFD y-displacement (frac chord)
    args = ap.parse_args()

    ndv = args.nx * args.ny * 1

    # cudaflow base config (grid paths are relative to the working dir = case/)
    cfg = dict(
        grid="naca.p3d", bc="naca.bc", grid_binary=1,
        mach=0.1, aoa=2.0, reynolds=200000, tinf=300,
        viscous=1, turb="sa", order=3, limiter="none",
        implicit=1, sweeps=6, omega=1.5, cfl=2, cfl_max=60, cfl_ramp=2000,
        aref=1.0, nprint=1000, nsave=100000, output="naca_opt",
        # ---- EXACT cuad-AD discrete adjoint (all four derivatives AD; PETSc solve) ----
        mf_adjoint=0, adj_petsc=1, adj_ad=1, sens_p=7,
        ffd_box="-0.05 1.05 -0.15 0.15 -1.0 1.0",
        ffd_nx=args.nx, ffd_ny=args.ny, ffd_nz=1,
    )

    opt = CuDAFlowOpt(exe=os.path.join(ROOT, "cudaflow"),
                   cfg_template=cfg,
                   workdir=os.path.join(ROOT, "case"),
                   niter=args.niter, verbose=True,
                   grad=args.grad, fd_step=args.fd_step)

    # ----- design variables (Python) -----
    # small FFD displacements keep the mesh valid; scale=1 so SLSQP steps are in
    # physical units (no re-scaling of the finite-difference gradients).
    opt.add_dv("shape", n=ndv, lower=-args.bound, upper=args.bound,
               value=0.0, scale=1.0)

    # ----- objective + constraints (Python callables of the CFD functionals) -----
    opt.set_objective("CD", lambda f: f["cd"])            # minimize drag
    opt.add_constraint("CL", lambda f: f["cl"], lower=args.cl_min)  # keep lift

    print(f"NACA 0012 drag minimization: {ndv} FFD design vars, CL >= {args.cl_min}")
    sol = opt.optimize(optimizer="SLSQP", maxit=args.maxit)
    print(sol)
    print("\nhistory (CD, CL, obj):")
    for i, h in enumerate(opt.history):
        print(f"  {i:3d}  CD={h['cd']:.6e}  CL={h['cl']:.6e}")

if __name__ == "__main__":
    main()
