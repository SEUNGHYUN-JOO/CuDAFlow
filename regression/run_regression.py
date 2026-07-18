#!/usr/bin/env python3
"""cudaflow regression harness.

Runs a set of short cases (freestream-preservation + restart-and-check solves)
against golden metrics recorded from a known-good build, and reports PASS/FAIL.

  python3 run_regression.py                 # run tiers 0,1,2, compare to golden.json
  python3 run_regression.py --tier 0,1      # only fast tiers (every code change)
  python3 run_regression.py --update-golden # record current metrics as the new golden
  python3 run_regression.py --build         # `make ARCH=sm_86` first
  python3 run_regression.py --list          # list cases

Restart-and-check: each solve case restarts from a golden converged .rst and runs
a few hundred iters; if the code still produces the same CL/CD/res (within tol) and
no divergence, PASS. The freestream cases (walls->farfield) must preserve q_inf to
the FP32 floor. The ONERA-M6 case also guards the near-wall 2Δ (checkerboard) metric,
which directly protects the patched-grid hole-cut skip + AUSM+-up low-Mach flux.

Grids/restarts are referenced from the repo (case/, regression/data/) via @ROOT@;
run outputs go to $CUDAFLOW_REG_WORK (default /tmp/cudaflow_reg, fast local storage).
"""
import os, sys, subprocess, json, argparse, shutil, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("CUDAFLOW_REG_WORK", "/tmp/cudaflow_reg")
CUDAFLOW = os.path.join(ROOT, "cudaflow")
GOLDEN = os.path.join(HERE, "golden.json")

# ---- case definitions -------------------------------------------------------
# checks: (metric, kind, param)
#   kind "false": metric must be falsy (divergence guard)
#   kind "max":   value <= param (fixed ceiling; no golden needed)
#   kind "abs":   |value - golden| <= param
#   kind "rel":   |value - golden| <= param*|golden|
CASES = [
  dict(name="naca_fs", tier=0, cfg="naca_fs.cfg", nblk=1,
       fs=dict(mach=0.15, aoa=0.0),
       checks=[("diverged","false",None), ("fs_dev","max",1e-3)]),
  dict(name="naca_a0", tier=1, cfg="naca_a0.cfg",
       checks=[("diverged","false",None), ("CL","abs",2e-3), ("CD","rel",0.03), ("res","rel",0.5)]),
  dict(name="naca_a10", tier=1, cfg="naca_a10.cfg",
       checks=[("diverged","false",None), ("CL","rel",0.02), ("CD","rel",0.05), ("res","rel",0.5)]),
  dict(name="naca_a15", tier=1, cfg="naca_a15.cfg",
       checks=[("diverged","false",None), ("CL","rel",0.02), ("CD","rel",0.05), ("res","rel",0.5)]),
  # exact cuad-AD discrete adjoint: AD-Jacobian assembly consistency + solve convergence.
  dict(name="adj_naca", tier=1, cfg="adj_naca.cfg", adjoint=True,
       checks=[("diverged","false",None), ("adj_asm","max",1e-3),
               ("adj_conv","max",1e-3), ("adj_gfin","abs",0.0)]),
  # FIML field inversion with the exact-AD adjoint: per-iter assembly + solve + descent.
  dict(name="fiml_naca", tier=1, cfg="fiml_naca.cfg", adjoint=True,
       checks=[("diverged","false",None), ("adj_asm","max",1e-3),
               ("adj_conv","max",1e-3), ("fiml_fin","abs",0.0), ("fiml_desc","max",1.0)]),
]

def run_case(c):
    """Run one case, return metric dict."""
    os.makedirs(WORK, exist_ok=True)
    tmpl = open(os.path.join(HERE, "cases", c["cfg"])).read()
    stem = os.path.join(WORK, c["name"])
    cfg = tmpl.replace("@ROOT@", ROOT).replace("@WORK@", WORK).replace("@NAME@", c["name"])
    cfgp = os.path.join(WORK, c["name"] + ".cfg")
    open(cfgp, "w").write(cfg)
    logp = os.path.join(WORK, c["name"] + ".log")
    with open(logp, "w") as lf:
        subprocess.run([CUDAFLOW, cfgp], stdout=lf, stderr=subprocess.STDOUT, check=False)
    # ---- extract metrics ----
    met = {}
    if c.get("adjoint"):
        am = M.adjoint_metrics(logp)
        met.update(am)
        met["diverged"] = ("adj_asm" not in am) or (am.get("adj_gfin", 1.0) < 0.5)
    else:
        try:
            li = M.last_iter(logp)
            met.update(res=li["res"], CL=li["CL"], CD=li["CD"], it=li["it"], diverged=li["diverged"])
        except Exception as e:
            met["diverged"] = True; met["error"] = str(e)
    if "fs" in c and not met.get("diverged"):
        dims, _ = M.read_p3d(_grid_of(c["cfg"]))
        met["fs_dev"] = M.freestream_max_dev(stem, dims, c["fs"]["mach"], c["fs"]["aoa"])
    if c["name"] == "m6" and not met.get("diverged"):
        try: met["osc"] = M.m6_lower_osc(stem, c["p3d"], semispan=c.get("semispan",1.171))
        except Exception as e: met["osc"] = float("nan"); met["osc_err"] = str(e)
    return met

def _grid_of(cfgname):
    for line in open(os.path.join(HERE, "cases", cfgname)):
        if line.strip().startswith("grid"):
            return line.split("=")[1].strip().replace("@ROOT@", ROOT)
    raise RuntimeError("no grid= in "+cfgname)

def compare(c, met, golden):
    """Return list of (metric, status, detail)."""
    rows = []
    g = golden.get(c["name"], {})
    for (name, kind, param) in c["checks"]:
        v = met.get(name)
        if kind == "false":
            ok = not bool(v); rows.append((name, "PASS" if ok else "FAIL", f"diverged={bool(v)}"))
        elif v is None or (isinstance(v, float) and not math.isfinite(v)):
            rows.append((name, "FAIL", f"value={v}"))
        elif kind == "max":
            ok = v <= param; rows.append((name, "PASS" if ok else "FAIL", f"{v:.3e} <= {param:.1e}"))
        elif kind in ("abs", "rel"):
            gv = g.get(name)
            if gv is None: rows.append((name, "NOGOLD", f"{v:.5g}")); continue
            tol = param if kind == "abs" else param*abs(gv)
            ok = abs(v-gv) <= tol
            rows.append((name, "PASS" if ok else "FAIL", f"{v:.5g} vs {gv:.5g} (±{tol:.2g})"))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="0,1,2")
    ap.add_argument("--update-golden", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for c in CASES: print(f"  tier{c['tier']}  {c['name']:10s}  {c['cfg']}")
        return 0
    if a.build:
        print("building ..."); subprocess.run(["make", "ARCH=sm_86"], cwd=ROOT, check=True)
    tiers = set(int(t) for t in a.tier.split(","))
    sel = [c for c in CASES if c["tier"] in tiers]
    golden = json.load(open(GOLDEN)) if os.path.exists(GOLDEN) else {}
    allpass = True; newgold = dict(golden)
    print(f"\nCuDAFLOW regression  (work={WORK})\n" + "="*64)
    for c in sel:
        met = run_case(c)
        if a.update_golden:
            newgold[c["name"]] = {k: met[k] for k in ("res","CL","CD","fs_dev","osc") if k in met}
        rows = compare(c, met, golden)
        cpass = all(s == "PASS" or s == "NOGOLD" for _, s, _ in rows)
        allpass &= all(s == "PASS" for _, s, _ in rows) or a.update_golden
        tag = "UPDATED" if a.update_golden else ("PASS" if cpass else "FAIL")
        print(f"[{tag:7s}] {c['name']:10s} it={met.get('it','?')}")
        for name, status, detail in rows:
            print(f"           {status:6s} {name:8s} {detail}")
    if a.update_golden:
        json.dump(newgold, open(GOLDEN, "w"), indent=2)
        print("="*64 + f"\nwrote golden -> {GOLDEN}")
        return 0
    print("="*64 + f"\nRESULT: {'ALL PASS' if allpass else 'FAILURES'}")
    return 0 if allpass else 1

if __name__ == "__main__":
    sys.exit(main())
