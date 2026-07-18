#!/usr/bin/env python3
"""
Post-process CuDAFLOW wall output for the Schubauer & Klebanoff transitional flat plate.
Plots skin friction Cf vs local Reynolds number Re_x and compares against:
  - S&K experiment (NT_SK_exp.csv)
  - Blasius laminar      Cf = 0.664 / sqrt(Re_x)
  - turbulent (1/7-power) Cf = 0.0576 / Re_x^0.2

  Usage:  python3 post_plate.py [plate_sk_bcm.cf]
"""
import sys, os, numpy as np

CF = sys.argv[1] if len(sys.argv) > 1 else "plate_sk_bcm.cf"

def read_cf(fn):
    d = []
    for ln in open(fn):
        if ln.startswith("#"): continue
        t = ln.split()
        if len(t) >= 3:
            d.append([float(t[1]), float(t[2])])   # Re_x, Cf
    d = np.array(d)
    d = d[d[:, 0] > 0]                              # plate only (Re_x>0)
    return d[np.argsort(d[:, 0])]

def load_exp(fn):
    d = []
    for ln in open(fn):
        t = ln.replace(",", " ").split()
        try: d.append([float(t[0]), float(t[1])])
        except: pass
    return np.array(d)

cf = read_cf(CF)
rex, cfv = cf[:, 0], cf[:, 1]
exp = load_exp("NT_SK_exp.csv") if os.path.exists("NT_SK_exp.csv") else None

# transition location (min Cf then rise) from CuDAFLOW
m = (rex > 1e5) & (rex < 4.5e6)
if m.sum():
    imin = np.argmin(cfv[m]); rex_tr = rex[m][imin]
    print(f"CuDAFLOW Cf min (transition onset) at Re_x = {rex_tr:.3e}  (Cf_min={cfv[m][imin]:.4e})")
if exp is not None:
    ie = np.argmin(exp[:, 1]); print(f"exp   Cf min (transition onset) at Re_x = {exp[ie,0]:.3e}  (Cf_min={exp[ie,1]:.4e})")

rr = np.logspace(np.log10(max(rex.min(),1e4)), np.log10(rex.max()), 200)
lam = 0.664/np.sqrt(rr); turb = 0.0576/rr**0.2

with open("plate_sk_cf.dat", "w") as f:
    f.write("# Re_x  Cf_CuDAFLOW\n")
    for i in range(len(rex)): f.write(f"{rex[i]:.6e} {cfv[i]:.6e}\n")
print("wrote plate_sk_cf.dat")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.loglog(rr, lam, 'k--', lw=1, label=r'Blasius laminar $0.664/\sqrt{Re_x}$')
    ax.loglog(rr, turb, 'k:', lw=1, label=r'turbulent $0.0576/Re_x^{0.2}$')
    if exp is not None: ax.loglog(exp[:,0], exp[:,1], 'ks', ms=5, mfc='none', label='S&K experiment')
    ax.loglog(rex, cfv, '-', color='C3', lw=2, label='CuDAFLOW SA-BCM')
    ax.set_xlabel(r'$Re_x$'); ax.set_ylabel(r'$C_f$')
    ax.set_title('Schubauer & Klebanoff transitional flat plate — SA-BCM')
    ax.set_xlim(1e4, 6e6); ax.set_ylim(3e-4, 1e-2)
    ax.legend(); ax.grid(True, which='both', alpha=0.3)
    fig.tight_layout(); fig.savefig("plate_sk_cf.png", dpi=130)
    print("wrote plate_sk_cf.png")
except Exception as e:
    print("(matplotlib unavailable, wrote table only):", e)
