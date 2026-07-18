#!/usr/bin/env python3
"""Plot skin friction Cf vs Re_x from CuDAFLOW .cf output, with reference curves.

  python3 cfplot.py case/plateles.cf [more.cf ...] --save cf.png
  python3 cfplot.py case/plateSK.cf --label "S&K LES"

Overlays: laminar Blasius (0.664/sqrt(Re_x)), turbulent (0.0576 Re_x^-0.2),
and the Schubauer & Klebanoff natural-transition band (Re_x ~ 2.7-3.4e6).
"""
import argparse, sys
import numpy as np

def load(fn):
    d = np.loadtxt(fn, comments="#")
    d = d[np.argsort(d[:, 1])]
    return d[:, 1], d[:, 2]      # Re_x, Cf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--label", nargs="*", default=None)
    ap.add_argument("--save", default=None)
    ap.add_argument("--sk", action="store_true", help="mark S&K transition band")
    ap.add_argument("--xlog", action="store_true")
    args = ap.parse_args()

    import matplotlib
    if args.save: matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))
    rex_all = []
    for i, fn in enumerate(args.files):
        rex, cf = load(fn)
        m = rex > 0
        rex, cf = rex[m], cf[m]
        rex_all.append(rex)
        lbl = (args.label[i] if args.label and i < len(args.label) else fn.split("/")[-1])
        ax.plot(rex, cf, lw=1.6, label=lbl, zorder=3)

    rex = np.concatenate(rex_all)
    r = np.logspace(np.log10(max(rex.min(), 1e3)), np.log10(rex.max()), 300)
    ax.plot(r, 0.664 / np.sqrt(r), "k--", lw=1.2, label="laminar Blasius  0.664/√Reₓ", zorder=2)
    ax.plot(r, 0.0576 * r**-0.2, "k:", lw=1.4, label="turbulent  0.0576·Reₓ⁻⁰·²", zorder=2)
    if args.sk or rex.max() > 2e6:
        ax.axvspan(2.7e6, 3.4e6, color="0.85", zorder=1, label="S&K transition band")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Reₓ = ρ∞U∞x/μ")
    ax.set_ylabel("C_f")
    ax.set_title("Flat-plate skin friction — transition")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=150)
        print("wrote", args.save)
    else:
        plt.show()

if __name__ == "__main__":
    main()
