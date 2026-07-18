#!/usr/bin/env python3
"""fvview — interactive flow-field viewer for CuDAFLOW VTK output.

Usage:
  python3 fvview.py case/cyl                # all cyl_*.vtm time steps, interactive GUI
  python3 fvview.py case/amr_000120.vtm     # single snapshot
  python3 fvview.py case/amr --save out.png --field mach --k 4   # headless render

GUI: field radio buttons | k-slice & time sliders | hole masking / block edges
     toggles | mouse wheel zoom, drag pan (matplotlib toolbar) | click to probe.
"""
import argparse, glob, os, re, sys
import numpy as np

FIELDS = ["rho", "u", "v", "w", "p", "nut", "iblank", "wdist"]
DERIVED = ["|V|", "mach", "cp"]

# ---------------------------------------------------------------- VTS/VTM parsing
def read_vts(fn):
    raw = open(fn, "rb").read()
    mark = raw.index(b"AppendedData")
    start = raw.index(b"_", mark) + 1
    hdr = raw[:mark].decode("ascii", "ignore")
    ni, nj, nk = map(int, re.search(r'Piece Extent="0 (\d+) 0 (\d+) 0 (\d+)"', hdr).groups())
    body = raw[start:]
    arrs, off = {}, 0
    for name in FIELDS:
        n = int(np.frombuffer(body, np.uint64, 1, off)[0]); off += 8
        arrs[name] = np.frombuffer(body, np.float32, n // 4, off).reshape(nk, nj, ni); off += n
    n = int(np.frombuffer(body, np.uint64, 1, off)[0]); off += 8
    pts = np.frombuffer(body, np.float32, n // 4, off).reshape(nk + 1, nj + 1, ni + 1, 3)
    return arrs, pts

def read_step(vtm):
    base = os.path.dirname(vtm)
    files = re.findall(r'file="([^"]+)"', open(vtm).read())
    blocks = []
    for f in files:
        try:
            blocks.append(read_vts(os.path.join(base, f)))
        except (FileNotFoundError, ValueError):
            pass
    return blocks

def field_of(arrs, name, mach_inf):
    if name in FIELDS: return arrs[name]
    u, v, w = arrs["u"], arrs["v"], arrs["w"]
    if name == "|V|": return np.sqrt(u*u + v*v + w*w)
    if name == "mach":
        c = np.sqrt(1.4 * arrs["p"] / np.maximum(arrs["rho"], 1e-12))
        return np.sqrt(u*u + v*v + w*w) / c
    if name == "cp":
        q = 0.5 * max(mach_inf, 1e-6) ** 2
        return (arrs["p"] - 1.0/1.4) / q
    raise KeyError(name)

# ---------------------------------------------------------------- viewer
class Viewer:
    def __init__(self, steps, labels, args):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider, RadioButtons, CheckButtons, Button
        self.plt = plt
        self.steps, self.labels, self.args = steps, labels, args
        self.istep = len(steps) - 1
        self.field = args.field
        self.k = args.k
        self.mask_holes = True
        self.edges = False
        self.fixed_clim = None

        self.fig = plt.figure(figsize=(13, 8))
        self.fig.canvas.manager.set_window_title("fvview — CuDAFLOW flow viewer")
        self.ax = self.fig.add_axes([0.24, 0.16, 0.72, 0.78])
        self.cax = self.fig.add_axes([0.965, 0.16, 0.012, 0.78])

        axcol = "0.92"
        self.rax = self.fig.add_axes([0.02, 0.35, 0.16, 0.55], facecolor=axcol)
        self.radio = RadioButtons(self.rax, FIELDS[:6] + DERIVED + ["iblank", "wdist"],
                                  active=(FIELDS[:6] + DERIVED + ["iblank", "wdist"]).index(self.field))
        self.radio.on_clicked(self.on_field)

        self.chax = self.fig.add_axes([0.02, 0.20, 0.16, 0.12], facecolor=axcol)
        self.checks = CheckButtons(self.chax, ["mask holes", "block edges"], [True, False])
        self.checks.on_clicked(self.on_check)

        nk = max(b[0]["rho"].shape[0] for b in steps[self.istep])
        self.skax = self.fig.add_axes([0.30, 0.055, 0.30, 0.03], facecolor=axcol)
        self.sk = Slider(self.skax, "k-slice", 0, max(nk - 1, 1), valinit=min(self.k, nk-1), valstep=1)
        self.sk.on_changed(self.on_k)

        if len(steps) > 1:
            self.stax = self.fig.add_axes([0.30, 0.015, 0.30, 0.03], facecolor=axcol)
            self.st = Slider(self.stax, "step", 0, len(steps) - 1, valinit=self.istep, valstep=1)
            self.st.on_changed(self.on_step)

        self.bax = self.fig.add_axes([0.66, 0.03, 0.10, 0.05])
        self.btn = Button(self.bax, "autoscale")
        self.btn.on_clicked(lambda e: (setattr(self, "fixed_clim", None), self.draw()))
        self.bax2 = self.fig.add_axes([0.78, 0.03, 0.10, 0.05])
        self.btn2 = Button(self.bax2, "lock range")
        self.btn2.on_clicked(lambda e: (setattr(self, "fixed_clim", self.last_clim), None))

        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.probe_txt = None
        self.draw()

    # ---------- widget callbacks
    def on_field(self, label): self.field = label; self.draw()
    def on_k(self, val): self.k = int(val); self.draw()
    def on_step(self, val): self.istep = int(val); self.draw()
    def on_check(self, label):
        if label == "mask holes": self.mask_holes = not self.mask_holes
        else: self.edges = not self.edges
        self.draw()

    def on_click(self, ev):
        if ev.inaxes != self.ax or ev.button != 1 or self.plt.get_current_fig_manager().toolbar.mode:
            return
        best = None
        for arrs, pts in self.steps[self.istep]:
            k = min(self.k, arrs["rho"].shape[0] - 1)
            cc = 0.25 * (pts[k, :-1, :-1, :2] + pts[k, :-1, 1:, :2] + pts[k, 1:, :-1, :2] + pts[k, 1:, 1:, :2])
            d2 = (cc[..., 0] - ev.xdata) ** 2 + (cc[..., 1] - ev.ydata) ** 2
            j, i = np.unravel_index(np.argmin(d2), d2.shape)
            if best is None or d2[j, i] < best[0]:
                best = (d2[j, i], arrs, k, j, i)
        _, arrs, k, j, i = best
        vals = ", ".join(f"{f}={arrs[f][k, j, i]:.4g}" for f in ["rho", "u", "v", "p", "nut"])
        msg = f"({ev.xdata:.3f}, {ev.ydata:.3f}) kji=({k},{j},{i}): {vals}, ib={int(arrs['iblank'][k, j, i])}"
        print(msg)
        if self.probe_txt: self.probe_txt.remove()
        self.probe_txt = self.ax.annotate(msg, (0.01, 0.01), xycoords="axes fraction",
                                          fontsize=8, color="k",
                                          bbox=dict(fc="w", alpha=0.8, ec="0.6"))
        self.fig.canvas.draw_idle()

    # ---------- rendering
    def draw(self):
        ax = self.ax
        xlim, ylim = (ax.get_xlim(), ax.get_ylim()) if ax.lines or ax.collections else (None, None)
        ax.clear()
        self.probe_txt = None
        blocks = self.steps[self.istep]
        # global range over active cells
        vmin, vmax = 1e30, -1e30
        slices = []
        for arrs, pts in blocks:
            k = min(self.k, arrs["rho"].shape[0] - 1)
            C = field_of(arrs, self.field, self.args.mach)[k].astype(float)
            if self.mask_holes and self.field != "iblank":
                C = np.ma.masked_where(arrs["iblank"][k] == 0, C)
            slices.append((C, pts[k, :, :, 0], pts[k, :, :, 1]))
            if np.ma.count(np.ma.masked_invalid(C)):
                vmin = min(vmin, float(np.ma.masked_invalid(C).min()))
                vmax = max(vmax, float(np.ma.masked_invalid(C).max()))
        if self.fixed_clim: vmin, vmax = self.fixed_clim
        if vmin >= vmax: vmax = vmin + 1e-12
        self.last_clim = (vmin, vmax)
        qm = None
        for C, X, Y in slices:
            qm = ax.pcolormesh(X, Y, C, cmap=self.args.cmap, vmin=vmin, vmax=vmax, shading="flat")
            if self.edges:
                ax.plot(np.concatenate([X[0, :], X[:, -1], X[-1, ::-1], X[::-1, 0]]),
                        np.concatenate([Y[0, :], Y[:, -1], Y[-1, ::-1], Y[::-1, 0]]),
                        color="0.3", lw=0.5)
        ax.set_aspect("equal")
        ax.set_title(f"{self.labels[self.istep]}   {self.field}   k={self.k}   "
                     f"[{vmin:.4g}, {vmax:.4g}]   {len(blocks)} blocks")
        if xlim and xlim != (0.0, 1.0): ax.set_xlim(xlim); ax.set_ylim(ylim)
        self.cax.clear()
        if qm is not None: self.fig.colorbar(qm, cax=self.cax)
        self.fig.canvas.draw_idle()

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help=".vtm file, or output prefix (loads all <prefix>_*.vtm)")
    ap.add_argument("--field", default="mach", help="initial field (rho u v w p nut |V| mach cp iblank wdist)")
    ap.add_argument("--k", type=int, default=0, help="initial k-slice")
    ap.add_argument("--mach", type=float, default=0.2, help="freestream Mach (for cp)")
    ap.add_argument("--cmap", default="turbo")
    ap.add_argument("--save", default=None, help="render to PNG (headless) instead of GUI")
    ap.add_argument("--step", type=int, default=-1, help="time step index for --save")
    args = ap.parse_args()

    if args.target.endswith(".vtm"):
        vtms = [args.target]
    else:
        vtms = sorted(glob.glob(args.target + "_*.vtm"))
    if not vtms:
        sys.exit(f"no .vtm files found for '{args.target}'")
    print(f"loading {len(vtms)} step(s)...")
    steps = [read_step(v) for v in vtms]
    labels = [os.path.basename(v).replace(".vtm", "") for v in vtms]
    steps = [s for s in steps if s]
    if not steps: sys.exit("no readable blocks")

    if args.save:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = Viewer(steps, labels, args)
    if args.save:
        v.istep = args.step % len(steps)
        v.draw()
        v.fig.savefig(args.save, dpi=150)
        print(f"wrote {args.save}")
    else:
        plt.show()

if __name__ == "__main__":
    main()
