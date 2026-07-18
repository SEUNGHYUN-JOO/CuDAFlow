#!/usr/bin/env python3
import math
"""Metric extraction for the cudaflow regression harness.
Parses the solver console log and the .vts flow field into scalar metrics that
run_regression.py compares against golden values.
"""
import numpy as np, struct, re, glob, math

# ---- console log ----
def last_iter(logpath):
    """Return dict from the last 'it ...' console line: it, res, res_rel, CL, CD.
    Also flags divergence (nan/inf) anywhere in the log."""
    it = res = res_rel = cl = cd = None
    diverged = False
    for line in open(logpath, errors="ignore"):
        s = line.strip()
        if ("nan" in s.lower() or "inf" in s.lower()) and s.startswith("it"):
            diverged = True
        m = re.match(r"it\s+(\d+)\s+t\s+\S+\s+cfl\s+\S+\s+res\s+(\S+)\s+\(([^)]+)\)\s+CL\s+(\S+)\s+CD\s+(\S+)", s)
        if m:
            it = int(m.group(1)); res = float(m.group(2)); res_rel = float(m.group(3))
            cl = float(m.group(4)); cd = float(m.group(5))
    if it is None:
        raise RuntimeError(f"no 'it' line in {logpath}")
    if not (math.isfinite(res) and math.isfinite(cl) and math.isfinite(cd)):
        diverged = True
    return dict(it=it, res=res, res_rel=res_rel, CL=cl, CD=cd, diverged=diverged)

# ---- binary Plot3D (solver format: int32 nb, dims[ni,nj,nk]*nb, xyz f64 per block) ----
def read_p3d(path):
    with open(path, "rb") as f:
        nb = struct.unpack("i", f.read(4))[0]
        dims = [struct.unpack("iii", f.read(12)) for _ in range(nb)]
        nodes = []
        for (ni, nj, nk) in dims:
            n = ni*nj*nk
            X = np.frombuffer(f.read(8*n), np.float64).reshape(nk, nj, ni)
            Y = np.frombuffer(f.read(8*n), np.float64).reshape(nk, nj, ni)
            Z = np.frombuffer(f.read(8*n), np.float64).reshape(nk, nj, ni)
            nodes.append((X, Y, Z))
    return dims, nodes

# the solver writes <output>_<iter6>_b<NN>.vts ; find the latest for a stem+block
def latest_vts(stem, b):
    g = sorted(glob.glob(f"{stem}_*_b{b:02d}.vts"))
    if not g: raise FileNotFoundError(f"no vts for {stem}_*_b{b:02d}.vts")
    return g[-1]

# ---- VTS cell data (float32 raw-appended, UInt64 size prefix, i-fastest) ----
def read_vts_cells(path, ncell):
    raw = open(path, "rb").read(); he = raw.find(b"<AppendedData")
    head = raw[:he].decode("latin1")
    names = re.findall(r'Name="(\w+)"[^>]*offset="(\d+)"', head)
    m = raw.find(b"_", he) + 1; out = {}
    for nm, off in names:
        o = m + int(off); sz = struct.unpack("<Q", raw[o:o+8])[0]
        d = np.frombuffer(raw[o+8:o+8+sz], np.float32)
        if d.size == ncell: out[nm] = d
    return out

# ---- freestream deviation: max|q - q_inf| over all blocks (walls->farfield run) ----
def freestream_max_dev(stem, dims, mach, aoa_deg):
    al = math.radians(aoa_deg)
    uinf = mach*math.cos(al); vinf = mach*math.sin(al); pinf = 1.0/1.4
    dev = 0.0
    for b, (ni, nj, nk) in enumerate(dims):
        nc = (ni-1)*(nj-1)*(nk-1)
        D = read_vts_cells(latest_vts(stem, b), nc)
        if "u" not in D: continue
        dev = max(dev,
                  np.abs(D["u"]-uinf).max(), np.abs(D["v"]-vinf).max(),
                  np.abs(D["w"]).max(), np.abs(D["p"]-pinf).max())
    return float(dev)

# ---- ONERA M6 lower-surface 2Δ oscillation metric (guards hole-cut + low-Mach fixes) ----
# block1 = lower surface (axis0=span, axis1=chord). checkerboard -> large 2nd-difference.
def m6_lower_osc(stem, p3d, block=1, eta=0.65, semispan=1.171):
    dims, nodes = read_p3d(p3d)
    ni, nj, nk = dims[block]; nic, njc, nic2 = ni-1, nj-1, ni-1
    D = read_vts_cells(latest_vts(stem, block), (ni-1)*(nj-1)*(nk-1))
    p = D["p"].reshape(nk-1, nj-1, ni-1)[0]                 # wall k=0 -> (njc,nic)
    X, Y, Z = nodes[block]
    z = 0.25*(Z[0,:-1,:-1]+Z[0,:-1,1:]+Z[0,1:,:-1]+Z[0,1:,1:])
    jl = int(np.argmin(np.abs(z[:, z.shape[1]//2] - eta*semispan)))
    cp = (p[jl, :] - 1.0/1.4) / (0.5*0.8395**2)
    lo = min(96, cp.size-4)
    return float(np.abs(np.diff(cp[lo-8:lo+16], 2)).mean())  # near-wall 2Δ metric

def adjoint_metrics(logpath):
    """Extract the exact-AD adjoint checks from an ffd_eval/cuad_jac log:
       adj_asm  = ||gJac*q - dR||/||dR||   (AD-Jacobian assembly consistency, ~3.6e-4)
       adj_conv = worst PETSc adjoint |r|/|b| (should converge, <1e-3)
       adj_gfin = 1.0 if the design gradient row is all finite else 0.0."""
    asm = None; conv = 0.0; gfin = 1.0
    for line in open(logpath, errors="ignore"):
        m = re.search(r"assembly check:\s*\|\|gJac\*q - dR\|\|/\|\|dR\|\|\s*=\s*(\S+)", line)
        if m: asm = float(m.group(1))
        m = re.search(r"GMRES\+ILU\(\d+\)\s*final\s*\|r\|/\|b\|\s*(\S+)", line)
        if m: conv = max(conv, float(m.group(1)))
        if "nan" in line.lower() and "design" in line.lower(): gfin = 0.0
    # FIML loop lines: "fiml  N  J=...  |grad|=...  max|db|=..."
    Js = []; gfin_f = 1.0
    for line in open(logpath, errors="ignore"):
        m = re.search(r"fiml\s+\d+\s+J=(\S+)\s+\|grad\|=(\S+)", line)
        if m:
            jv = float(m.group(1)); gv = float(m.group(2)); Js.append(jv)
            if not (math.isfinite(jv) and math.isfinite(gv)): gfin_f = 0.0
    d = {}
    if asm is not None: d["adj_asm"] = asm
    d["adj_conv"] = conv; d["adj_gfin"] = gfin
    if Js:
        d["fiml_fin"] = gfin_f
        d["fiml_desc"] = (Js[-1] / Js[0]) if Js[0] > 0 else 0.0   # <1 = loss decreased
    return d
