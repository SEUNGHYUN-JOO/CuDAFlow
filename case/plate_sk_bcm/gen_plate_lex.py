#!/usr/bin/env python3
"""
Generate a LEADING-EDGE-REFINED variant of the S&K flat-plate grid.

Base = SU2 tutorial mesh (349 x 120), which is uniform dx=1e-3 near x=0.  The
near-LE Cf comes out ~9% low on that spacing, so here we replace the streamwise
window x in [-0.03, 0.06] with a geometric cluster that reaches dx0=1e-4 AT the
leading edge (x=0) and grows out to the surrounding dx=1e-3.  x=0 stays an exact
node (the symmetry/slip -> wall split).  Wall-normal y is kept IDENTICAL to SU2.

Axis order: i = streamwise x, j = wall-normal y, k = span z (1 cell).
"""
import numpy as np, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

SPAN = 0.02
DX0  = 1.0e-4      # target spacing AT the leading edge
R    = 1.12        # geometric growth ratio away from the LE
WL, WR = -0.03, 0.06   # LE-refinement window
DXBG = 1.0e-3     # background spacing the cluster blends into

def read_su2_xy(fn):
    xs, ys = [], []
    mode=None; npoin=0; got=0
    for ln in open(fn):
        t=ln.split()
        if not t: continue
        if t[0]=='NPOIN=': npoin=int(t[1]); mode='pts'; got=0; continue
        if t[0] in ('NELEM=','NMARK=','NDIME='): mode=None; continue
        if mode=='pts' and got<npoin:
            try: xs.append(float(t[0])); ys.append(float(t[1])); got+=1
            except: pass
    return np.unique(np.round(np.array(xs),9)), np.unique(np.round(np.array(ys),10))

def half(x_end):
    """geometric points from 0 (exclusive) out to |x_end|, dx0->DXBG then uniform."""
    L = abs(x_end); pts=[]; x=0.0; dx=DX0
    while x < L - 1e-12:
        dx = min(dx, DXBG)
        x += dx
        if x > L: x = L
        pts.append(x)
        dx *= R
    return np.array(pts)

x0, y = read_su2_xy("su2_grid.su2")
# keep SU2 nodes OUTSIDE the window, splice a symmetric cluster inside it
outL = x0[x0 <= WL]
outR = x0[x0 >= WR]
right = half(WR)                 # 0 < x <= WR
left  = -half(WL)[::-1]          # WL <= x < 0
x = np.concatenate([outL, left, [0.0], right, outR])
x = np.unique(np.round(x, 9))
nx, ny = len(x), len(y)

z = np.array([0.0, SPAN])
Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
with open("plate_sk_lex.p3d", "wb") as f:
    np.array([1], np.int32).tofile(f)
    np.array([nx, ny, 2], np.int32).tofile(f)
    X.astype(np.float64).tofile(f); Y.astype(np.float64).tofile(f); Z.astype(np.float64).tofile(f)

ile = int(np.searchsorted(x, 0.0))     # first node with x>=0
ncx = nx - 1
with open("plate_sk_lex.bc", "w") as f:
    f.write(f"""0 imin 0 0 0 0 velocity_inlet
0 imax 0 0 0 0 pressure_outlet
0 jmin 0 0 1 {ile} slip_wall
0 jmin 0 0 {ile+1} {ncx} wall
0 jmax 0 0 0 0 pressure_outlet
0 kmin 0 0 0 0 symmetry
0 kmax 0 0 0 0 symmetry
""")

dxle = x[ile+1]-x[ile]
print(f"wrote plate_sk_lex.p3d  nodes {nx} x {ny} x 2  ({ncx*(ny-1)} cells, SU2 had {348*119})")
print(f"ile={ile}  x[ile]={x[ile]:.6f}  dx at LE={dxle:.2e} (SU2 was 1.0e-3)")
print(f"x window pts in [-0.03,0.06]: {np.sum((x>=WL)&(x<=WR))}")
