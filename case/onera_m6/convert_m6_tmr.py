#!/usr/bin/env python3
# Convert the official TMR HCF structured M6 grid (Fortran-unformatted multiblock
# Plot3D, wing_strct.1.ufmt) to the solver binary p3d (m6t.p3d) and write m6t.bc.
# Single block; topology from the .nmf:
#   imin = pole (tip axis singularity) -> symmetry (collapsed, ~zero area)
#   imax = symmetry_y (root plane)     -> symmetry
#   jmin = viscous_solid (wing)        -> wall
#   jmax = farfield                    -> farfield
#   kmin<->kmax = one_to_one           -> match (chordwise O-grid seam, aligned)
import numpy as np, struct
SRC = "wing_gen/wing_release_072319/wing_strct.1.ufmt"

raw = open(SRC,"rb").read(); off = 0
def rec(off):
    n = struct.unpack("i", raw[off:off+4])[0]
    data = raw[off+4:off+4+n]
    assert struct.unpack("i", raw[off+4+n:off+8+n])[0] == n
    return data, off+8+n
d,off = rec(off); nb = np.frombuffer(d,np.int32)[0]; assert nb==1
d,off = rec(off); ni,nj,nk = np.frombuffer(d,np.int32)
n = ni*nj*nk
d,off = rec(off); xyz = np.frombuffer(d,np.float64)
X = xyz[0:n]; Y = xyz[n:2*n]; Z = xyz[2*n:3*n]     # i-fastest
print(f"block {ni}x{nj}x{nk} = {(ni-1)*(nj-1)*(nk-1)} cells")
print(f"X[{X.min():.3f},{X.max():.3f}] Y[{Y.min():.4f},{Y.max():.4f}] Z[{Z.min():.3f},{Z.max():.3f}]")

with open("m6t.p3d","wb") as f:
    np.array([1],np.int32).tofile(f); np.array([ni,nj,nk],np.int32).tofile(f)
    X.astype(np.float64).tofile(f); Y.astype(np.float64).tofile(f); Z.astype(np.float64).tofile(f)
print("wrote m6t.p3d")

open("m6t.bc","w").write("""0 imin 0 0 0 0 symmetry
0 imax 0 0 0 0 symmetry
0 jmin 0 0 0 0 wall
0 jmax 0 0 0 0 farfield
0 kmin 0 0 0 0 match 0 kmax
0 kmax 0 0 0 0 match 0 kmin
""")
print("wrote m6t.bc")
# first off-wall spacing (wall = jmin) for y+ sanity
Xr = X.reshape(nk,nj,ni); Yr = Y.reshape(nk,nj,ni); Zr = Z.reshape(nk,nj,ni)
# wall at j=0; first radial spacing at a mid station
dxn = np.sqrt((Xr[:,1,:]-Xr[:,0,:])**2+(Yr[:,1,:]-Yr[:,0,:])**2+(Zr[:,1,:]-Zr[:,0,:])**2)
print(f"first off-wall spacing: min {dxn.min():.3e} mean {dxn[dxn>0].mean():.3e}")
