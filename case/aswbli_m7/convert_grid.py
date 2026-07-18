#!/usr/bin/env python3
# Convert TMR axiswblim7 (Kussoy M=7) PLOT3D grids to CuDAFLOW ASCII multiblock format.
# TMR axis order per block: (I=2 wedge, J=streamwise, K=wall-normal), coords in cm.
# CuDAFLOW convention (match plate/naca quasi-2D cases): i=streamwise, j=wall-normal, k=wedge(2).
# So we transpose (I,J,K)->(i=J, j=K, k=I).  Interface: blk0 imax <-> blk1 imin.
import numpy as np, sys, os

SRC = os.environ.get("GRIDSRC")
LEVELS = {"L0":"0levdn","L1":"1levdn","L2":"2levdn","L3":"3levdn"}  # L0 finest

def read_p3d_ascii(fn):
    t = open(fn).read().split()
    it = iter(t); nb = int(next(it))
    dims = [[int(next(it)) for _ in range(3)] for _ in range(nb)]
    vals = np.array([float(x) for x in it], dtype=np.float64)
    blocks=[]; p=0
    for (ni,nj,nk) in dims:
        n=ni*nj*nk
        # PLOT3D order: i fastest, then j, then k  -> reshape (nk,nj,ni)
        x=vals[p:p+n].reshape(nk,nj,ni); y=vals[p+n:p+2*n].reshape(nk,nj,ni); z=vals[p+2*n:p+3*n].reshape(nk,nj,ni)
        p+=3*n; blocks.append((ni,nj,nk,x,y,z))
    return blocks

def transpose_block(b):
    ni,nj,nk,x,y,z = b               # ni=2(wedge) nj=streamwise nk=wallnormal ; arrays [nk,nj,ni]
    # new: I'=streamwise(nj), J'=wallnormal(nk), K'=wedge(ni)
    # arrays indexed [k',j',i'] = [wedge, wallnormal, streamwise] -> from old [old_k=wallnormal, old_j=streamwise, old_i=wedge]
    # old array a[old_k, old_j, old_i]; want new a'[k'=wedge, j'=wallnormal, i'=streamwise] = a[j'(wallnormal)->old_k, i'(streamwise)->old_j, k'(wedge)->old_i]
    def tr(a):  # a[old_k(wn), old_j(sw), old_i(wedge)] -> [wedge, wn, sw]
        return np.transpose(a, (2,0,1))   # axes: old(0=wn,1=sw,2=wedge) -> (wedge,wn,sw)
    X,Y,Z = tr(x),tr(y),tr(z)             # shape [k'=2, j'=nk(wn), i'=nj(sw)]
    nI,nJ,nK = nj, nk, ni                 # new node dims (streamwise, wallnormal, wedge)
    return nI,nJ,nK,X,Y,Z

def write_p3d_ascii(fn, tblocks):
    with open(fn,"w") as f:
        f.write(f"{len(tblocks)}\n")
        for (nI,nJ,nK,X,Y,Z) in tblocks:
            f.write(f"{nI} {nJ} {nK}\n")
        for (nI,nJ,nK,X,Y,Z) in tblocks:
            for A in (X,Y,Z):
                # write with i' fastest, then j', then k'  (A is [k',j',i'])
                flat=A.reshape(-1)   # C-order: k' slowest, i' fastest -> matches PLOT3D i-fastest
                f.write("\n".join(f"{v:.9e}" for v in flat)); f.write("\n")

for tag,lev in LEVELS.items():
    src=os.path.join(SRC,f"kussoy_2zn_{lev}.p3dfmt")
    if not os.path.exists(src): 
        print("skip",tag,src); continue
    blks=read_p3d_ascii(src)
    tb=[transpose_block(b) for b in blks]
    # sanity: interface blk0 imax (i'=last streamwise) vs blk1 imin (i'=0)
    b0=tb[0]; b1=tb[1]
    if0=np.stack([b0[3][:,:,-1],b0[4][:,:,-1],b0[5][:,:,-1]])   # [3,k',j']
    if1=np.stack([b1[3][:,:,0], b1[4][:,:,0], b1[5][:,:,0]])
    dif=np.abs(if0-if1).max()
    out=f"aswbli_{tag}.p3d"
    write_p3d_ascii(out,tb)
    ni,nj,nk=b0[0],b0[1],b0[2]
    print(f"{tag}({lev}): per-block nodes i(sw)={ni} j(wn)={nj} k(wedge)={nk} | 2 blocks | "
          f"interface max|d|={dif:.2e} | wall z@blk0 i0 = {b0[5][0,0,0]:.4f}..{b0[5][0,-1,0]:.4f} -> {out}")
