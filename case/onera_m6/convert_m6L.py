#!/usr/bin/env python3
# Convert the pyHyp ASCII multiblock Plot3D M6 volume (m6_vol.xyz) to the solver's
# binary Plot3D (m6.p3d) and auto-generate m6.bc by geometric face matching:
#   every block: kmin = wall (wing/cap surface), kmax = farfield (outer march).
#   side (i/j) faces: all-nodes on root plane Z~0 -> symmetry; else find the
#   coincident donor face on another block -> match with computed transform;
#   any leftover -> farfield (report).
# Correctness is gated by a freestream-preservation run afterwards.
import numpy as np, struct, sys
np.set_printoptions(suppress=True)

toks = open((__import__("sys").argv[1] if len(__import__("sys").argv)>1 else "m6_vol.xyz")).read().split()
nb = int(toks[0]); p = 1
dims = []
for b in range(nb):
    dims.append((int(toks[p]),int(toks[p+1]),int(toks[p+2]))); p += 3
blocks = []   # X[k][j][i]
for b in range(nb):
    ni,nj,nk = dims[b]; n = ni*nj*nk
    d = np.array(toks[p:p+3*n], np.float64); p += 3*n
    X = d[0*n:1*n].reshape(nk,nj,ni)
    Y = d[1*n:2*n].reshape(nk,nj,ni)
    Z = d[2*n:3*n].reshape(nk,nj,ni)
    blocks.append((X,Y,Z))
print("blocks:", dims)

# ---- write binary Plot3D (int32 nb, dims[ni,nj,nk]*nb, then x/y/z float64 per blk, i fastest) ----
with open((__import__("sys").argv[2]+".p3d" if len(__import__("sys").argv)>2 else "m6.p3d"),"wb") as f:
    np.array([nb],np.int32).tofile(f)
    for (ni,nj,nk) in dims: np.array([ni,nj,nk],np.int32).tofile(f)
    for b in range(nb):
        X,Y,Z = blocks[b]
        X.astype(np.float64).tofile(f); Y.astype(np.float64).tofile(f); Z.astype(np.float64).tofile(f)
print("wrote m6.p3d")

# ---- face node extraction with tangential axes matching cellOfFace() ----
# face id: 0 imin,1 imax,2 jmin,3 jmax,4 kmin,5 kmax
# tangential (a,b): dir0(i)->(j,k), dir1(j)->(k,i), dir2(k)->(i,j)
def face_nodes(b, face):
    X,Y,Z = blocks[b]; nk,nj,ni = X.shape
    d, side = face//2, face%2
    if d==0:
        i = 0 if side==0 else ni-1
        P = np.stack([X[:,:,i],Y[:,:,i],Z[:,:,i]],-1)   # [k][j]
        P = P.transpose(1,0,2)                          # [j][k] = [a][b]
    elif d==1:
        j = 0 if side==0 else nj-1
        P = np.stack([X[:,j,:],Y[:,j,:],Z[:,j,:]],-1)   # [k][i]
        # a=k,b=i  -> already [k][i]
    else:
        k = 0 if side==0 else nk-1
        P = np.stack([X[k,:,:],Y[k,:,:],Z[k,:,:]],-1)   # [j][i]
        P = P.transpose(1,0,2)                          # [i][j] = [a][b]
    return P   # shape [na_node][nb_node][3]

R = 6   # coord rounding decimals for signature
def sig(P):
    a = np.round(P.reshape(-1,3), R)
    return frozenset(map(tuple, a))

# collect side faces (i/j only) of every block
side_faces = [(b,fc) for b in range(nb) for fc in (0,1,2,3)]
sigmap = {}
for (b,fc) in side_faces:
    sigmap[(b,fc)] = sig(face_nodes(b,fc))

def find_match(b,fc):
    s = sigmap[(b,fc)]
    for (b2,fc2) in side_faces:
        if (b2,fc2)==(b,fc): continue
        if sigmap[(b2,fc2)]==s: return (b2,fc2)
    return None

def cell_dims_of_face(b, face):
    ni,nj,nk = dims[b]; d=face//2
    if d==0: return nj-1, nk-1   # (a=j,b=k) cells
    if d==1: return nk-1, ni-1   # (a=k,b=i)
    return ni-1, nj-1            # (a=i,b=j)

def transform(bR,fR,bD,fD):
    """receiver face (bR,fR) -> donor (bD,fD): return ta,tb,da0,db0 (1-based da0/db0)."""
    PR = face_nodes(bR,fR)   # [pa][pb][3] node
    PD = face_nodes(bD,fD)
    NA,NB = PR.shape[0], PR.shape[1]
    # donor node lookup
    dloc = {}
    for r in range(PD.shape[0]):
        for s in range(PD.shape[1]):
            dloc[tuple(np.round(PD[r,s],R))] = (r,s)
    def dfind(pt): return dloc[tuple(np.round(pt,R))]
    r00,s00 = dfind(PR[0,0])
    r10,s10 = dfind(PR[NA-1,0])   # along receiver a
    r01,s01 = dfind(PR[0,NB-1])   # along receiver b
    # receiver a-axis -> donor axis
    if r10!=r00 and s10==s00:
        ta = 1 if r10>r00 else -1; aAxis='a'
    elif s10!=s00 and r10==r00:
        ta = 2 if s10>s00 else -2; aAxis='b'
    else:
        raise RuntimeError(f"amb a-axis {bR}f{fR}->{bD}f{fD}: {(r00,s00,r10,s10)}")
    if r01!=r00 and s01==s00:
        tb = 1 if r01>r00 else -1
    elif s01!=s00 and r01==r00:
        tb = 2 if s01>s00 else -2
    else:
        raise RuntimeError(f"amb b-axis {bR}f{fR}->{bD}f{fD}")
    ndA,ndB = cell_dims_of_face(bD,fD)   # donor cell extents (a',b')
    # donor CELL coords at receiver cell (a0,b0)=(0,0): cell = fwd? node : node-1
    def cell0(node, forward, ncell): return node if forward else node-1
    # donor a'(dc[0]) and b'(dc[1]) at receiver (0,0)
    # ta tells which donor axis recv-a maps to; need donor node r00/s00 -> cell
    # dc index |ta|-1 gets recv-a contribution, |tb|-1 gets recv-b
    dc0 = [0,0]   # dc0[0]=donor a' cell, dc0[1]=donor b' cell, at receiver (a0,b0)=(0,0)
    dc0[abs(ta)-1] = cell0(r00 if abs(ta)==1 else s00, ta>0, ndA if abs(ta)==1 else ndB)
    dc0[abs(tb)-1] = cell0(r00 if abs(tb)==1 else s00, tb>0, ndA if abs(tb)==1 else ndB)
    # solver pairs da0 with axis |ta| and db0 with axis |tb| (dc[|ta|-1]=da0+..).
    da0 = dc0[abs(ta)-1]; db0 = dc0[abs(tb)-1]
    return ta,tb,da0+1,db0+1    # 1-based

lines = []
unresolved = []
for b in range(nb):
    ni,nj,nk = dims[b]
    lines.append(f"{b} kmin 0 0 0 0 wall")
    lines.append(f"{b} kmax 0 0 0 0 farfield")
    for fc in (0,1,2,3):
        fname = ["imin","imax","jmin","jmax"][fc]
        P = face_nodes(b,fc)
        if np.all(np.abs(P[...,2]) < 1e-6):
            lines.append(f"{b} {fname} 0 0 0 0 symmetry"); continue
        m = find_match(b,fc)
        if m is None:
            lines.append(f"{b} {fname} 0 0 0 0 farfield"); unresolved.append((b,fname)); continue
        bD,fD = m; dname=["imin","imax","jmin","jmax","kmin","kmax"][fD]
        ta,tb,da0,db0 = transform(b,fc,bD,fD)
        lines.append(f"{b} {fname} 0 0 0 0 match {bD} {dname} {ta} {tb} {da0} {db0}")

open((__import__("sys").argv[2]+".bc" if len(__import__("sys").argv)>2 else "m6.bc"),"w").write("\n".join(lines)+"\n")
print("wrote m6.bc  (%d lines)"%len(lines))
if unresolved: print("UNRESOLVED (set farfield):", unresolved)
ncell = sum((ni-1)*(nj-1)*(nk-1) for (ni,nj,nk) in dims)
print("total cells:", ncell)
