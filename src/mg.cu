#include "common.h"
#include "metrics.cuh"
#include <algorithm>

// =====================================================================
// Pseudo-time FAS multigrid for the (dual-time) pseudo-time iteration.
//
// The 4/rev rotor thrust ripple is unconverged LOW-FREQUENCY dual-time error:
// the single-grid red-black point smoother annihilates high-frequency error fast
// but low-frequency (thrust-scale) error extremely slowly. A coarse-grid correction
// (this file) removes the low-frequency content each subiteration, as KFLOW's FAS
// multigrid does — making the thrust smooth at practical subiteration counts.
//
// Design: every core operator (cons2prim/computeRHS/computeDt/implicitSweeps/updateQ/
// addDualSource) reads only s.blk + s.dev, so we temporarily SWAP a coarse level's
// blk/dev into s and reuse them verbatim. On coarse levels we use 1st-order recon
// (needs 1 ghost) with restricted-and-frozen ghosts, and restrict iblank so the
// smoother auto-skips hole/overset-receptor cells (overset frozen on coarse). No
// coarse BC/match/overset code is needed. mgLevels<=1 disables everything.
// =====================================================================

// ---- local copies of kernels defined in other TUs (no -rdc, can't launch cross-file) ----
__global__ void mgVolKernel(Blk B, const float* x, const float* y, const float* z, float* vol) {
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    float S[3], C[3], v = 0.f;
    faceI(B, x, y, z, i,     j, k, S, C); v -= S[0]*C[0] + S[1]*C[1] + S[2]*C[2];
    faceI(B, x, y, z, i + 1, j, k, S, C); v += S[0]*C[0] + S[1]*C[1] + S[2]*C[2];
    faceJ(B, x, y, z, i, j,     k, S, C); v -= S[0]*C[0] + S[1]*C[1] + S[2]*C[2];
    faceJ(B, x, y, z, i, j + 1, k, S, C); v += S[0]*C[0] + S[1]*C[1] + S[2]*C[2];
    faceK(B, x, y, z, i, j, k,     S, C); v -= S[0]*C[0] + S[1]*C[1] + S[2]*C[2];
    faceK(B, x, y, z, i, j, k + 1, S, C); v += S[0]*C[0] + S[1]*C[1] + S[2]*C[2];
    vol[B.coff + cidx(B, i, j, k)] = v / 3.f;
  }
}

static inline int coarsenStride(int n) { return (n % 2 == 0 && n / 2 >= 2) ? 2 : 1; }

// coarse node (I,J,K) sits on fine node (sx*I, sy*J, sz*K)
__global__ void mgSubsampleNodes(Blk C, int sx, int sy, int sz,
                                 const float* __restrict__ fx, const float* __restrict__ fy,
                                 const float* __restrict__ fz, long fnoff, int fniN, int fnjN,
                                 float* __restrict__ cx, float* __restrict__ cy, float* __restrict__ cz) {
  long n = (long)C.niN * C.njN * C.nkN;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int I = t % C.niN, J = (t / C.niN) % C.njN, K = t / ((long)C.niN * C.njN);
    long fi = ((long)(sz*K) * fnjN + (sy*J)) * fniN + (sx*I) + fnoff;
    long ci = ((long)K * C.njN + J) * C.niN + I + C.noff;
    cx[ci] = fx[fi]; cy[ci] = fy[fi]; cz[ci] = fz[fi];
  }
}

// Restrict fine -> coarse over interior + ONE ghost layer (enough for 1st-order coarse recon).
//   q,w: volume-weighted average (frozen reference qr = q)   |   r(->f slot): SUM (extensive)
//   qn,qn1: volume-weighted average   |   ib: hole if any child hole, else recv if any child recv
__global__ void mgRestrictK(Blk F, Blk C, int sx, int sy, int sz, int haveDual, int holeMax,
                            const float* __restrict__ fq, const float* __restrict__ fr,
                            const float* __restrict__ fqn, const float* __restrict__ fqn1,
                            const float* __restrict__ fvol, const char* __restrict__ fib,
                            const float* __restrict__ fwd,
                            float* __restrict__ cq, float* __restrict__ cqr, float* __restrict__ cf,
                            float* __restrict__ cqn, float* __restrict__ cqn1, char* __restrict__ cib,
                            float* __restrict__ cwd) {
  long n = (long)(C.ni+2) * (C.nj+2) * (C.nk+2);      // interior + 1 ghost each side
  long fo = (long)NV * F.coff, co = (long)NV * C.coff;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int I = (int)(t % (C.ni+2)) - 1, J = (int)((t / (C.ni+2)) % (C.nj+2)) - 1, K = (int)(t / ((long)(C.ni+2)*(C.nj+2))) - 1;
    float acc[NV], accN[NV], accN1[NV], rsum[NV], vsum = 0.f;
    #pragma unroll
    for (int v = 0; v < NV; v++) { acc[v]=0.f; accN[v]=0.f; accN1[v]=0.f; rsum[v]=0.f; }
    int anyHole = 0, anyRecv = 0, anyNonHole = 0;   // holeMax=0: freeze if any child hole/recv; =1: KFLOW max (active if any child active)
    float vsumAll = 0.f, wdAcc = 0.f; float accAll[NV];
    #pragma unroll
    for (int v = 0; v < NV; v++) accAll[v] = 0.f;
    for (int dk = 0; dk < sz; dk++) for (int dj = 0; dj < sy; dj++) for (int di = 0; di < sx; di++) {
      long fc = cidx(F, sx*I + di, sy*J + dj, sz*K + dk);
      float vv = fvol[F.coff + fc];
      char ibf = fib[F.coff + fc];
      if (ibf == IB_HOLE) anyHole = 1; else if (ibf == IB_RECV) anyRecv = 1;
      if (ibf != IB_HOLE) anyNonHole = 1;
      vsumAll += vv;
      wdAcc += vv * fwd[F.coff + fc];
      #pragma unroll
      for (int v = 0; v < NV; v++) accAll[v] += vv * fq[fo + (long)v*F.ncT + fc];
      // KFLOW mfcol1: HOLE children are EXCLUDED from both the solution average and the
      // residual sum (their q is stale, their r is garbage flux across cut cells). A mixed
      // coarse cell (max-agglomeration ACTIVE) must be built from its valid children only —
      // including holes poisons tau exactly where the hole boundary is staircase-jagged (45°).
      if (ibf == IB_HOLE) continue;
      vsum += vv;
      #pragma unroll
      for (int v = 0; v < NV; v++) {
        acc[v]  += vv * fq[fo + (long)v*F.ncT + fc];
        rsum[v] +=      fr[fo + (long)v*F.ncT + fc];
        if (haveDual) { accN[v]  += vv * fqn[fo + (long)v*F.ncT + fc];
                        accN1[v] += vv * fqn1[fo + (long)v*F.ncT + fc]; }
      }
    }
    // all-hole coarse cell: fall back to the plain all-children average (finite, frozen anyway)
    if (vsum <= 1e-30f && vsumAll > 1e-30f) {
      float ia = 1.f/vsumAll;
      #pragma unroll
      for (int v = 0; v < NV; v++) { acc[v] = accAll[v]*ia; accN[v] = acc[v]; accN1[v] = acc[v]; }
      vsum = 1.f;   // acc already normalized
    }
    float iv = (vsum > 1e-30f) ? 1.f/vsum : 0.f;
    long cc = cidx(C, I, J, K);
    cwd[C.coff + cc] = (vsumAll > 1e-30f) ? wdAcc/vsumAll : 3.4e38f;   // wall distance: plain average (coarse SA source)
    int interior = (I>=0 && I<C.ni && J>=0 && J<C.nj && K>=0 && K<C.nk);
    #pragma unroll
    for (int v = 0; v < NV; v++) {
      float qv = acc[v]*iv;
      cq[co + (long)v*C.ncT + cc]  = qv;
      cqr[co + (long)v*C.ncT + cc] = qv;                 // frozen reference I_h^H Q_h
      if (interior) cf[co + (long)v*C.ncT + cc] = rsum[v];   // restricted fine residual (into f slot)
      if (haveDual) { cqn[co + (long)v*C.ncT + cc]  = accN[v]*iv;
                      cqn1[co + (long)v*C.ncT + cc] = accN1[v]*iv; }
    }
    cib[C.coff + cc] = holeMax ? (anyNonHole ? IB_ACTIVE : IB_HOLE)
                               : (anyHole ? IB_HOLE : (anyRecv ? IB_RECV : IB_ACTIVE));
  }
}

// interface buffer: a coarse ACTIVE cell touching any non-active (hole/receptor) neighbor is
// marked IB_RECV so the smoother skips it (correction stays 0 there). Dilating the non-active
// region keeps the unstable overset-interface coarse flux out of the correction while leaving
// the interior correction at full strength. Reads snapshot ibsrc, writes ibdst.
__global__ void mgDilateMaskK(Blk C, const char* __restrict__ ibsrc, char* __restrict__ ibdst) {
  long n = (long)C.ni * C.nj * C.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % C.ni, j = (t / C.ni) % C.nj, k = t / ((long)C.ni * C.nj);
    long cc = C.coff + cidx(C, i, j, k);
    char me = ibsrc[cc];
    if (me != IB_ACTIVE) { ibdst[cc] = me; continue; }
    int bad = ibsrc[C.coff+cidx(C,i-1,j,k)]!=IB_ACTIVE || ibsrc[C.coff+cidx(C,i+1,j,k)]!=IB_ACTIVE
           || ibsrc[C.coff+cidx(C,i,j-1,k)]!=IB_ACTIVE || ibsrc[C.coff+cidx(C,i,j+1,k)]!=IB_ACTIVE
           || ibsrc[C.coff+cidx(C,i,j,k-1)]!=IB_ACTIVE || ibsrc[C.coff+cidx(C,i,j,k+1)]!=IB_ACTIVE;
    ibdst[cc] = bad ? IB_RECV : IB_ACTIVE;
  }
}

// ---- tau diagnostics: is the FAS forcing signal or FP32 cancellation noise? ----
// Called with r = R_c(qr) and f = I·R_h (before mgTauK overwrites f). Accumulates, split
// into fringe-adjacent vs interior coarse cells: Σ|tau|², Σ|R_c|², count, and Σ(pA)² — the
// characteristic face-flux magnitude whose FP32 rounding (ε≈6e-8·pA per op) sets the noise
// floor of both residuals and hence of tau. red[8]: [0]tau²F [1]R²F [2]nF [3]tau²I [4]R²I
// [5]nI [6]pA²all [7]unused.
__global__ void mgTauDiagK(Blk C, const float* __restrict__ r, const float* __restrict__ f,
                           const float* __restrict__ q, const float* __restrict__ vol,
                           const char* __restrict__ ib, double* __restrict__ red) {
  long n = (long)C.ni * C.nj * C.nk, co = (long)NV * C.coff;
  long s1=1, s2=C.nit, s3=(long)C.nit*C.njt;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % C.ni, j = (t / C.ni) % C.nj, k = t / ((long)C.ni * C.nj);
    long cc = cidx(C, i, j, k), ca = C.coff + cc;
    if (ib[ca] != IB_ACTIVE) continue;
    int fr = ib[ca-s1]!=IB_ACTIVE || ib[ca+s1]!=IB_ACTIVE || ib[ca-s2]!=IB_ACTIVE
          || ib[ca+s2]!=IB_ACTIVE || ib[ca-s3]!=IB_ACTIVE || ib[ca+s3]!=IB_ACTIVE;
    double t2=0, r2=0;
    #pragma unroll
    for (int v=0; v<5; v++) { double rv=r[co+(long)v*C.ncT+cc], fv=f[co+(long)v*C.ncT+cc];
      double tv=rv-fv; t2+=tv*tv; r2+=rv*rv; }
    // p from conserved q; face area scale ~ vol^(2/3); 6 faces
    float rho=fmaxf(q[co+cc],1e-8f);
    float ke=0.5f*(q[co+C.ncT+cc]*q[co+C.ncT+cc]+q[co+2*C.ncT+cc]*q[co+2*C.ncT+cc]+q[co+3*C.ncT+cc]*q[co+3*C.ncT+cc])/rho;
    float p=fmaxf(GM1*(q[co+4*C.ncT+cc]-ke),1e-8f);
    double pA = (double)p * 6.0 * pow((double)fmaxf(vol[ca],1e-30f), 2.0/3.0);
    if (fr) { atomicAdd(&red[0], t2); atomicAdd(&red[1], r2); atomicAdd(&red[2], 1.0); }
    else    { atomicAdd(&red[3], t2); atomicAdd(&red[4], r2); atomicAdd(&red[5], 1.0); }
    atomicAdd(&red[6], pA*pA);
  }
}

// ---- correction diagnostics: does the coarse SOLVE run away locally? ----
// After the coarse smooths (before prolongation) accumulate rms and max of the relative
// correction |q_c - qr| / (|qr|+eps) over the 5 mean-flow vars, plus the argmax location.
__global__ void mgCorrDiagK(Blk C, int blkId, const float* __restrict__ q, const float* __restrict__ qr,
                            const char* __restrict__ ib, double* __restrict__ red, int* __restrict__ loc) {
  long n = (long)C.ni * C.nj * C.nk, co = (long)NV * C.coff;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % C.ni, j = (t / C.ni) % C.nj, k = t / ((long)C.ni * C.nj);
    long cc = cidx(C, i, j, k);
    if (ib[C.coff + cc] != IB_ACTIVE) continue;
    float m = 0.f;
    #pragma unroll
    for (int v=0; v<5; v++) { float qv=q[co+(long)v*C.ncT+cc], rv=qr[co+(long)v*C.ncT+cc];
      float rel = fabsf(qv-rv)/(fabsf(rv)+1e-6f); m = fmaxf(m, rel); }
    atomicAdd(&red[0], (double)m*m); atomicAdd(&red[1], 1.0);
    int mb = __float_as_int(m);                       // positive floats compare as ints
    int old = atomicMax((int*)&loc[0], mb);
    if (mb > old) { loc[1]=blkId; loc[2]=i; loc[3]=j; loc[4]=k; }   // racy but fine for diagnosis
  }
}

// f <- r - f   (turn "R_c(qr) in r, restricted-fine-R in f" into the FAS forcing tau = R_c(qr) - I R_h)
__global__ void mgTauK(Blk C, float* __restrict__ f, const float* __restrict__ r) {
  long n = (long)C.ni * C.nj * C.nk, co = (long)NV * C.coff;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int I = t % C.ni, J = (t / C.ni) % C.nj, K = t / ((long)C.ni * C.nj);
    long cc = cidx(C, I, J, K);
    #pragma unroll
    for (int v = 0; v < NV; v++) { long o = co + (long)v*C.ncT + cc; f[o] = r[o] - f[o]; }
  }
}

// r <- r - f   (apply FAS forcing before the implicit solve on the coarse level)
__global__ void mgAddTauK(Blk C, float* __restrict__ r, const float* __restrict__ f) {
  long n = (long)C.ni * C.nj * C.nk, co = (long)NV * C.coff;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int I = t % C.ni, J = (t / C.ni) % C.nj, K = t / ((long)C.ni * C.nj);
    long cc = cidx(C, I, J, K);
    #pragma unroll
    for (int v = 0; v < NV; v++) { long o = co + (long)v*C.ncT + cc; r[o] -= f[o]; }
  }
}

// KFLOW-style hole-aware TRILINEAR prolongation (Multirefine.f90 mfintp): each fine cell gets a
// 0.75/0.25 directional blend of its parent coarse cell and the neighbour toward its half of the
// cell, tensor-product over the 3 dirs; hole coarse corners are dropped and weights renormalized
// (collapses to parent injection when neighbours are holes). No under-relaxation, no clamp (relax=1).
__global__ void mgProlongK(Blk F, Blk C, int sx, int sy, int sz, float relax, int fbuf,
                           const float* __restrict__ cq, const float* __restrict__ cqr,
                           const char* __restrict__ cib, const char* __restrict__ fib,
                           float* __restrict__ fq) {
  long n = (long)F.ni * F.nj * F.nk;
  long fo = (long)NV * F.coff, co = (long)NV * C.coff;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % F.ni, j = (t / F.ni) % F.nj, k = t / ((long)F.ni * F.nj);
    long fc = cidx(F, i, j, k);
    if (fib[F.coff + fc] != IB_ACTIVE) continue;         // don't correct hole/receptor cells
    // NOTE: no fine-side fringe zeroing here (that broad band-aid killed corrections over all
    // IHC fringes). The wedge is handled purely by the COARSE mask dilation (mgDilateMaskK,
    // driven by mg_buffer): coarse cells straddling the jagged overset interface are frozen,
    // so their correction (q_c - qr = 0) prolongs as 0 there while the interior is unaffected.
    (void)fbuf;
    // per-direction parent/neighbour coarse index and 0.75/0.25 weights (1/0 if dir not coarsened)
    int Ip=i/sx, Jp=j/sy, Kp=k/sz;
    int In = (sx==2) ? ((i&1)?Ip+1:Ip-1) : Ip;
    int Jn = (sy==2) ? ((j&1)?Jp+1:Jp-1) : Jp;
    int Kn = (sz==2) ? ((k&1)?Kp+1:Kp-1) : Kp;
    float wxp=(sx==2)?0.75f:1.f, wxn=(sx==2)?0.25f:0.f;
    float wyp=(sy==2)?0.75f:1.f, wyn=(sy==2)?0.25f:0.f;
    float wzp=(sz==2)?0.75f:1.f, wzn=(sz==2)?0.25f:0.f;
    int cxs[2]={Ip,In}, cys[2]={Jp,Jn}, czs[2]={Kp,Kn};
    float wxs[2]={wxp,wxn}, wys[2]={wyp,wyn}, wzs[2]={wzp,wzn};
    float acc[NV]; float wsum=0.f;
    #pragma unroll
    for (int v=0; v<NV; v++) acc[v]=0.f;
    for (int bz=0; bz<2; bz++) for (int by=0; by<2; by++) for (int bx=0; bx<2; bx++) {
      float w = wxs[bx]*wys[by]*wzs[bz];
      if (w == 0.f) continue;
      int CI=cxs[bx], CJ=cys[by], CK=czs[bz];
      long cc = cidx(C, CI, CJ, CK);
      if (cib[C.coff + cc] != IB_ACTIVE) continue;       // drop hole/frozen corners, renormalize
      wsum += w;
      // KFLOW (Multirefine.f90): the coarse correction is ZEROED on every block-boundary cell
      // plane before interpolation — the coarse solve is least accurate there (coarse BC/match
      // approximations), so no correction is injected at block faces. Weight kept (contribution 0).
      if (CI<1 || CI>C.ni-2 || CJ<1 || CJ>C.nj-2 || CK<1 || CK>C.nk-2) continue;
      #pragma unroll
      for (int v=0; v<NV; v++) acc[v] += w * (cq[co+(long)v*C.ncT+cc] - cqr[co+(long)v*C.ncT+cc]);
    }
    if (wsum > 1e-6f) {
      float iw = relax / wsum;
      #pragma unroll
      for (int v=0; v<5; v++) fq[fo+(long)v*F.ncT+fc] += acc[v]*iw;   // mean flow: full correction (KFLOW)
      // turbulence: KFLOW mfintt clamps the transferred correction to 0.5*|q| — an unclamped
      // nut correction can go negative -> negative eddy viscosity -> anti-diffusion blowup
      // (tip-vortex cells, mgProbe-localized). Result stays >= 0.5*q >= 0.
      long r5 = fo + 5L*F.ncT + fc;
      float c5 = acc[5]*iw, l5 = 0.5f*fabsf(fq[r5]);
      fq[r5] += fminf(l5, fmaxf(-l5, c5));
    }
  }
}

// ---------------------------------------------------------------- build
static Blk coarsenBlk(const Blk& F, int sx, int sy, int sz) {
  Blk C = F;
  C.ni = F.ni / sx; C.nj = F.nj / sy; C.nk = F.nk / sz;
  C.nit = C.ni + 2*NG; C.njt = C.nj + 2*NG; C.nkt = C.nk + 2*NG;
  C.ncT = (long)C.nit * C.njt * C.nkt;
  C.niN = C.ni + 1; C.njN = C.nj + 1; C.nkN = C.nk + 1;
  return C;
}

static void mgAllocDev(DevMem& D, bool haveDual, bool haveSA, bool haveShk, bool haveLine) {
  auto A = [](float** p, long n){ CUCHK(cudaMalloc(p, n*4)); CUCHK(cudaMemset(*p, 0, n*4)); };
  A(&D.x, D.totN); A(&D.y, D.totN); A(&D.z, D.totN);
  A(&D.q, NV*D.totC); A(&D.w, NV*D.totC); A(&D.r, NV*D.totC); A(&D.dq, NV*D.totC);
  A(&D.f, NV*D.totC); A(&D.qr, NV*D.totC);
  if (haveLine) { A(&D.triLo, D.totC); A(&D.triDi, D.totC); A(&D.triUp, D.totC); A(&D.rhsS, NV*D.totC); A(&D.dadiCp, NV*D.totC); }
  if (haveDual) { A(&D.qn, NV*D.totC); A(&D.qn1, NV*D.totC); }
  A(&D.vol, D.totC); A(&D.wd, D.totC); A(&D.dtl, D.totC); A(&D.diag, D.totC);
  A(&D.dsa, D.totC); A(&D.mut, D.totC);
  if (haveShk) A(&D.shk, D.totC);
  if (haveSA) { std::vector<float> one(D.totC, 1.f); CUCHK(cudaMalloc(&D.beta, D.totC*4));
                CUCHK(cudaMemcpy(D.beta, one.data(), D.totC*4, cudaMemcpyHostToDevice)); }
  CUCHK(cudaMalloc(&D.ib, D.totC)); CUCHK(cudaMemset(D.ib, IB_ACTIVE, D.totC));
  CUCHK(cudaMalloc(&D.ib2, D.totC));
  CUCHK(cudaMalloc(&D.red, 8*sizeof(double))); CUCHK(cudaMalloc(&D.redf, 4*sizeof(float)));
}

// scale a finer level's patches to the coarse level. Matched dims have equal cell counts on
// both sides, so the size-based coarsenStride halves them consistently -> interfaces stay aligned.
static std::vector<Patch> buildCoarsePatches(const std::vector<Patch>& fine,
                                             const std::vector<Blk>& fblk, const std::vector<int>& pev) {
  auto strd = [&](int b){ int p=pev[b]; return std::array<int,3>{ (p&1)?2:1, (p&2)?2:1, (p&4)?2:1 }; };
  // tangential (a,b) dim indices for a face normal-dir d (cyclic): d->(a,b)
  auto tang = [](int d, int& ad, int& bd){ if(d==0){ad=1;bd=2;} else if(d==1){ad=2;bd=0;} else {ad=0;bd=1;} };
  std::vector<Patch> out;
  for (const Patch& P : fine) {
    Patch C = P;
    auto sA = strd(P.blk); int dirA = P.face/2, aA, bA; tang(dirA, aA, bA);
    int sa = sA[aA], sb = sA[bA];
    C.a0 = P.a0/sa; C.a1 = (P.a1+1)/sa - 1;
    C.b0 = P.b0/sb; C.b1 = (P.b1+1)/sb - 1;
    if (P.type == BC_MATCH) {
      auto sD = strd(P.donorBlk); int dirD = P.donorFace/2, aD, bD; tang(dirD, aD, bD);
      int tstr[2] = { sD[aD], sD[bD] };                // donor tangential-axis strides (dc[0],dc[1])
      C.da0 = P.da0 / tstr[abs(P.ta)-1];
      C.db0 = P.db0 / tstr[abs(P.tb)-1];
    }
    out.push_back(C);
  }
  return out;
}

void mgBuild(Sim& s) {
  if (s.cfg.mgLevels <= 1) return;
  if (s.cfg.amr) { fprintf(stderr, "mg: not supported with AMR yet, disabling\n"); s.cfg.mgLevels = 1; return; }
  bool haveDual = s.cfg.unsteady && s.cfg.implicitOn;
  bool haveSA = (isSAfam(s.cfg.turb) || s.cfg.adjoint || s.cfg.fiml || !s.cfg.betaFile.empty());
  bool haveShk = s.cfg.shockSensor >= 2;
  int nblk = (int)s.blk.size();
  s.mg.clear();
  for (int lvl = 1; lvl < s.cfg.mgLevels; lvl++) {
    const std::vector<Blk>& fine = (lvl == 1) ? s.blk : s.mg[lvl-2].blk;
    MgLevel M; M.blk.resize(nblk); M.parentEven.resize(nblk, 0);
    std::vector<long> coff(s.ndev, 0), noff(s.ndev, 0);
    int anyCoarsened = 0;
    for (int b = 0; b < nblk; b++) {
      const Blk& F = fine[b];
      int sx = coarsenStride(F.ni), sy = coarsenStride(F.nj), sz = coarsenStride(F.nk);
      if (sx*sy*sz > 1) anyCoarsened = 1;
      Blk C = coarsenBlk(F, sx, sy, sz);
      C.coff = coff[C.dev]; C.noff = noff[C.dev];
      coff[C.dev] += C.ncT; noff[C.dev] += (long)C.niN * C.njN * C.nkN;
      M.blk[b] = C;
      M.parentEven[b] = (sx==2?1:0) | (sy==2?2:0) | (sz==2?4:0);
    }
    if (!anyCoarsened) { printf("mg: level %d cannot coarsen further, stopping at %d levels\n", lvl, lvl); break; }
    M.dev.resize(s.ndev);
    for (int d = 0; d < s.ndev; d++) { M.dev[d].totC = coff[d]; M.dev[d].totN = noff[d]; }
    for (int d = 0; d < s.ndev; d++) { CUCHK(cudaSetDevice(d)); mgAllocDev(M.dev[d], haveDual, haveSA, haveShk, s.cfg.implicitLine != 0); }
    for (int b = 0; b < nblk; b++) {
      const Blk& F = fine[b]; const Blk& C = M.blk[b];
      int sx = (M.parentEven[b]&1)?2:1, sy = (M.parentEven[b]&2)?2:1, sz = (M.parentEven[b]&4)?2:1;
      CUCHK(cudaSetDevice(C.dev));
      const float *fx, *fy, *fz;
      if (lvl == 1) { DevMem& FD = s.dev[C.dev]; fx=FD.x; fy=FD.y; fz=FD.z; }
      else          { DevMem& FD = s.mg[lvl-2].dev[C.dev]; fx=FD.x; fy=FD.y; fz=FD.z; }
      DevMem& CD = M.dev[C.dev];
      long nn = (long)C.niN * C.njN * C.nkN;
      mgSubsampleNodes<<<(int)std::min((nn+255)/256,(long)65535), 256>>>(C, sx, sy, sz, fx, fy, fz, F.noff, F.niN, F.njN, CD.x, CD.y, CD.z);
      long nc = (long)C.ni * C.nj * C.nk;
      mgVolKernel<<<(int)std::min((nc+255)/256,(long)65535), 256>>>(C, CD.x, CD.y, CD.z, CD.vol);
    }
    // coarse patches (scaled) + coarse same-device match lists (via buildMatch on a coarse view)
    const std::vector<Patch>& finePatch = (lvl == 1) ? s.patch : s.mg[lvl-2].patch;
    M.patch = buildCoarsePatches(finePatch, fine, M.parentEven);
    // ---- coarse-match consistency check: coarsen(fine donor) must equal coarse-transform donor.
    // KFLOW meshes guarantee 2:1-aligned interfaces (preprocessor-built per-level BC tables);
    // arbitrary meshes may have odd da0/a0 or subrange offsets -> half-cell-shifted coarse donors
    // that poison every coarse relaxation at block seams. Detect and report.
    {
      auto ijkOfFace = [](int face, int m, int a, int b, int out[3]) {
        int dir = face/2;
        if (dir==0){ out[0]=m; out[1]=a; out[2]=b; }
        else if (dir==1){ out[0]=b; out[1]=m; out[2]=a; }
        else { out[0]=a; out[1]=b; out[2]=m; }
      };
      long mm=0, tot=0; int badPatch=0;
      for (size_t pi=0; pi<finePatch.size(); pi++) {
        const Patch& P = finePatch[pi];
        if (P.type != BC_MATCH) continue;
        const Patch& C = M.patch[pi];
        const Blk& FD = fine[P.donorBlk];
        int pe = M.parentEven[P.donorBlk];
        int sD[3] = { (pe&1)?2:1, (pe&2)?2:1, (pe&4)?2:1 };
        int peA = M.parentEven[P.blk];
        int sA3[3] = { (peA&1)?2:1, (peA&2)?2:1, (peA&4)?2:1 };
        int dirA = P.face/2, aA, bA;
        if (dirA==0){aA=1;bA=2;} else if (dirA==1){aA=2;bA=0;} else {aA=0;bA=1;}
        int sa = sA3[aA], sb = sA3[bA];
        int dirD = P.donorFace/2, dside = P.donorFace%2;
        int nmD = (dirD==0)?FD.ni:(dirD==1)?FD.nj:FD.nk;
        const Blk& CD = M.blk[P.donorBlk];
        int nmDC = (dirD==0)?CD.ni:(dirD==1)?CD.nj:CD.nk;
        long pm=0;
        for (int b=P.b0; b<=P.b1; b++) for (int a=P.a0; a<=P.a1; a++) {
          int ah=a-P.a0, bh=b-P.b0, dc[2];
          dc[abs(P.ta)-1] = P.da0 + ((P.ta>0)? ah : -ah);
          dc[abs(P.tb)-1] = P.db0 + ((P.tb>0)? bh : -bh);
          int md = dside ? (nmD-1) : 0;                 // fine donor layer for g=1
          int fi[3]; ijkOfFace(P.donorFace, md, dc[0], dc[1], fi);
          int ci_expect[3] = { fi[0]/sD[0], fi[1]/sD[1], fi[2]/sD[2] };
          int aC=a/sa, bC=b/sb, ahC=aC-C.a0, bhC=bC-C.b0, dcC[2];
          dcC[abs(P.ta)-1] = C.da0 + ((P.ta>0)? ahC : -ahC);
          dcC[abs(P.tb)-1] = C.db0 + ((P.tb>0)? bhC : -bhC);
          int mdC = dside ? (nmDC-1) : 0;
          int ci_have[3]; ijkOfFace(P.donorFace, mdC, dcC[0], dcC[1], ci_have);
          tot++;
          if (ci_expect[0]!=ci_have[0] || ci_expect[1]!=ci_have[1] || ci_expect[2]!=ci_have[2]) { mm++; pm++; }
        }
        if (pm) badPatch++;
      }
      printf("mg: level %d coarse-match check: %ld / %ld ghost cells MISMATCHED (%d patches affected)\n",
             lvl, mm, tot, badPatch);
    }
    { std::swap(s.blk, M.blk); std::swap(s.patch, M.patch);
      auto svM = s.mSame; auto svN = s.mSameN; auto svX = s.mX;
      s.mSame.clear(); s.mSameN.clear(); s.mX.clear();
      buildMatch(s);                                   // fills s.mSame for the coarse blocks
      M.mSame = s.mSame; M.mSameN = s.mSameN;           // capture coarse match (device pointers)
      s.mSame = svM; s.mSameN = svN; s.mX = svX;        // restore fine lists
      std::swap(s.blk, M.blk); std::swap(s.patch, M.patch);
    }
    s.mg.push_back(std::move(M));
    long tc = 0; for (int d = 0; d < s.ndev; d++) tc += s.mg.back().dev[d].totC;
    printf("mg: level %d built (%ld coarse padded cells)\n", lvl, tc);
  }
  syncAll(s);
}

// divergence localization: print the worst mean-flow-residual ACTIVE fine cells with their
// block, indices, position, and the iblank of the cell + 6 neighbors (H=hole A=active R=recv).
void mgProbe(Sim& s) {
  DevMem& D = s.dev[0];
  std::vector<float> hr((long)NV*D.totC), hv(D.totC), hx(D.totN), hy(D.totN), hz(D.totN);
  std::vector<char> hib(D.totC);
  CUCHK(cudaMemcpy(hr.data(), D.r, hr.size()*4, cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(hv.data(), D.vol, hv.size()*4, cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(hx.data(), D.x, hx.size()*4, cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(hy.data(), D.y, hy.size()*4, cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(hz.data(), D.z, hz.size()*4, cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(hib.data(), D.ib, hib.size(), cudaMemcpyDeviceToHost));
  struct W { double r; int b,i,j,k; };
  std::vector<W> all;
  for (int b = 0; b < (int)s.blk.size(); b++) {
    const Blk& B = s.blk[b]; if (B.dev != 0) continue;
    long o = (long)NV*B.coff;
    for (int k=0;k<B.nk;k++) for (int j=0;j<B.nj;j++) for (int i=0;i<B.ni;i++) {
      long c = cidx(B,i,j,k);
      if (hib[B.coff+c] != IB_ACTIVE) continue;
      float vol = fmaxf(hv[B.coff+c],1e-30f);
      double rr=0; for (int v=0;v<5;v++){ double e=hr[o+(long)v*B.ncT+c]/vol; rr+=e*e; }
      rr = sqrt(rr/5.0);
      if (rr > 1e3) all.push_back({rr,b,i,j,k});
    }
  }
  std::sort(all.begin(), all.end(), [](const W&a,const W&b){return a.r>b.r;});
  printf("=== mgProbe: %zu active cells with |R|/vol > 1e3; top 15: ===\n", all.size());
  auto ibc = [](char v){ return v==IB_HOLE?'H':(v==IB_RECV?'R':'A'); };
  for (int n=0;n<15 && n<(int)all.size();n++) {
    const W& ww = all[n]; const Blk& B = s.blk[ww.b];
    long c = cidx(B,ww.i,ww.j,ww.k);
    float cx=0,cy=0,cz=0;
    for(int dk=0;dk<2;dk++)for(int dj=0;dj<2;dj++)for(int di=0;di<2;di++){
      long nn=B.noff+nidx(B,ww.i+di,ww.j+dj,ww.k+dk); cx+=hx[nn]; cy+=hy[nn]; cz+=hz[nn]; }
    long sj=B.nit, sk=(long)B.nit*B.njt;
    printf("  #%2d blk%d (%3d,%3d,%3d) xyz=(%+.3f,%+.3f,%+.3f) |R|/V=%.2e ib=%c nb[im,ip,jm,jp,km,kp]=%c%c%c%c%c%c\n",
           n, ww.b, ww.i,ww.j,ww.k, cx*0.125f,cy*0.125f,cz*0.125f, ww.r, ibc(hib[B.coff+c]),
           ibc(hib[B.coff+c-1]),ibc(hib[B.coff+c+1]),ibc(hib[B.coff+c-sj]),ibc(hib[B.coff+c+sj]),
           ibc(hib[B.coff+c-sk]),ibc(hib[B.coff+c+sk]));
  }
  // 3D iblank stencil around the WORST cell: k-slices, each an i(rows) x j(cols) map of A/R/H.
  // Reveals the wedge shape (active slivers boxed by receivers) directly.
  if (!all.empty()) {
    const W& w0 = all[0]; const Blk& B = s.blk[w0.b];
    int R = 6;   // half-window
    printf("=== iblank stencil around worst cell blk%d (%d,%d,%d) [rows=i, cols=j; A=active R=recv H=hole .=oob] ===\n",
           w0.b, w0.i, w0.j, w0.k);
    for (int k = w0.k-2; k <= w0.k+2; k++) {
      if (k < -NG || k >= B.nk+NG) continue;
      printf("  k=%d:\n", k);
      for (int i = w0.i-R; i <= w0.i+R; i++) {
        printf("   i=%3d ", i);
        for (int j = w0.j-R; j <= w0.j+R; j++) {
          if (i<-NG||i>=B.ni+NG||j<-NG||j>=B.nj+NG){ printf("."); continue; }
          char c = hib[B.coff + cidx(B,i,j,k)];
          char ch = ibc(c);
          if (i==w0.i && j==w0.j && k==w0.k) ch = (c==IB_ACTIVE?'@':ch);  // mark worst cell
          printf("%c", ch);
        }
        printf("\n");
      }
    }
  }
  fflush(stdout);
}

// Re-subsample the coarse-level nodes of MOVING blocks from the (already moved) finer level.
// moveMesh rotates only the fine grid; without this the coarse blade geometry stays at the
// build-time azimuth — by 45-50 deg the coarse operator computes residuals/wall BCs with
// rotated-away normals and the coarse solve runs away at the blade walls (the relax=1 blowup).
// Rigid rotation preserves cell volumes, so only nodes need updating.
void mgMoveNodes(Sim& s) {
  if (s.cfg.mgLevels <= 1 || s.mg.empty()) return;
  for (int lvl = 0; lvl < (int)s.mg.size(); lvl++) {
    MgLevel& M = s.mg[lvl];
    const std::vector<Blk>& fine = (lvl == 0) ? s.blk : s.mg[lvl-1].blk;
    for (int b = 0; b < (int)M.blk.size(); b++) {
      const Blk& F = fine[b]; const Blk& C = M.blk[b];
      if (!C.moving) continue;
      int sx=(M.parentEven[b]&1)?2:1, sy=(M.parentEven[b]&2)?2:1, sz=(M.parentEven[b]&4)?2:1;
      CUCHK(cudaSetDevice(C.dev));
      const float *fx, *fy, *fz;
      if (lvl == 0) { DevMem& FD = s.dev[C.dev]; fx=FD.x; fy=FD.y; fz=FD.z; }
      else          { DevMem& FD = s.mg[lvl-1].dev[C.dev]; fx=FD.x; fy=FD.y; fz=FD.z; }
      DevMem& CD = M.dev[C.dev];
      long nn = (long)C.niN * C.njN * C.nkN;
      mgSubsampleNodes<<<(int)std::min((nn+255)/256,(long)65535), 256>>>(C, sx, sy, sz, fx, fy, fz, F.noff, F.niN, F.njN, CD.x, CD.y, CD.z);
    }
  }
}

void mgFreeAll(Sim& s) {
  for (auto& M : s.mg) for (auto& D : M.dev) {
    cudaFree(D.x); cudaFree(D.y); cudaFree(D.z);
    cudaFree(D.q); cudaFree(D.w); cudaFree(D.r); cudaFree(D.dq);
    cudaFree(D.qn); cudaFree(D.qn1);
    cudaFree(D.vol); cudaFree(D.wd); cudaFree(D.dtl); cudaFree(D.diag); cudaFree(D.dsa); cudaFree(D.mut);
    cudaFree(D.shk); cudaFree(D.beta); cudaFree(D.ib); cudaFree(D.ib2); cudaFree(D.red); cudaFree(D.redf);
    cudaFree(D.triLo); cudaFree(D.triDi); cudaFree(D.triUp); cudaFree(D.rhsS);
  }
  for (auto& M : s.mg) for (auto* p : M.mSame) if (p) cudaFree(p);
  s.mg.clear();
}

// ---------------------------------------------------------------- V-cycle
// restrict the fine grid (currently in s.blk/s.dev, residual in s.dev.r) into level M
static void restrictToLevel(Sim& s, MgLevel& M, bool haveDual) {
  for (int b = 0; b < (int)s.blk.size(); b++) {
    const Blk& FB = s.blk[b]; const Blk& CB = M.blk[b];
    int sx=(M.parentEven[b]&1)?2:1, sy=(M.parentEven[b]&2)?2:1, sz=(M.parentEven[b]&4)?2:1;
    CUCHK(cudaSetDevice(CB.dev));
    DevMem& FD = s.dev[FB.dev]; DevMem& CD = M.dev[CB.dev];
    long n = (long)(CB.ni+2)*(CB.nj+2)*(CB.nk+2);
    mgRestrictK<<<(int)std::min((n+255)/256,(long)65535),256>>>(FB, CB, sx, sy, sz, haveDual?1:0, s.cfg.mgHoleMax,
        FD.q, FD.r, FD.qn, FD.qn1, FD.vol, FD.ib, FD.wd,
        CD.q, CD.qr, CD.f, CD.qn, CD.qn1, CD.ib, CD.wd);
  }
  // interface buffer: dilate the coarse non-active mask by mgBuffer layers (freeze cells near
  // the overset interface so the unstable hole-adjacent coarse flux does not enter the correction)
  for (int pass = 0; pass < s.cfg.mgBuffer; pass++)
    for (int b = 0; b < (int)s.blk.size(); b++) {
      const Blk& CB = M.blk[b]; CUCHK(cudaSetDevice(CB.dev)); DevMem& CD = M.dev[CB.dev];
      CUCHK(cudaMemcpy(CD.ib2, CD.ib, CD.totC, cudaMemcpyDeviceToDevice));
      long nc = (long)CB.ni*CB.nj*CB.nk;
      mgDilateMaskK<<<(int)std::min((nc+255)/256,(long)65535),256>>>(CB, CD.ib2, CD.ib);
    }
}

// swap a coarse level's blk/dev/patch/match in or out of s (its own inverse)
static void swapCoarse(Sim& s, MgLevel& M) {
  std::swap(s.blk, M.blk); std::swap(s.dev, M.dev); std::swap(s.patch, M.patch);
  std::swap(s.mSame, M.mSame); std::swap(s.mSameN, M.mSameN);
}

// one nonlinear smoothing step on the CURRENT s (coarse). applyForcing subtracts the
// FAS tau (stored in s.dev.f, since the coarse level is swapped into s.dev) from r.
// Coarse ghosts: physical BC + block-interface match every step (KFLOW InterBC); NO overset on coarse.
static void smoothStep(Sim& s, float cfl, float dualJ, int bdf2, float rdt, bool applyForcing) {
  cons2prim(s);
  applyBC(s); matchExchange(s);
  computeRHS(s);
  if (dualJ > 0.f) { if (bdf2) addDualSource(s, 1.5f, -2.0f, 0.5f, rdt); else addDualSource(s, 1.0f, -1.0f, 0.0f, rdt); }
  if (applyForcing)
    for (int b = 0; b < (int)s.blk.size(); b++) { const Blk& C = s.blk[b]; CUCHK(cudaSetDevice(C.dev));
      long n=(long)C.ni*C.nj*C.nk;
      mgAddTauK<<<(int)std::min((n+255)/256,(long)65535),256>>>(C, s.dev[C.dev].r, s.dev[C.dev].f); }
  computeDt(s, cfl, dualJ);
  implicitSweeps(s);
  updateQ(s);
}

// recursive V-cycle. lvl = index into s.mg (0 = first coarse). Called with s holding the
// FINER grid's blk/dev and its residual already in s.dev.r.
static void vcycle(Sim& s, int lvl, float cfl, float dualJ, int bdf2, float rdt, bool haveDual) {
  MgLevel& M = s.mg[lvl];
  restrictToLevel(s, M, haveDual);                        // fine -> coarse (state, residual->f, iblank)
  swapCoarse(s, M);                                       // s now = coarse (arrays/patch/match)
  // FAS tau: compute R_c(qr) (q==qr right after restriction) into r, then f = r - f
  cons2prim(s); applyBC(s); matchExchange(s); computeRHS(s);
  if (dualJ > 0.f) { if (bdf2) addDualSource(s,1.5f,-2.0f,0.5f,rdt); else addDualSource(s,1.0f,-1.0f,0.0f,rdt); }
  // tau diagnostics on the first coarse level, once per ~physical step (every 20th call)
  static long diagCnt = 0;
  bool doDiag = (lvl == 0) && (diagCnt++ % 20) == 0;
  if (doDiag) {
    CUCHK(cudaSetDevice(0)); CUCHK(cudaMemset(s.dev[0].red, 0, 8*sizeof(double)));
    for (int b=0;b<(int)s.blk.size();b++){ const Blk& C=s.blk[b]; CUCHK(cudaSetDevice(C.dev));
      long n=(long)C.ni*C.nj*C.nk;
      mgTauDiagK<<<(int)std::min((n+255)/256,(long)65535),256>>>(C, s.dev[C.dev].r, s.dev[C.dev].f,
                                                                 s.dev[C.dev].q, s.dev[C.dev].vol, s.dev[C.dev].ib, s.dev[C.dev].red); }
    double h[8]; CUCHK(cudaSetDevice(0)); CUCHK(cudaMemcpy(h, s.dev[0].red, 8*sizeof(double), cudaMemcpyDeviceToHost));
    double tF=sqrt(h[0]/fmax(h[2],1.0)), rF=sqrt(h[1]/fmax(h[2],1.0));
    double tI=sqrt(h[3]/fmax(h[5],1.0)), rI=sqrt(h[4]/fmax(h[5],1.0));
    double pA=sqrt(h[6]/fmax(h[2]+h[5],1.0)), noise=6e-8*pA;
    printf("  mgTau: fringe(n=%.0f) |tau|=%.3e |R|=%.3e t/R=%.2f t/noise=%.1f | interior(n=%.0f) |tau|=%.3e |R|=%.3e t/R=%.2f | noiseFloor=%.3e\n",
           h[2], tF, rF, tF/fmax(rF,1e-300), tF/fmax(noise,1e-300), h[5], tI, rI, tI/fmax(rI,1e-300), noise);
    fflush(stdout);
  }
  for (int b=0;b<(int)s.blk.size();b++){ const Blk& C=s.blk[b]; CUCHK(cudaSetDevice(C.dev));
    long n=(long)C.ni*C.nj*C.nk; mgTauK<<<(int)std::min((n+255)/256,(long)65535),256>>>(C, s.dev[C.dev].f, s.dev[C.dev].r); }
  for (int it=0; it<s.cfg.mgPre; it++) smoothStep(s, cfl, dualJ, bdf2, rdt, true);
  if (doDiag) {   // correction diagnostics: rms/max of |q_c - qr| after the smooths
    static int* dLoc = nullptr;
    CUCHK(cudaSetDevice(0));
    if (!dLoc) CUCHK(cudaMalloc(&dLoc, 5*sizeof(int)));
    CUCHK(cudaMemset(dLoc, 0, 5*sizeof(int)));
    CUCHK(cudaMemset(s.dev[0].red, 0, 8*sizeof(double)));
    for (int b=0;b<(int)s.blk.size();b++){ const Blk& C=s.blk[b]; CUCHK(cudaSetDevice(C.dev));
      long n=(long)C.ni*C.nj*C.nk;
      mgCorrDiagK<<<(int)std::min((n+255)/256,(long)65535),256>>>(C, b, s.dev[C.dev].q, s.dev[C.dev].qr, s.dev[C.dev].ib, s.dev[C.dev].red, dLoc); }
    double h[2]; int hl[5];
    CUCHK(cudaSetDevice(0));
    CUCHK(cudaMemcpy(h, s.dev[0].red, 2*sizeof(double), cudaMemcpyDeviceToHost));
    CUCHK(cudaMemcpy(hl, dLoc, 5*sizeof(int), cudaMemcpyDeviceToHost));
    float mx; memcpy(&mx, &hl[0], 4);
    printf("  mgCorr: rms(rel)=%.3e max(rel)=%.3e at coarse blk%d (%d,%d,%d)\n",
           sqrt(h[0]/fmax(h[1],1.0)), mx, hl[1], hl[2], hl[3], hl[4]);
    fflush(stdout);
  }
  if (lvl+1 < (int)s.mg.size()) {
    // KFLOW KFres: recompute THIS level's residual fresh (current q, incl. this level's forcing)
    // before restricting to the next coarser level — never restrict a stale pre-update residual.
    cons2prim(s); applyBC(s); matchExchange(s); computeRHS(s);
    if (dualJ > 0.f) { if (bdf2) addDualSource(s,1.5f,-2.0f,0.5f,rdt); else addDualSource(s,1.0f,-1.0f,0.0f,rdt); }
    for (int b=0;b<(int)s.blk.size();b++){ const Blk& C=s.blk[b]; CUCHK(cudaSetDevice(C.dev));
      long n=(long)C.ni*C.nj*C.nk; mgAddTauK<<<(int)std::min((n+255)/256,(long)65535),256>>>(C, s.dev[C.dev].r, s.dev[C.dev].f); }
    vcycle(s, lvl+1, cfl, dualJ, bdf2, rdt, haveDual);
  }
  // KFLOW sawtooth: smoothing on the way DOWN only; the up-leg just prolongs (no post-smooth)
  swapCoarse(s, M);                                       // s now = finer again
  for (int b=0;b<(int)s.blk.size();b++){ const Blk& FB=s.blk[b]; const Blk& CB=M.blk[b];
    int sx=(M.parentEven[b]&1)?2:1, sy=(M.parentEven[b]&2)?2:1, sz=(M.parentEven[b]&4)?2:1;
    CUCHK(cudaSetDevice(FB.dev));
    long n=(long)FB.ni*FB.nj*FB.nk;
    mgProlongK<<<(int)std::min((n+255)/256,(long)65535),256>>>(FB, CB, sx, sy, sz, s.cfg.mgRelax, s.cfg.mgBuffer,
        M.dev[CB.dev].q, M.dev[CB.dev].qr, M.dev[CB.dev].ib, s.dev[FB.dev].ib, s.dev[FB.dev].q); }
}

// one full V-cycle replacing implicitSweeps+updateQ in a subiteration.
// On entry s.dev.r holds the fine residual (main loop computed RHS+dual). We do:
// fine pre-smooth -> restrict -> coarse solve (recursive) -> prolong -> fine post-smooth.
void mgVCycle(Sim& s, float cfl, float dualJ, float rdt, int bdf2) {
  if (s.cfg.mgLevels <= 1 || s.mg.empty()) { implicitSweeps(s); updateQ(s); return; }
  bool haveDual = dualJ > 0.f;
  // fine pre-smooth (residual already in r from caller). Use coarse recon order on coarse only;
  // fine keeps full scheme. First fine smooth uses the residual we were handed.
  int savedOrder = s.cfg.order, savedLim = s.cfg.limiter; float savedC6 = s.cfg.central6;
  implicitSweeps(s); updateQ(s);
  // recompute fine residual before restriction (cons2prim -> overset -> BC -> match order)
  syncState(s); computeRHS(s);
  if (haveDual) { if (bdf2) addDualSource(s,1.5f,-2.0f,0.5f,rdt); else addDualSource(s,1.0f,-1.0f,0.0f,rdt); }
  // coarse levels: 1st-order recon (needs one ghost, matches restricted ghost band).
  // Turbulence runs UNCHANGED on coarse (KFLOW mgtvis-equivalent): nut is restricted with q and
  // wall distance is restricted in mgRestrictK, so the coarse near-wall system keeps its
  // turbulent damping — without it the coarse solve amplifies near-wall shear modes and the
  // full-strength (relax=1) correction blows up at k=3-5 blade cells (mgProbe-localized).
  s.cfg.order = 1; s.cfg.limiter = 0; s.cfg.central6 = 0.f;
  vcycle(s, 0, cfl, dualJ, bdf2, rdt, haveDual);
  s.cfg.order = savedOrder; s.cfg.limiter = savedLim; s.cfg.central6 = savedC6;
  // KFLOW sawtooth: no fine post-smooth. The prolonged correction is left for the next
  // subiteration's pre-smooth; the main loop's syncState refreshes ghosts.
}
