#include "common.h"
#include "metrics.cuh"
#include "thermo.cuh"
#include <algorithm>

void syncState(Sim& s);  // main.cu

// ALE: ugS = grid velocity . S (area-weighted); m is the relative mass flux
__device__ inline void eulerFlux(const float qc[NV], const float S[3], float ugS, Thermo th, float F[NV]) {
  float rho = fmaxf(qc[0], 1e-8f), ri = 1.f/rho;
  float m = qc[1]*S[0] + qc[2]*S[1] + qc[3]*S[2] - rho*ugS;
  float p = th_p(rho, qc[4] - 0.5f*ri*(qc[1]*qc[1] + qc[2]*qc[2] + qc[3]*qc[3]), th);
  F[0] = m;
  F[1] = m*qc[1]*ri + p*S[0];
  F[2] = m*qc[2]*ri + p*S[1];
  F[3] = m*qc[3]*ri + p*S[2];
  F[4] = (qc[4] + p)*m*ri + p*ugS;
  F[5] = qc[5]*m*ri;
}

// =============================================================== local dt + implicit diagonal
__global__ void dtKernel(Blk B, const Blk* __restrict__ bb, const float* __restrict__ w, const float* __restrict__ vol,
                         const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                         const char* __restrict__ ib, const float* __restrict__ mut,
                         float* __restrict__ dtl, float* __restrict__ diag,
                         float cfl, float omega, float dualJ, int viscOn, float muinf, float Sc, Thermo th,
                         float lesD4, int precond, float mfloor) {
  if (bb) B = bb[blockIdx.y];
  long o = (long)NV * B.coff;
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = cidx(B, i, j, k);
    if (ib[B.coff + c] != IB_ACTIVE) { dtl[B.coff + c] = 0.f; diag[B.coff + c] = 1.f; continue; }
    float V = fmaxf(vol[B.coff + c], 1e-30f);
    float rho = w[o + c], u = w[o + B.ncT + c], v = w[o + 2*B.ncT + c], ww2 = w[o + 3*B.ncT + c];
    float p = w[o + 4*B.ncT + c];
    float cs = sqrtf(th_a2(rho, p, th));
    float mue = 0.f;
    if (viscOn) {
      float mul = sutherland(GAM*p/rho, muinf, Sc);
      mue = mul/PRL + mut[B.coff + c]/PRT;
    }
    // low-Mach preconditioning: replace the stiff acoustic spectral radius |Un|+c by the
    // preconditioned ρ(Γ⁻¹A)=½[(1+β)|Un|+√((1-β)²Un²+4βc²)] (~O(velocity) at low Mach), so the
    // pseudo-time step dtl is no longer acoustic-CFL-limited. β=min(1,max(M²,mfloor²)). LHS-only.
    float beta = 1.f;
    if (precond) { float M2 = (u*u + v*v + ww2*ww2)/fmaxf(cs*cs, 1e-20f);
                   beta = fminf(1.f, fmaxf(M2, mfloor*mfloor)); }
    float lam = 0.f, S0[3], S1[3], C[3];
    for (int d = 0; d < 3; d++) {
      if (d == 0) { faceI(B, x, y, z, i, j, k, S0, C); faceI(B, x, y, z, i+1, j, k, S1, C); }
      else if (d == 1) { faceJ(B, x, y, z, i, j, k, S0, C); faceJ(B, x, y, z, i, j+1, k, S1, C); }
      else { faceK(B, x, y, z, i, j, k, S0, C); faceK(B, x, y, z, i, j, k+1, S1, C); }
      float Sx = 0.5f*(S0[0]+S1[0]), Sy = 0.5f*(S0[1]+S1[1]), Sz = 0.5f*(S0[2]+S1[2]);
      float a2 = Sx*Sx + Sy*Sy + Sz*Sz, am = sqrtf(a2);
      float ug[3] = {0.f, 0.f, 0.f};
      if (B.moving) gridVel(B, C, ug);
      float U = (u-ug[0])*Sx + (v-ug[1])*Sy + (ww2-ug[2])*Sz;   // contravariant velocity (area-weighted)
      float conv;
      if (precond) { float disc = sqrtf((1.f-beta)*(1.f-beta)*U*U + 4.f*beta*cs*cs*a2);
                     conv = 0.5f*((1.f+beta)*fabsf(U) + disc); }   // preconditioned acoustic spectral radius
      else conv = fabsf(U) + cs*am;
      lam += conv + 2.f*GAM*mue*a2/(rho*V);
    }
    float dt = cfl * V / lam;
    dtl[B.coff + c] = dt;
    // lam sums one (averaged) face per direction = 0.5 * sum over all 6 faces.
    // dualJ: BDF time-derivative jacobian (1.5/dt_phys for BDF2), 0 for steady.
    // lesD4: JST 4th-difference dissipation diagonal (δ⁴ has +6 on the center; 2 faces/dir).
    // The smoother must see this or it diverges on the (nearly dissipation-free) central flux.
    diag[B.coff + c] = V/dt + omega * lam + dualJ * V + 12.f * lesD4 * lam;
  }
}

void computeDt(Sim& s, float cfl, float dualJ) {
  computeMut(s);
  float Sc = 110.4f / s.cfg.tinf;
  int ns = s.staticBlks();
  for (int b = 0; b < ns; b++) {
    const Blk& B = s.blk[b];
    CUCHK(cudaSetDevice(B.dev));
    DevMem& D = s.dev[B.dev];
    long n = (long)B.ni * B.nj * B.nk;
    int nb = (int)std::min((n + 255) / 256, (long)65535);
    dtKernel<<<nb, 256>>>(B, nullptr, D.w, D.vol, D.x, D.y, D.z, D.ib, D.mut, D.dtl, D.diag,
                          cfl, s.cfg.omega, dualJ, s.cfg.viscous, s.muinf, Sc, s.thermo, s.cfg.lesD4,
                          s.cfg.precond, s.cfg.precondMfloor);
  }
  int nbr = s.brickBlks();
  if (nbr) {
    const Blk& B = s.blk[ns];
    DevMem& D = s.dev[0];
    long n = (long)B.ni * B.nj * B.nk;
    dim3 g((unsigned)std::min((n + 255) / 256, (long)65535), nbr);
    dtKernel<<<g, 256>>>(B, s.amr.dBricks, D.w, D.vol, D.x, D.y, D.z, D.ib, D.mut, D.dtl, D.diag,
                         cfl, s.cfg.omega, dualJ, s.cfg.viscous, s.muinf, Sc, s.thermo, s.cfg.lesD4,
                         s.cfg.precond, s.cfg.precondMfloor);
  }
}

// =============================================================== global minimum dt (explicit time-accurate)
__global__ void dtMinKernel(Blk B, const float* __restrict__ dtl, const char* __restrict__ ib,
                            float* redf) {
  long n = (long)B.ni * B.nj * B.nk;
  float m = 3.4e38f;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = cidx(B, i, j, k);
    if (ib[B.coff + c] == IB_ACTIVE) m = fminf(m, dtl[B.coff + c]);
  }
  __shared__ float sh[256];
  sh[threadIdx.x] = m; __syncthreads();
  for (int st = blockDim.x/2; st > 0; st >>= 1) {
    if (threadIdx.x < (unsigned)st) sh[threadIdx.x] = fminf(sh[threadIdx.x], sh[threadIdx.x+st]);
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicMin((int*)redf, __float_as_int(sh[0]));   // valid for positive floats
}

__global__ void setDtlKernel(Blk B, float* dtl, float v) {
  for (long c = blockIdx.x * (long)blockDim.x + threadIdx.x; c < B.ncT; c += (long)gridDim.x * blockDim.x)
    dtl[B.coff + c] = v;
}

float dtMin(Sim& s) {
  float big = 3.4e38f;
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    CUCHK(cudaMemcpy(s.dev[d].redf, &big, 4, cudaMemcpyHostToDevice));
  }
  for (auto& B : s.blk) {
    CUCHK(cudaSetDevice(B.dev));
    long n = (long)B.ni * B.nj * B.nk;
    int nb = (int)std::min((n + 255) / 256, (long)65535);
    dtMinKernel<<<nb, 256>>>(B, s.dev[B.dev].dtl, s.dev[B.dev].ib, s.dev[B.dev].redf);
  }
  syncAll(s);
  float g = big;
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    float h; CUCHK(cudaMemcpy(&h, s.dev[d].redf, 4, cudaMemcpyDeviceToHost));
    g = fminf(g, h);
  }
  return g;
}

// =============================================================== dual-time source: R += V*(c0*Q + c1*Qn + c2*Qn1)*rdt
__global__ void dualKernel(Blk B, const Blk* __restrict__ bb, const float* __restrict__ q, const float* __restrict__ qn,
                           const float* __restrict__ qn1, float* __restrict__ r,
                           const float* __restrict__ vol, const char* __restrict__ ib,
                           float c0, float c1, float c2, float rdt) {
  if (bb) B = bb[blockIdx.y];
  long o = (long)NV * B.coff;
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = cidx(B, i, j, k);
    if (ib[B.coff + c] != IB_ACTIVE) continue;
    float V = vol[B.coff + c];
    #pragma unroll
    for (int v = 0; v < NV; v++) {
      long a = o + v*B.ncT + c;
      r[a] += V * rdt * (c0*q[a] + c1*qn[a] + c2*qn1[a]);
    }
  }
}

void addDualSource(Sim& s, float c0, float c1, float c2, float rdt) {
  int ns = s.staticBlks();
  for (int b = 0; b < ns; b++) {
    const Blk& B = s.blk[b];
    CUCHK(cudaSetDevice(B.dev));
    DevMem& D = s.dev[B.dev];
    long n = (long)B.ni * B.nj * B.nk;
    int nb = (int)std::min((n + 255) / 256, (long)65535);
    dualKernel<<<nb, 256>>>(B, nullptr, D.q, D.qn, D.qn1, D.r, D.vol, D.ib, c0, c1, c2, rdt);
  }
  int nbr = s.brickBlks();
  if (nbr) {
    const Blk& B = s.blk[ns];
    DevMem& D = s.dev[0];
    long n = (long)B.ni * B.nj * B.nk;
    dim3 g((unsigned)std::min((n + 255) / 256, (long)65535), nbr);
    dualKernel<<<g, 256>>>(B, s.amr.dBricks, D.q, D.qn, D.qn1, D.r, D.vol, D.ib, c0, c1, c2, rdt);
  }
}

void shiftTimeLevels(Sim& s) {
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    std::swap(s.dev[d].qn, s.dev[d].qn1);
    CUCHK(cudaMemcpy(s.dev[d].qn, s.dev[d].q, (long)NV * s.dev[d].totC * 4, cudaMemcpyDeviceToDevice));
  }
}

// =============================================================== red-black point Gauss-Seidel
__global__ void rbKernel(Blk B, const Blk* __restrict__ bb, const float* __restrict__ w, const float* __restrict__ r,
                         float* __restrict__ dq, const float* __restrict__ diag, const float* __restrict__ dsa,
                         const float* __restrict__ vol, const char* __restrict__ ib,
                         const float* __restrict__ mut,
                         const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                         int color, int viscOn, float muinf, float Sc, Thermo th, int implOv) {
  if (bb) B = bb[blockIdx.y];
  long o = (long)NV * B.coff;
  long n = (long)B.ni * B.nj * B.nk;
  long sd[3] = {1, B.nit, (long)B.nit * B.njt};
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    if (((i + j + k) & 1) != color) continue;
    long c = cidx(B, i, j, k);
    if (ib[B.coff + c] != IB_ACTIVE) continue;
    float rhs[NV];
    #pragma unroll
    for (int v = 0; v < NV; v++) rhs[v] = -r[o + v*B.ncT + c];

    for (int d = 0; d < 3; d++) for (int pm = 0; pm < 2; pm++) {
      long cn = c + (pm ? sd[d] : -sd[d]);
      // implicit overset: include RECEIVER neighbors (their Δq carries the donor's increment via
      // oversetExchangeDq between sweeps → inter-grid coupling inside the linear solve). When
      // implOv off, or receiver Δq still 0, the face contributes exactly 0 (q1=qn → F1=F0).
      char ibn = ib[B.coff + cn];
      if (ibn == IB_HOLE || (!implOv && ibn != IB_ACTIVE)) continue;
      float S[3], C[3];
      if (d == 0) faceI(B, x, y, z, i + pm, j, k, S, C);
      else if (d == 1) faceJ(B, x, y, z, i, j + pm, k, S, C);
      else faceK(B, x, y, z, i, j, k + pm, S, C);
      float sg = pm ? 1.f : -1.f;
      S[0] *= sg; S[1] *= sg; S[2] *= sg;
      float ugS = 0.f;
      if (B.moving) {
        float ug[3];
        gridVel(B, C, ug);
        ugS = ug[0]*S[0] + ug[1]*S[1] + ug[2]*S[2];
      }

      float wn[NV], dn[NV], qn[NV];
      #pragma unroll
      for (int v = 0; v < NV; v++) { wn[v] = w[o + v*B.ncT + cn]; dn[v] = dq[o + v*B.ncT + cn]; }
      qn[0] = wn[0]; qn[1] = wn[0]*wn[1]; qn[2] = wn[0]*wn[2]; qn[3] = wn[0]*wn[3];
      qn[4] = th_E(wn[0], wn[4], 0.5f*wn[0]*(wn[1]*wn[1] + wn[2]*wn[2] + wn[3]*wn[3]), th);
      qn[5] = wn[0]*wn[5];

      float F0[NV], F1[NV], q1[NV];
      #pragma unroll
      for (int v = 0; v < NV; v++) q1[v] = qn[v] + dn[v];
      eulerFlux(qn, S, ugS, th, F0);
      eulerFlux(q1, S, ugS, th, F1);

      float am2 = S[0]*S[0] + S[1]*S[1] + S[2]*S[2];
      float am = sqrtf(am2);
      float cs = sqrtf(th_a2(wn[0], wn[4], th));
      float lam = fabsf(wn[1]*S[0] + wn[2]*S[1] + wn[3]*S[2] - ugS) + cs*am;
      if (viscOn) {
        float mul = sutherland(GAM*wn[4]/wn[0], muinf, Sc);
        // GHOST neighbors (included when implOv couples seams/fringes) have vol=0 (volKernel is
        // interior-only) -> 1e-30 division made lam~1e20 and lam*dn exploded. Fall back to the
        // updated cell's own volume for invalid neighbor volumes.
        float vn = vol[B.coff + cn];
        if (!(vn > 1e-20f)) vn = fmaxf(vol[B.coff + c], 1e-30f);
        lam += 2.f*GAM*(mul/PRL + mut[B.coff + cn]/PRT)*am2/(wn[0]*vn);
      }
      #pragma unroll
      for (int v = 0; v < NV; v++) rhs[v] -= 0.5f*((F1[v] - F0[v]) - lam*dn[v]);
    }
    float D = diag[B.coff + c];
    #pragma unroll
    for (int v = 0; v < 5; v++) dq[o + v*B.ncT + c] = rhs[v] / D;
    dq[o + 5*B.ncT + c] = rhs[5] / (D + dsa[B.coff + c]);
  }
}

// =============================================================== line-implicit ADI smoother
// One pass = ξ then η then ζ line sweeps (approximate factorization). In each direction the two
// in-direction neighbours' scalar dissipation is treated IMPLICITLY (a scalar tridiagonal solved
// by the Thomas algorithm along each grid line), while the flux differences and the transverse
// dissipation stay explicit (Gauss–Seidel across directions). Far stronger than point-implicit:
// stiff/stretched directions couple along whole lines, so the coarse-grid solve in multigrid is
// accurate enough to stay stable at full-strength prolongation (KFLOW DADI behaviour).
// Turbulence (var 5) stays point-implicit. Assemble writes triLo/triDi/triUp + rhsS; Thomas solves.
template<int DIR>
__global__ void adiAssemble(Blk B, const float* __restrict__ w, const float* __restrict__ r,
                            const float* __restrict__ dq, const float* __restrict__ diag,
                            const float* __restrict__ dsa, const float* __restrict__ vol,
                            const char* __restrict__ ib, const float* __restrict__ mut,
                            const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                            int viscOn, float muinf, float Sc, Thermo th,
                            float* __restrict__ triLo, float* __restrict__ triDi, float* __restrict__ triUp,
                            float* __restrict__ rhsS, int implOv) {
  long o = (long)NV * B.coff, n = (long)B.ni * B.nj * B.nk;
  long sd[3] = {1, B.nit, (long)B.nit * B.njt};
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = cidx(B, i, j, k);
    if (ib[B.coff + c] != IB_ACTIVE) {
      triLo[B.coff+c]=0.f; triDi[B.coff+c]=1.f; triUp[B.coff+c]=0.f;
      #pragma unroll
      for (int v=0; v<NV; v++) rhsS[o+v*B.ncT+c]=0.f;
      continue;
    }
    float rhs[NV]; float lamM=0.f, lamP=0.f;
    #pragma unroll
    for (int v = 0; v < NV; v++) rhs[v] = -r[o + v*B.ncT + c];
    for (int d = 0; d < 3; d++) for (int pm = 0; pm < 2; pm++) {
      long cn = c + (pm ? sd[d] : -sd[d]);
      // implicit overset: RECEIVER neighbors (Δq from oversetExchangeDq between sweeps) are handled
      // EXPLICITLY even in-direction — they must NOT enter the tridiagonal (their row is Dirichlet
      // 0), so the donor increment enters via the explicit RHS term instead. holes still skipped.
      char ibn = ib[B.coff + cn];
      if (ibn == IB_HOLE || (!implOv && ibn != IB_ACTIVE)) continue;
      bool recv = (ibn != IB_ACTIVE);
      float S[3], C[3];
      if (d == 0) faceI(B, x, y, z, i + pm, j, k, S, C);
      else if (d == 1) faceJ(B, x, y, z, i, j + pm, k, S, C);
      else faceK(B, x, y, z, i, j, k + pm, S, C);
      float sg = pm ? 1.f : -1.f; S[0]*=sg; S[1]*=sg; S[2]*=sg;
      float ugS = 0.f;
      if (B.moving) { float ug[3]; gridVel(B, C, ug); ugS = ug[0]*S[0]+ug[1]*S[1]+ug[2]*S[2]; }
      float wn[NV], dn[NV], qn[NV];
      #pragma unroll
      for (int v = 0; v < NV; v++) { wn[v] = w[o+v*B.ncT+cn]; dn[v] = dq[o+v*B.ncT+cn]; }
      qn[0]=wn[0]; qn[1]=wn[0]*wn[1]; qn[2]=wn[0]*wn[2]; qn[3]=wn[0]*wn[3];
      qn[4]=th_E(wn[0], wn[4], 0.5f*wn[0]*(wn[1]*wn[1]+wn[2]*wn[2]+wn[3]*wn[3]), th); qn[5]=wn[0]*wn[5];
      float F0[NV], F1[NV], q1[NV];
      #pragma unroll
      for (int v = 0; v < NV; v++) q1[v] = qn[v] + dn[v];
      eulerFlux(qn, S, ugS, th, F0); eulerFlux(q1, S, ugS, th, F1);
      float am2 = S[0]*S[0]+S[1]*S[1]+S[2]*S[2], am = sqrtf(am2);
      float cs = sqrtf(th_a2(wn[0], wn[4], th));
      float lam = fabsf(wn[1]*S[0]+wn[2]*S[1]+wn[3]*S[2]-ugS) + cs*am;
      if (viscOn) { float mul = sutherland(GAM*wn[4]/wn[0], muinf, Sc);
        float vn = vol[B.coff+cn];                                   // ghost vol=0 guard (see rbKernel)
        if (!(vn > 1e-20f)) vn = fmaxf(vol[B.coff+c], 1e-30f);
        lam += 2.f*GAM*(mul/PRL + mut[B.coff+cn]/PRT)*am2/(wn[0]*vn); }
      #pragma unroll
      for (int v = 0; v < NV; v++) rhs[v] -= 0.5f*(F1[v]-F0[v]);   // explicit flux diff (all 6 faces)
      if (d == DIR && !recv) { rhs[5] += 0.5f*lam*dn[5]; (pm ? lamP : lamM) = lam; }  // in-dir active: var5 explicit, mean-flow -> tridiagonal
      else { for (int v = 0; v < NV; v++) rhs[v] += 0.5f*lam*dn[v]; }        // transverse + receiver in-dir: explicit dissipation
    }
    triLo[B.coff+c] = -0.5f*lamM; triDi[B.coff+c] = diag[B.coff+c]; triUp[B.coff+c] = -0.5f*lamP;
    #pragma unroll
    for (int v = 0; v < NV; v++) rhsS[o + v*B.ncT + c] = rhs[v];   // v5 (turbulence) point-solved in Thomas
  }
}

// Thomas solve along each grid line in direction DIR (one thread per line). In-place: triUp<-c',
// rhsS<-d' during forward elimination, then back-substitution writes the mean-flow dq (var 0..4).
template<int DIR>
__global__ void adiThomas(Blk B, float* __restrict__ triLo, float* __restrict__ triDi,
                          float* __restrict__ triUp, float* __restrict__ rhsS,
                          const float* __restrict__ dsa, float* __restrict__ dq) {
  int nd = (DIR==0)?B.ni:(DIR==1)?B.nj:B.nk;
  int t1 = (DIR==0)?B.nj:B.ni;                 // a-dim
  int t2 = (DIR==0)?B.nk:(DIR==1)?B.nk:B.nj;   // b-dim
  long nl = (long)t1 * t2, o = (long)NV * B.coff;
  for (long L = blockIdx.x * (long)blockDim.x + threadIdx.x; L < nl; L += (long)gridDim.x * blockDim.x) {
    int a = (int)(L % t1), b = (int)(L / t1);
    float cprev = 0.f, dprev[5] = {0,0,0,0,0};
    for (int m = 0; m < nd; m++) {                                   // forward elimination (in-place)
      int i = (DIR==0)?m:a, j = (DIR==1)?m:(DIR==0)?a:b, kk = (DIR==2)?m:b;
      long ci = cidx(B, i, j, kk), cc = B.coff + ci;
      float lo = triLo[cc], rd = 1.f / (triDi[cc] - lo*cprev);
      float cp = triUp[cc] * rd; triUp[cc] = cp;
      #pragma unroll
      for (int v = 0; v < 5; v++) { long ri = o + (long)v*B.ncT + ci;
        float dv = (rhsS[ri] - lo*dprev[v]) * rd; rhsS[ri] = dv; dprev[v] = dv; }
      cprev = cp;
    }
    float qn[5] = {0,0,0,0,0};
    for (int m = nd-1; m >= 0; m--) {                                // back substitution (mean flow)
      int i = (DIR==0)?m:a, j = (DIR==1)?m:(DIR==0)?a:b, kk = (DIR==2)?m:b;
      long ci = cidx(B, i, j, kk); float cp = triUp[B.coff + ci];
      #pragma unroll
      for (int v = 0; v < 5; v++) { long ri = o + (long)v*B.ncT + ci;
        float dv = rhsS[ri] - cp*qn[v]; dq[ri] = dv; qn[v] = dv; }
      dq[o + 5L*B.ncT + ci] = rhsS[o + 5L*B.ncT + ci] / (triDi[B.coff+ci] + dsa[B.coff+ci]);  // turbulence point-implicit
    }
  }
}

void adiSweeps(Sim& s) {
  for (int d = 0; d < s.ndev; d++) { CUCHK(cudaSetDevice(d)); CUCHK(cudaMemset(s.dev[d].dq, 0, (long)NV*s.dev[d].totC*4)); }
  float Sc = 110.4f / s.cfg.tinf;
  int ns = s.staticBlks();
  int implOv = s.cfg.oversetImplicit;
  for (int sw = 0; sw < s.cfg.nsweep; sw++) {
    for (int dir = 0; dir < 3; dir++)
      for (int b = 0; b < ns; b++) {
        const Blk& B = s.blk[b]; CUCHK(cudaSetDevice(B.dev)); DevMem& D = s.dev[B.dev];
        long n = (long)B.ni*B.nj*B.nk; int nb = (int)std::min((n+255)/256,(long)65535);
        long nl = (dir==0)?(long)B.nj*B.nk:(dir==1)?(long)B.ni*B.nk:(long)B.ni*B.nj;
        int nbl = (int)std::min((nl+255)/256,(long)65535);
        if (dir==0) { adiAssemble<0><<<nb,256>>>(B,D.w,D.r,D.dq,D.diag,D.dsa,D.vol,D.ib,D.mut,D.x,D.y,D.z,s.cfg.viscous,s.muinf,Sc,s.thermo,D.triLo,D.triDi,D.triUp,D.rhsS,implOv);
                      adiThomas<0><<<nbl,256>>>(B,D.triLo,D.triDi,D.triUp,D.rhsS,D.dsa,D.dq); }
        else if (dir==1) { adiAssemble<1><<<nb,256>>>(B,D.w,D.r,D.dq,D.diag,D.dsa,D.vol,D.ib,D.mut,D.x,D.y,D.z,s.cfg.viscous,s.muinf,Sc,s.thermo,D.triLo,D.triDi,D.triUp,D.rhsS,implOv);
                           adiThomas<1><<<nbl,256>>>(B,D.triLo,D.triDi,D.triUp,D.rhsS,D.dsa,D.dq); }
        else { adiAssemble<2><<<nb,256>>>(B,D.w,D.r,D.dq,D.diag,D.dsa,D.vol,D.ib,D.mut,D.x,D.y,D.z,s.cfg.viscous,s.muinf,Sc,s.thermo,D.triLo,D.triDi,D.triUp,D.rhsS,implOv);
               adiThomas<2><<<nbl,256>>>(B,D.triLo,D.triDi,D.triUp,D.rhsS,D.dsa,D.dq); }
      }
    if (implOv) { oversetExchangeDq(s); if (implOv >= 2) matchExchangeDq(s); }   // implicit fringe (+seam if >=2) Δq coupling between sweeps
  }
}

// DIAG: abs-max over the whole dq array (positive-float int compare trick)
__global__ void dqMaxK(const float* __restrict__ dq, long n, float* __restrict__ redf) {
  float m = 0.f;
  for (long t = blockIdx.x*(long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x*blockDim.x)
    m = fmaxf(m, fabsf(dq[t]));
  atomicMax((int*)redf, __float_as_int(m));
}
static float dqMax(Sim& s) {
  CUCHK(cudaSetDevice(0)); CUCHK(cudaMemset(s.dev[0].redf, 0, 4));
  long n = (long)NV * s.dev[0].totC;
  dqMaxK<<<4096, 256>>>(s.dev[0].dq, n, s.dev[0].redf);
  float h; CUCHK(cudaMemcpy(&h, s.dev[0].redf, 4, cudaMemcpyDeviceToHost));
  return h;
}

void implicitSweeps(Sim& s) {
  if (s.cfg.implicitLine == 2) { dadiSolve(s); return; }   // full diagonalized ADI (Pulliam-Chaussee)
  if (s.cfg.implicitLine) { adiSweeps(s); return; }        // scalar line-implicit ADI
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    CUCHK(cudaMemset(s.dev[d].dq, 0, (long)NV * s.dev[d].totC * 4));
  }
  float Sc = 110.4f / s.cfg.tinf;
  int ns = s.staticBlks(), nbr = s.brickBlks();
  int implOv = s.cfg.oversetImplicit;
  for (int sw = 0; sw < s.cfg.nsweep; sw++) {
    for (int color = 0; color < 2; color++) {
      for (int b = 0; b < ns; b++) {
        const Blk& B = s.blk[b];
        CUCHK(cudaSetDevice(B.dev));
        DevMem& D = s.dev[B.dev];
        long n = (long)B.ni * B.nj * B.nk;
        int nb = (int)std::min((n + 255) / 256, (long)65535);
        rbKernel<<<nb, 256>>>(B, nullptr, D.w, D.r, D.dq, D.diag, D.dsa, D.vol, D.ib, D.mut,
                              D.x, D.y, D.z, color, s.cfg.viscous, s.muinf, Sc, s.thermo, implOv);
      }
      if (nbr) {
        const Blk& B = s.blk[ns];
        DevMem& D = s.dev[0];
        long n = (long)B.ni * B.nj * B.nk;
        dim3 g((unsigned)std::min((n + 255) / 256, (long)65535), nbr);
        rbKernel<<<g, 256>>>(B, s.amr.dBricks, D.w, D.r, D.dq, D.diag, D.dsa, D.vol, D.ib, D.mut,
                             D.x, D.y, D.z, color, s.cfg.viscous, s.muinf, Sc, s.thermo, implOv);
      }
      // implicit overset: refresh receiver/ghost Δq PER COLOR so the red-black Gauss-Seidel
      // alternation holds across interfaces too (per-sweep-only refresh leaves seam neighbors a
      // full sweep stale — mixed Jacobi lag). overset_implicit>=2 adds block-seam coupling
      // (periodic O-grid seams: iteration error concentrates where the operator is cut).
      if (implOv) { oversetExchangeDq(s); if (implOv >= 2) matchExchangeDq(s); }
    }
  }
}

// =============================================================== update / sanitize
__global__ void updKernel(Blk B, const Blk* __restrict__ bb, float* __restrict__ q, const float* __restrict__ dq,
                          const char* __restrict__ ib) {
  if (bb) B = bb[blockIdx.y];
  long o = (long)NV * B.coff;
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = cidx(B, i, j, k);
    if (ib[B.coff + c] != IB_ACTIVE) continue;
    float r0 = q[o + c], e0 = q[o + 4*B.ncT + c];
    float dr = dq[o + c], de = dq[o + 4*B.ncT + c];
    if (!(fabsf(dr) + fabsf(de) < 3e38f)) continue;   // non-finite: freeze cell this step
    float sc = 1.f;
    sc = fminf(sc, 0.2f * fabsf(r0) / (fabsf(dr) + 1e-30f));
    sc = fminf(sc, 0.2f * fabsf(e0) / (fabsf(de) + 1e-30f));
    float qc[NV];
    #pragma unroll
    for (int v = 0; v < NV; v++) qc[v] = q[o + v*B.ncT + c] + sc * dq[o + v*B.ncT + c];
    qc[0] = fmaxf(qc[0], 1e-6f);
    qc[5] = fmaxf(qc[5], 0.f);
    float ke = 0.5f*(qc[1]*qc[1] + qc[2]*qc[2] + qc[3]*qc[3])/qc[0];
    if (GM1*(qc[4] - ke) < 1e-7f) qc[4] = 1e-7f/GM1 + ke;
    #pragma unroll
    for (int v = 0; v < NV; v++) q[o + v*B.ncT + c] = qc[v];
  }
}

// Repair collapsed singular-line cells (vol floored): overwrite their conservative
// state with the average of the non-collapsed face-neighbors, so their garbage does
// not feed the (wide) high-order reconstruction stencil. Runs each update; gated by
// vol_floor. The floored cells only READ non-floored neighbors -> no write race.
__global__ void repairKernel(Blk B, float* __restrict__ q, const float* __restrict__ vol, float thr) {
  long o = (long)NV * B.coff, n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x*(long)blockDim.x+threadIdx.x; t < n; t += (long)gridDim.x*blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = cidx(B, i, j, k);
    if (vol[B.coff + c] > thr) continue;                 // not a collapsed cell
    float acc[NV]; for (int v=0;v<NV;v++) acc[v]=0.f; int cnt=0;
    const int off[6][3] = {{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
    for (int m=0;m<6;m++) {
      int ni=i+off[m][0], nj=j+off[m][1], nk=k+off[m][2];
      if (ni<0||nj<0||nk<0||ni>=B.ni||nj>=B.nj||nk>=B.nk) continue;   // interior neighbors only
      long nc = cidx(B, ni, nj, nk);
      if (vol[B.coff + nc] <= thr) continue;             // skip other collapsed cells
      for (int v=0;v<NV;v++) acc[v] += q[o + (long)v*B.ncT + nc]; cnt++;
    }
    if (cnt) for (int v=0;v<NV;v++) q[o + (long)v*B.ncT + c] = acc[v]/cnt;
  }
}

void updateQ(Sim& s) {
  int ns = s.staticBlks();
  for (int b = 0; b < ns; b++) {
    const Blk& B = s.blk[b];
    CUCHK(cudaSetDevice(B.dev));
    long n = (long)B.ni * B.nj * B.nk;
    int nb = (int)std::min((n + 255) / 256, (long)65535);
    updKernel<<<nb, 256>>>(B, nullptr, s.dev[B.dev].q, s.dev[B.dev].dq, s.dev[B.dev].ib);
    if (s.cfg.volFloor > 0.f)
      repairKernel<<<nb, 256>>>(B, s.dev[B.dev].q, s.dev[B.dev].vol, 1.5f*s.cfg.volFloor);
  }
  int nbr = s.brickBlks();
  if (nbr) {
    const Blk& B = s.blk[ns];
    long n = (long)B.ni * B.nj * B.nk;
    dim3 g((unsigned)std::min((n + 255) / 256, (long)65535), nbr);
    updKernel<<<g, 256>>>(B, s.amr.dBricks, s.dev[0].q, s.dev[0].dq, s.dev[0].ib);
  }
}

// =============================================================== explicit SSP-RK3
__global__ void rkKernel(Blk B, const Blk* __restrict__ bb, float* __restrict__ q, const float* __restrict__ q0,
                         const float* __restrict__ r, const float* __restrict__ dtl,
                         const float* __restrict__ vol, const char* __restrict__ ib,
                         float a, float b, float cc) {
  if (bb) B = bb[blockIdx.y];
  long o = (long)NV * B.coff;
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = cidx(B, i, j, k);
    if (ib[B.coff + c] != IB_ACTIVE) continue;
    float dtv = dtl[B.coff + c] / fmaxf(vol[B.coff + c], 1e-30f);
    float qc[NV];
    #pragma unroll
    for (int v = 0; v < NV; v++) {
      long a5 = o + v*B.ncT + c;
      qc[v] = a*q0[a5] + b*q[a5] + cc*dtv*r[a5];
    }
    qc[0] = fmaxf(qc[0], 1e-6f);
    qc[5] = fmaxf(qc[5], 0.f);
    float ke = 0.5f*(qc[1]*qc[1] + qc[2]*qc[2] + qc[3]*qc[3])/qc[0];
    if (GM1*(qc[4] - ke) < 1e-7f) qc[4] = 1e-7f/GM1 + ke;
    #pragma unroll
    for (int v = 0; v < NV; v++) q[o + v*B.ncT + c] = qc[v];
  }
}

// dtGlobal > 0: overwrite local dt with the global (time-accurate) step
void rk3(Sim& s, float cfl, float dtGlobal) {
  computeDt(s, cfl, 0.f);
  if (dtGlobal > 0.f)
    for (auto& B : s.blk) {
      CUCHK(cudaSetDevice(B.dev));
      int nb = (int)std::min((B.ncT + 255) / 256, (long)65535);
      setDtlKernel<<<nb, 256>>>(B, s.dev[B.dev].dtl, dtGlobal);
    }
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    CUCHK(cudaMemcpy(s.dev[d].dq, s.dev[d].q, (long)NV * s.dev[d].totC * 4, cudaMemcpyDeviceToDevice));
  }
  const float A[3] = {1.f, 0.75f, 1.f/3.f}, Bc[3] = {0.f, 0.25f, 2.f/3.f}, Cc[3] = {-1.f, -0.25f, -2.f/3.f};
  for (int st = 0; st < 3; st++) {
    if (st > 0) syncState(s);
    computeRHS(s);
    int ns = s.staticBlks();
    for (int b = 0; b < ns; b++) {
      const Blk& B = s.blk[b];
      CUCHK(cudaSetDevice(B.dev));
      DevMem& D = s.dev[B.dev];
      long n = (long)B.ni * B.nj * B.nk;
      int nb = (int)std::min((n + 255) / 256, (long)65535);
      rkKernel<<<nb, 256>>>(B, nullptr, D.q, D.dq, D.r, D.dtl, D.vol, D.ib, A[st], Bc[st], Cc[st]);
    }
    int nbr = s.brickBlks();
    if (nbr) {
      const Blk& B = s.blk[ns];
      DevMem& D = s.dev[0];
      long n = (long)B.ni * B.nj * B.nk;
      dim3 g((unsigned)std::min((n + 255) / 256, (long)65535), nbr);
      rkKernel<<<g, 256>>>(B, s.amr.dBricks, D.q, D.dq, D.r, D.dtl, D.vol, D.ib, A[st], Bc[st], Cc[st]);
    }
  }
}

// =============================================================== reductions
__global__ void resKernel(Blk B, const Blk* __restrict__ bb, const float* __restrict__ r, const float* __restrict__ vol,
                          const char* __restrict__ ib, double* red) {
  if (bb) B = bb[blockIdx.y];
  long o = (long)NV * B.coff;
  long n = (long)B.ni * B.nj * B.nk;
  double sum = 0; long cnt = 0;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = cidx(B, i, j, k);
    if (ib[B.coff + c] != IB_ACTIVE) continue;
    double v = r[o + c] / fmaxf(vol[B.coff + c], 1e-30f);
    sum += v*v; cnt++;
  }
  __shared__ double sh[256]; __shared__ long shc[256];
  sh[threadIdx.x] = sum; shc[threadIdx.x] = cnt;
  __syncthreads();
  for (int st = blockDim.x/2; st > 0; st >>= 1) {
    if (threadIdx.x < (unsigned)st) { sh[threadIdx.x] += sh[threadIdx.x+st]; shc[threadIdx.x] += shc[threadIdx.x+st]; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { atomicAdd(&red[0], sh[0]); atomicAdd(&red[1], (double)shc[0]); }
}

// diagnostic: locate where the residual lives (top cells by |R|/vol), to find limit-cycle sources
void resProbe(Sim& s) {
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0]; long o = (long)NV*B.coff;
  std::vector<float> hr((long)NV*D.totC), hv(D.totC), hx(D.totN), hy(D.totN), hz(D.totN);
  CUCHK(cudaMemcpy(hr.data(), D.r, hr.size()*4, cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(hv.data(), D.vol, hv.size()*4, cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(hx.data(), D.x, hx.size()*4, cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(hy.data(), D.y, hy.size()*4, cudaMemcpyDeviceToHost));
  struct Cell { double r; int i,j,k; float x,y; };
  std::vector<Cell> cells; cells.reserve((long)B.ni*B.nj*B.nk);
  for (int k=0;k<B.nk;k++) for (int j=0;j<B.nj;j++) for (int i=0;i<B.ni;i++) {
    long c = cidx(B,i,j,k); float vol = fmaxf(hv[B.coff+c],1e-30f);
    double rr=0; for (int v=0;v<5;v++){ double e=hr[o+v*B.ncT+c]/vol; rr+=e*e; }
    // cell-center x,y from 8 nodes
    float cx=0,cy=0; for(int dk=0;dk<2;dk++)for(int dj=0;dj<2;dj++)for(int di=0;di<2;di++){
      long nn=nidx(B,i+di,j+dj,k+dk); cx+=hx[nn]; cy+=hy[nn]; }
    cells.push_back({sqrt(rr/5.0), i,j,k, cx*0.125f, cy*0.125f});
  }
  std::sort(cells.begin(), cells.end(), [](const Cell&a,const Cell&b){return a.r>b.r;});
  printf("  resProbe: top mean-flow residual cells (i,j,k | x,y | |R|/vol):\n");
  for (int n=0;n<12 && n<(int)cells.size();n++)
    printf("    #%2d  (%3d,%d,%3d) | x=%+.3f y=%+.3f | %.3e\n",
           n, cells[n].i,cells[n].j,cells[n].k, cells[n].x,cells[n].y, cells[n].r);
  // histogram by region: near-wall (k<10), wake band (x>1.0), shock (k>40), other
  double sw=0,sk=0,ss=0,so=0;
  for (auto&c:cells){ double e=c.r*c.r;
    if (c.x>1.02f) sw+=e; else if (c.k<10) sk+=e; else if (c.k>40) ss+=e; else so+=e; }
  double tot=sw+sk+ss+so+1e-300;
  printf("  resProbe: R/vol energy by region: wake(x>1.02)=%.0f%% nearwall(k<10)=%.0f%% outer(k>40)=%.0f%% mid=%.0f%%\n",
         100*sw/tot, 100*sk/tot, 100*ss/tot, 100*so/tot);
  // RAW residual R (no /vol) -- this is what the discrete adjoint needs -> 0
  std::vector<Cell> raw; raw.reserve((long)B.ni*B.nj*B.nk);
  double rw=0,rk=0,rs=0,ro=0, rtotL2=0;
  for (int k=0;k<B.nk;k++) for (int j=0;j<B.nj;j++) for (int i=0;i<B.ni;i++) {
    long c = cidx(B,i,j,k); double rr=0; for (int v=0;v<5;v++){ double e=hr[o+v*B.ncT+c]; rr+=e*e; }
    float cx=0,cy=0; for(int dk=0;dk<2;dk++)for(int dj=0;dj<2;dj++)for(int di=0;di<2;di++){
      long nn=nidx(B,i+di,j+dj,k+dk); cx+=hx[nn]; cy+=hy[nn]; }
    raw.push_back({sqrt(rr/5.0), i,j,k, cx*0.125f, cy*0.125f}); rtotL2+=rr/5.0;
    if (cx>1.02f) rw+=rr; else if (k<10) rk+=rr; else if (k>40) rs+=rr; else ro+=rr;
  }
  std::sort(raw.begin(), raw.end(), [](const Cell&a,const Cell&b){return a.r>b.r;});
  double rt=rw+rk+rs+ro+1e-300;
  printf("  resProbe: RAW |R| top cells (i,j,k | x,y | |R|):\n");
  for (int n=0;n<6 && n<(int)raw.size();n++)
    printf("    #%2d  (%3d,%d,%3d) | x=%+.3f y=%+.3f | %.3e\n",
           n, raw[n].i,raw[n].j,raw[n].k, raw[n].x,raw[n].y, raw[n].r);
  printf("  resProbe: RAW R L2=%.3e  energy by region: wake=%.0f%% nearwall(k<10)=%.0f%% outer(k>40)=%.0f%% mid=%.0f%%\n",
         sqrt(rtotL2/((double)B.ni*B.nj*B.nk)), 100*rw/rt,100*rk/rt,100*rs/rt,100*ro/rt);
}

double resNorm(Sim& s) {
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    CUCHK(cudaMemset(s.dev[d].red, 0, 8 * sizeof(double)));
  }
  int ns = s.staticBlks();
  for (int b = 0; b < ns; b++) {
    const Blk& B = s.blk[b];
    CUCHK(cudaSetDevice(B.dev));
    long n = (long)B.ni * B.nj * B.nk;
    int nb = (int)std::min((n + 255) / 256, (long)65535);
    resKernel<<<nb, 256>>>(B, nullptr, s.dev[B.dev].r, s.dev[B.dev].vol, s.dev[B.dev].ib, s.dev[B.dev].red);
  }
  int nbr = s.brickBlks();
  if (nbr) {
    const Blk& B = s.blk[ns];
    long n = (long)B.ni * B.nj * B.nk;
    dim3 g((unsigned)std::min((n + 255) / 256, (long)65535), nbr);
    resKernel<<<g, 256>>>(B, s.amr.dBricks, s.dev[0].r, s.dev[0].vol, s.dev[0].ib, s.dev[0].red);
  }
  syncAll(s);
  double sum = 0, cnt = 0;
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    double h[2];
    CUCHK(cudaMemcpy(h, s.dev[d].red, 2 * sizeof(double), cudaMemcpyDeviceToHost));
    sum += h[0]; cnt += h[1];
  }
  return sqrt(sum / std::max(cnt, 1.0));
}

// =============================================================== wall forces (pressure + friction estimate)
__global__ void forceKernel(Blk B, Patch P, const float* __restrict__ w,
                            const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                            float pinf, float muinf, float Sc, double* red) {
  int na = P.a1 - P.a0 + 1, nb = P.b1 - P.b0 + 1;
  int ta = blockIdx.x * blockDim.x + threadIdx.x;
  int tb = blockIdx.y * blockDim.y + threadIdx.y;
  if (ta >= na || tb >= nb) return;
  int a = P.a0 + ta, b = P.b0 + tb;
  int dir = P.face / 2, side = P.face % 2;
  int nmDir = (dir == 0) ? B.ni : (dir == 1) ? B.nj : B.nk;
  long o = (long)NV * B.coff;
  float S[3], C[3];
  int fpl = side ? nmDir : 0;
  if (dir == 0) faceI(B, x, y, z, fpl, a, b, S, C);
  else if (dir == 1) faceJ(B, x, y, z, b, fpl, a, S, C);
  else faceK(B, x, y, z, a, b, fpl, S, C);
  float sg = side ? 1.f : -1.f;
  S[0] *= sg; S[1] *= sg; S[2] *= sg;
  float am = sqrtf(S[0]*S[0] + S[1]*S[1] + S[2]*S[2]) + 1e-30f;
  int m0 = side ? nmDir - 1 : 0;
  long c0;
  if (dir == 0) c0 = cidx(B, m0, a, b);
  else if (dir == 1) c0 = cidx(B, b, m0, a);
  else c0 = cidx(B, a, b, m0);
  float p = w[o + 4*B.ncT + c0];
  float u = w[o + B.ncT + c0], v = w[o + 2*B.ncT + c0], ww2 = w[o + 3*B.ncT + c0];
  float nx = S[0]/am, ny = S[1]/am, nz = S[2]/am;
  // wall-normal distance cell-center -> wall face, from LOCAL node differences (NOT
  // cc - C of absolute centers, which cancels in FP32 at thin/degenerate wall cells
  // -> dn ~ 0 -> the mul*ut/dn friction term blows the integrated force to ~1e11).
  int pw = fpl, pin = side ? (nmDir - 1) : 1;   // wall / first-interior node planes
  float dnv[3] = {0.f, 0.f, 0.f};
  #pragma unroll
  for (int p = 0; p < 2; p++)
    #pragma unroll
    for (int q = 0; q < 2; q++) {
      long ni_, nw_;
      if (dir == 0)      { ni_ = nidx(B, pin, a+p, b+q); nw_ = nidx(B, pw, a+p, b+q); }
      else if (dir == 1) { ni_ = nidx(B, b+p, pin, a+q); nw_ = nidx(B, b+p, pw, a+q); }
      else               { ni_ = nidx(B, a+p, b+q, pin); nw_ = nidx(B, a+p, b+q, pw); }
      ni_ += B.noff; nw_ += B.noff;
      dnv[0] += x[ni_]-x[nw_]; dnv[1] += y[ni_]-y[nw_]; dnv[2] += z[ni_]-z[nw_];
    }
  float dn = fabsf(0.125f*(dnv[0]*nx + dnv[1]*ny + dnv[2]*nz)) + 1e-30f;
  float ug[3] = {0.f, 0.f, 0.f};
  if (B.moving) gridVel(B, C, ug);            // friction relative to the moving wall
  u -= ug[0]; v -= ug[1]; ww2 -= ug[2];
  float un = u*nx + v*ny + ww2*nz;
  float ut[3] = {u - un*nx, v - un*ny, ww2 - un*nz};
  float rho = w[o + c0];
  float mul = sutherland(GAM*p/rho, muinf, Sc);
  double Fx = (double)(p - pinf)*S[0] + (double)mul*ut[0]/dn*am;
  double Fy = (double)(p - pinf)*S[1] + (double)mul*ut[1]/dn*am;
  double Fz = (double)(p - pinf)*S[2] + (double)mul*ut[2]/dn*am;
  atomicAdd(&red[2], Fx); atomicAdd(&red[3], Fy); atomicAdd(&red[4], Fz);
}

void forces(Sim& s, double F[3]) {
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    CUCHK(cudaMemset(s.dev[d].red, 0, 8 * sizeof(double)));
  }
  float Sc = 110.4f / s.cfg.tinf;
  dim3 tb(16, 16);
  for (auto& P : s.patch) {
    if (P.type != BC_WALL) continue;
    const Blk& B = s.blk[P.blk];
    CUCHK(cudaSetDevice(B.dev));
    DevMem& D = s.dev[B.dev];
    dim3 g((P.a1 - P.a0 + 16) / 16, (P.b1 - P.b0 + 16) / 16);
    forceKernel<<<g, tb>>>(B, P, D.w, D.x, D.y, D.z, s.pinf, s.muinf, Sc, D.red);
  }
  syncAll(s);
  F[0] = F[1] = F[2] = 0;
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    double h[8];
    CUCHK(cudaMemcpy(h, s.dev[d].red, 8 * sizeof(double), cudaMemcpyDeviceToHost));
    F[0] += h[2]; F[1] += h[3]; F[2] += h[4];
  }
}

// =============================================================== init
void initFlow(Sim& s) {
  const Cfg& c = s.cfg;
  // thermodynamic model: R and cv_tr fixed (gamma0 = 1.4); thermal mode adds vibration
  s.thermo.mode = c.realGas ? 1 : 0;
  s.thermo.R = 1.f / GAM;
  s.thermo.cvtr = 2.5f / GAM;
  s.thermo.thetaV = c.thetaVib / c.tinf;   // nondim by freestream temperature
  float al = c.aoa * (float)M_PI / 180.f, be = c.beta * (float)M_PI / 180.f;
  s.uinf[0] = c.mach * cosf(al) * cosf(be);
  s.uinf[1] = c.mach * sinf(al) * cosf(be);
  s.uinf[2] = c.mach * sinf(be);
  s.pinf = 1.f / GAM;
  s.muinf = (c.muInf > 0.f) ? c.muInf : ((c.reynolds > 0.f) ? c.mach / c.reynolds : 0.f);
  // SA freestream nu_tilde: standard 3*nu, BUT the BC/BCM transition model needs a LOW
  // freestream (SU2 CTurbSASolver: nu_tilde_inf = 0.005*Factor*nu = 0.015*nu for SA_OPTIONS=BC)
  // so mu_t/mu ~ 0 in the laminar region and transition is set by Re_theta > Re_theta_c alone.
  // With 3*nu the intermittency's mu_t-term fires early -> premature transition.
  s.nutinf = isSAfam(c.turb) ? (c.saBCM ? 0.02f * s.muinf : 3.f * s.muinf) : 0.f;
  float qinf[NV];
  qinf[0] = 1.f;
  qinf[1] = s.uinf[0]; qinf[2] = s.uinf[1]; qinf[3] = s.uinf[2];
  qinf[4] = th_E(1.f, s.pinf, 0.5f*(s.uinf[0]*s.uinf[0] + s.uinf[1]*s.uinf[1] + s.uinf[2]*s.uinf[2]), s.thermo);
  qinf[5] = s.nutinf;
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    std::vector<float> hq((long)NV * s.dev[d].totC);
    for (auto& B : s.blk) {
      if (B.dev != d) continue;
      for (int v = 0; v < NV; v++) {
        float* p = hq.data() + (long)NV * B.coff + (long)v * B.ncT;
        for (long t = 0; t < B.ncT; t++) p[t] = qinf[v];
      }
    }
    // initial velocity perturbation to trigger transition for a periodic channel/box (DES/LES).
    // Structured: streamwise rolls + streaks (drives self-sustaining wall turbulence) + broadband
    // noise, wall-localized (y assumed wall-normal). rho=1 -> momentum == velocity. Reproducible.
    if (c.initPerturb > 0.f) {
      auto h = [](long a) { unsigned x = (unsigned)a * 2654435761u; x ^= x >> 15;
                            x *= 2246822519u; x ^= x >> 13; return (x & 0xffffff)/16777216.f - 0.5f; };
      const float PI = 3.14159265f;
      float amp = c.initPerturb * c.mach;
      for (auto& B : s.blk) {
        if (B.dev != d) continue;
        const float *hx = s.hostX(B), *hy = s.hostY(B), *hz = s.hostZ(B);
        float xmn=1e30f,xmx=-1e30f,ymn=1e30f,ymx=-1e30f,zmn=1e30f,zmx=-1e30f;
        long nn = (long)B.niN*B.njN*B.nkN;
        for (long p=0;p<nn;p++){ float X=hx[B.noff+p],Y=hy[B.noff+p],Z=hz[B.noff+p];
          xmn=fminf(xmn,X);xmx=fmaxf(xmx,X); ymn=fminf(ymn,Y);ymx=fmaxf(ymx,Y); zmn=fminf(zmn,Z);zmx=fmaxf(zmx,Z);}
        float Lx=fmaxf(xmx-xmn,1e-6f), Ly=fmaxf(ymx-ymn,1e-6f), Lz=fmaxf(zmx-zmn,1e-6f);
        float kz0 = 2.f*PI/Lz;
        float* pu = hq.data() + (long)NV*B.coff + 1*B.ncT;
        float* pv = hq.data() + (long)NV*B.coff + 2*B.ncT;
        float* pw = hq.data() + (long)NV*B.coff + 3*B.ncT;
        // Divergence-free streamwise vortices from a streamfunction psi(y,z) (streamwise-
        // invariant -> exactly solenoidal): v=∂ψ/∂z, w=-∂ψ/∂y, ψ=sin²(πyn)·Σ cos(k_z z+φ).
        // These drive lift-up -> u streaks. + weak broadband noise to seed 3-D breakdown.
        const int MZ[4] = {2,3,4,6};
        for (int k=0;k<B.nk;k++) for (int j=0;j<B.nj;j++) for (int i=0;i<B.ni;i++) {
          long cc = cidx(B,i,j,k);
          float cy=0,cz=0;
          for (int dk=0;dk<2;dk++) for (int dj=0;dj<2;dj++) for (int di=0;di<2;di++) {
            long np = nidx(B,i+di,j+dj,k+dk)+B.noff; cy+=hy[np]; cz+=hz[np]; }
          cy*=0.125f; cz*=0.125f;
          float yn = (cy-ymn)/Ly;                 // 0..1
          float sy = sinf(PI*yn), s2y = sy*sy;    // ψ y-shape sin²(πyn), 0 at walls
          float ds2y = 2.f*sy*cosf(PI*yn)*(PI/Ly);// d/dy sin²(πyn)
          float vv=0.f, ww=0.f, uu=0.f;
          for (int m=0;m<4;m++) {                  // ψ_m = (1/k_z)·sin²(πyn)·cos(k_z z+φ)
            float kz = MZ[m]*kz0, ph = 6.2831853f*h(2000L+m*13L);
            vv += -s2y * sinf(kz*cz+ph);           //  ∂ψ/∂z  (O(1))
            ww += -(ds2y/kz) * cosf(kz*cz+ph);     // -∂ψ/∂y
            uu +=  sy * cosf(kz*cz+ph);            //  streaks
          }
          // vortices seed streaks; STRONG broadband noise forces the 3-D streak breakdown
          // (chaotic, not a single stable streak). Scheme is stable, so strong noise is safe.
          float wf = sy;
          pu[cc] += amp*(1.5f*uu + 1.5f*wf*h(B.coff+cc));
          pv[cc] += amp*(vv     + 1.5f*wf*h(B.coff+cc+7777777L));
          pw[cc] += amp*(ww     + 1.5f*wf*h(B.coff+cc+3333331L));
        }
      }
    }
    CUCHK(cudaMemcpy(s.dev[d].q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
  }
  printf("freestream: M=%.3f aoa=%.2f Re=%.3g turb=%d gas=%s -> u=(%.4f %.4f %.4f) p=%.5f mu=%.3g\n",
         c.mach, c.aoa, c.reynolds, c.turb, c.realGas ? "thermal(vib)" : "perfect",
         s.uinf[0], s.uinf[1], s.uinf[2], s.pinf, s.muinf);
  if (c.realGas) printf("  real gas: theta_vib=%.0fK (nondim %.2f), vibration active for T>%.0fK\n",
                        c.thetaVib, s.thermo.thetaV, c.thetaVib*0.3f);
}
