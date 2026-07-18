#include "common.h"
#include "metrics.cuh"
#include "thermo.cuh"

// face id F: dir = F/2 (0=i,1=j,2=k), side = F%2 (0=min,1=max)
__device__ inline long cellFromFace(const Blk& B, int face, int m, int a, int b) {
  int dir = face / 2;
  if (dir == 0) return cidx(B, m, a, b);
  if (dir == 1) return cidx(B, b, m, a);
  return cidx(B, a, b, m);
}

// ext > 0: second pass extending the tangential range into ghost columns so
// edge/corner ghosts get filled (their mirror sources were filled in pass 1).
// smooth zero-net-mass strip shape on [0,1]: one blow/suck period, C1 at ends
__device__ inline float stripShape(float xi) {
  if (xi <= 0.f || xi >= 1.f) return 0.f;
  return sinf(2.f * 3.14159265f * xi);
}
__device__ inline float hashf(int a) {   // -> [0,1)
  unsigned h = (unsigned)a * 2654435761u; h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
  return (h & 0xffffff) / 16777216.f;
}

__global__ void bcKernel(Blk B, Patch P, int ext, Forcing F, float uinfMag, float twall, float* __restrict__ w,
                         const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                         float3 uinf, float pinf, float nutinf, float sinkQ, float3 sinkC) {
  int na = P.a1 - P.a0 + 1 + 2*ext, nb = P.b1 - P.b0 + 1 + 2*ext;
  int ta = blockIdx.x * blockDim.x + threadIdx.x;
  int tb = blockIdx.y * blockDim.y + threadIdx.y;
  if (ta >= na || tb >= nb) return;
  int a = P.a0 - ext + ta, b = P.b0 - ext + tb;
  int dir = P.face / 2, side = P.face % 2;
  int nmDir = (dir == 0) ? B.ni : (dir == 1) ? B.nj : B.nk;
  int naDir, nbDir;
  if (dir == 0) { naDir = B.nj; nbDir = B.nk; }
  else if (dir == 1) { naDir = B.nk; nbDir = B.ni; }
  else { naDir = B.ni; nbDir = B.nj; }
  long o = (long)NV * B.coff, ncT = B.ncT;

  float S[3], C[3];
  int fpl = side ? nmDir : 0;
  int aN = min(max(a, 0), naDir - 1), bN = min(max(b, 0), nbDir - 1);
  if (dir == 0) faceI(B, x, y, z, fpl, aN, bN, S, C);
  else if (dir == 1) faceJ(B, x, y, z, bN, fpl, aN, S, C);
  else faceK(B, x, y, z, aN, bN, fpl, S, C);
  float sgn = side ? 1.f : -1.f;
  float amag = sqrtf(S[0]*S[0] + S[1]*S[1] + S[2]*S[2]) + 1e-30f;
  float nx = sgn*S[0]/amag, ny = sgn*S[1]/amag, nz = sgn*S[2]/amag;

  for (int g = 1; g <= NG; g++) {
    int mg = side ? (nmDir - 1 + g) : -g;
    int mi = side ? (nmDir - g) : (g - 1);
    int m0 = side ? (nmDir - 1) : 0;
    long cg = cellFromFace(B, P.face, mg, a, b);
    long cm = cellFromFace(B, P.face, mi, a, b);
    long c0 = cellFromFace(B, P.face, m0, a, b);

    if (P.type == BC_WALL) {
      float ug[3] = {0.f, 0.f, 0.f};
      if (B.moving) gridVel(B, C, ug);        // moving no-slip wall: u_wall = ug
      // disturbance strip: wall-normal blowing/suction to seed transition
      if (F.blk == P.blk && F.amp > 0.f && C[0] > F.x0 && C[0] < F.x1) {
        float xi = (C[0] - F.x0) / (F.x1 - F.x0);
        float sh = stripShape(xi);
        float vw = sinf(F.freq * F.t);                     // 2D fundamental TS wave
        if (F.beta > 0.f) vw += 0.5f * cosf(F.beta * C[2]) * sinf(F.freq * F.t);  // oblique 3D pair
        if (F.rand > 0.f) {                                // broadband spanwise phase noise
          int kz = (int)(C[2] * 97.f);
          vw += F.rand * sinf(F.freq * F.t + 6.2831853f * hashf(kz)) * cosf(2.f * F.beta * C[2]);
        }
        float vn = F.amp * uinfMag * sh * vw;   // amp = fraction of U_inf
        ug[0] += vn * nx; ug[1] += vn * ny; ug[2] += vn * nz;
      }
      w[o + ncT + cg]   = 2.f*ug[0] - w[o + ncT + cm];
      w[o + 2*ncT + cg] = 2.f*ug[1] - w[o + 2*ncT + cm];
      w[o + 3*ncT + cg] = 2.f*ug[2] - w[o + 3*ncT + cm];
      w[o + 4*ncT + cg] =  w[o + 4*ncT + cm];        // zero normal pressure gradient
      w[o + 5*ncT + cg] = -w[o + 5*ncT + cm];
      if (twall > 0.f) {   // isothermal wall: T_ghost = 2*Tw - T_int, rho = gamma*p/T
        float pint = w[o + 4*ncT + cm], rint = w[o + cm];
        float Tint = GAM * pint / rint;
        float Tg = fmaxf(2.f*twall - Tint, 0.2f*twall);
        w[o + cg] = GAM * w[o + 4*ncT + cg] / Tg;
      } else {
        w[o + cg] = w[o + cm];                        // adiabatic
      }
    } else if (P.type == BC_SYMM || P.type == BC_SLIPWALL) {   // slip wall = symmetry velocity reflection
      float u = w[o + ncT + cm], v = w[o + 2*ncT + cm], ww2 = w[o + 3*ncT + cm];
      float un = u*nx + v*ny + ww2*nz;
      w[o + cg]         = w[o + cm];
      w[o + ncT + cg]   = u - 2.f*un*nx;
      w[o + 2*ncT + cg] = v - 2.f*un*ny;
      w[o + 3*ncT + cg] = ww2 - 2.f*un*nz;
      w[o + 4*ncT + cg] = w[o + 4*ncT + cm];
      w[o + 5*ncT + cg] = w[o + 5*ncT + cm];
    } else if (P.type == BC_EXTRAP || P.type == BC_OVERSET) {
      for (int v = 0; v < NV; v++) w[o + v*ncT + cg] = w[o + v*ncT + c0];
    } else if (P.type == BC_FARF) {
      // hover point-sink: reference velocity = entrainment of a point sink (volume-flux
      // sinkQ) at the rotor center, v = -Q/(4 pi r^2) r_hat.  For quiescent hover (uinf=0)
      // this supplies the correct far-field inflow so a finite domain does not choke the
      // entrainment (which otherwise forces the rotor to recirculate its wake -> wrong
      // induced inflow -> wrong thrust). Q=0 -> ufar=uinf (unchanged).
      float3 ufar = uinf;
      if (sinkQ > 0.f) {
        float rx = C[0]-sinkC.x, ry = C[1]-sinkC.y, rz = C[2]-sinkC.z;
        float r2 = rx*rx + ry*ry + rz*rz, rinv = rsqrtf(fmaxf(r2, 1e-20f));
        float vmag = -sinkQ * 0.0795774715f / fmaxf(r2, 1e-20f);   // 1/(4 pi) = 0.07957747
        ufar.x = uinf.x + vmag*rx*rinv; ufar.y = uinf.y + vmag*ry*rinv; ufar.z = uinf.z + vmag*rz*rinv;
      }
      float ri = w[o + c0], ui = w[o + ncT + c0], vi = w[o + 2*ncT + c0], wi = w[o + 3*ncT + c0];
      float pi2 = w[o + 4*ncT + c0], nti = w[o + 5*ncT + c0];
      float ci = sqrtf(GAM * pi2 / ri);
      float uni = ui*nx + vi*ny + wi*nz;
      float unf = ufar.x*nx + ufar.y*ny + ufar.z*nz;
      float rb, ub, vb, wb, pb, nb2;
      if (uni >= ci) {
        rb = ri; ub = ui; vb = vi; wb = wi; pb = pi2; nb2 = nti;
      } else if (unf <= -1.f) {
        rb = 1.f; ub = ufar.x; vb = ufar.y; wb = ufar.z; pb = pinf; nb2 = nutinf;
      } else {
        float Rp = uni + 2.f*ci/GM1;
        float Rm = unf - 2.f/GM1;
        float unb = 0.5f*(Rp + Rm), cb = 0.25f*GM1*(Rp - Rm);
        float sent, unref;
        if (unb > 0.f) { sent = pi2 / powf(ri, GAM); ub = ui; vb = vi; wb = wi; unref = uni; nb2 = nti; }
        else { sent = pinf; ub = ufar.x; vb = ufar.y; wb = ufar.z; unref = unf; nb2 = nutinf; }
        ub += (unb - unref)*nx; vb += (unb - unref)*ny; wb += (unb - unref)*nz;
        rb = powf(cb*cb / (GAM * sent), 1.f/GM1);
        pb = rb*cb*cb / GAM;
      }
      w[o + cg] = rb;
      w[o + ncT + cg] = ub; w[o + 2*ncT + cg] = vb; w[o + 3*ncT + cg] = wb;
      w[o + 4*ncT + cg] = pb; w[o + 5*ncT + cg] = nb2;
    } else if (P.type == BC_SUPINF) {   // supersonic inflow: all characteristics enter -> freestream
      w[o + cg] = 1.f;
      w[o + ncT + cg] = uinf.x; w[o + 2*ncT + cg] = uinf.y; w[o + 3*ncT + cg] = uinf.z;
      w[o + 4*ncT + cg] = pinf; w[o + 5*ncT + cg] = nutinf;
    } else if (P.type == BC_SUPOUT) {   // supersonic outflow: all extrapolate
      for (int v = 0; v < NV; v++) w[o + v*ncT + cg] = w[o + v*ncT + c0];
    } else if (P.type == BC_PRESOUT) {  // subsonic pressure outlet: p_face = pinf, zero-gradient rest
      for (int v = 0; v < NV; v++) w[o + v*ncT + cg] = w[o + v*ncT + c0];
      w[o + 4*ncT + cg] = 2.f*pinf - w[o + 4*ncT + c0];   // reflect p so the face value is pinf
    } else if (P.type == BC_VELIN) {    // subsonic velocity inlet: rho/vel/nut = freestream, p extrapolated
      w[o + cg] = 1.f;
      w[o + ncT + cg] = uinf.x; w[o + 2*ncT + cg] = uinf.y; w[o + 3*ncT + cg] = uinf.z;
      w[o + 4*ncT + cg] = w[o + 4*ncT + c0];   // zero-gradient static pressure (subsonic: 1 char. exits)
      w[o + 5*ncT + cg] = nutinf;
    }
  }
}

// batched brick ghost fill: all 6 faces of all bricks are extrapolation
// (their fringes are overset receivers). One launch per pass instead of
// 6*nBricks tiny bcKernel launches.
__global__ void brickBCK(const Blk* __restrict__ bb, int ext, float* __restrict__ w) {
  Blk B = bb[blockIdx.z];
  int face = blockIdx.y;
  int dir = face / 2, side = face % 2;
  int nmDir = B.ni;                       // bricks are cubes
  int na = B.ni + 2*ext;
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= na * na) return;
  int a = -ext + t % na, b = -ext + t / na;
  long o = (long)NV * B.coff, ncT = B.ncT;
  int m0 = side ? (nmDir - 1) : 0;
  for (int g = 1; g <= NG; g++) {
    int mg = side ? (nmDir - 1 + g) : -g;
    long cg, c0;
    if (dir == 0) { cg = cidx(B, mg, a, b); c0 = cidx(B, m0, a, b); }
    else if (dir == 1) { cg = cidx(B, b, mg, a); c0 = cidx(B, b, m0, a); }
    else { cg = cidx(B, a, b, mg); c0 = cidx(B, a, b, m0); }
    for (int v = 0; v < NV; v++) w[o + v*ncT + cg] = w[o + v*ncT + c0];
  }
}

void applyBC(Sim& s) {
  float3 u = make_float3(s.uinf[0], s.uinf[1], s.uinf[2]);
  Forcing F;
  F.blk = s.cfg.fBlk; F.x0 = s.cfg.fX0; F.x1 = s.cfg.fX1; F.amp = s.cfg.fAmp;
  F.freq = s.cfg.fFreq; F.beta = s.cfg.fBeta; F.rand = s.cfg.fRand; F.t = (float)s.time;
  dim3 tb(16, 16);
  int nsp = s.amr.on ? s.amr.nStaticPatch : (int)s.patch.size();
  int nbr = s.brickBlks();
  for (int ext = 0; ext <= NG; ext += NG) {   // pass 1: faces; pass 2: edges/corners
    for (int p = 0; p < nsp; p++) {
      const Patch& P = s.patch[p];
      if (P.type == BC_MATCH) continue;
      const Blk& B = s.blk[P.blk];
      CUCHK(cudaSetDevice(B.dev));
      DevMem& D = s.dev[B.dev];
      dim3 g((P.a1 - P.a0 + 2*ext + 16) / 16, (P.b1 - P.b0 + 2*ext + 16) / 16);
      float umag = sqrtf(s.uinf[0]*s.uinf[0] + s.uinf[1]*s.uinf[1] + s.uinf[2]*s.uinf[2]);
      float3 sinkC = s.rotC.empty() ? make_float3(0.f,0.f,0.f)
                     : make_float3((float)s.rotC[0][0], (float)s.rotC[0][1], (float)s.rotC[0][2]);
      bcKernel<<<g, tb>>>(B, P, ext, F, umag, s.cfg.twall, D.w, D.x, D.y, D.z, u, s.pinf, s.nutinf,
                          s.cfg.hoverSink ? s.sinkQ : 0.f, sinkC);
    }
    if (nbr) {
      int na = s.blk[s.staticBlks()].ni + 2*ext;
      dim3 g((na*na + 255) / 256, 6, nbr);
      brickBCK<<<g, 256>>>(s.amr.dBricks, ext, s.dev[0].w);
    }
    if (ext == 0 && s.ndev > 1) syncAll(s);   // pass 2 may read pass-1 results of other patches
  }
}

// =============================================================== match exchange
__global__ void matchKernel(const MPair* __restrict__ mp, long n, float* __restrict__ w) {
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    MPair m = mp[t];
    #pragma unroll
    for (int v = 0; v < NV; v++) w[m.db + (long)v*m.ds] = w[m.sb + (long)v*m.ss];
  }
}

__global__ void packAddr(const Addr* __restrict__ a, long n, const float* __restrict__ w,
                         float* __restrict__ buf) {
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    Addr A = a[t];
    #pragma unroll
    for (int v = 0; v < NV; v++) buf[t*NV + v] = w[A.b + (long)v*A.s];
  }
}

__global__ void unpackW(const Addr* __restrict__ a, long n, const float* __restrict__ buf,
                        float* __restrict__ w) {
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    Addr A = a[t];
    #pragma unroll
    for (int v = 0; v < NV; v++) w[A.b + (long)v*A.s] = buf[t*NV + v];
  }
}

void matchExchange(Sim& s) {
  for (int d = 0; d < s.ndev; d++) {
    if (!s.mSameN[d]) continue;
    CUCHK(cudaSetDevice(d));
    int nb = (int)std::min((s.mSameN[d] + 255) / 256, (long)65535);
    matchKernel<<<nb, 256>>>(s.mSame[d], s.mSameN[d], s.dev[d].w);
  }
  if (s.mX.empty()) return;
  for (auto& X : s.mX) {
    CUCHK(cudaSetDevice(X.sd));
    int nb = (int)std::min((X.n + 255) / 256, (long)65535);
    packAddr<<<nb, 256>>>(X.src, X.n, s.dev[X.sd].w, X.bs);
  }
  syncAll(s);
  for (auto& X : s.mX)
    CUCHK(cudaMemcpyPeer(X.bd, X.dd, X.bs, X.sd, X.n * NV * 4));
  for (auto& X : s.mX) {
    CUCHK(cudaSetDevice(X.dd));
    int nb = (int)std::min((X.n + 255) / 256, (long)65535);
    unpackW<<<nb, 256>>>(X.dst, X.n, X.bd, s.dev[X.dd].w);
  }
}

// =============================================================== overset exchange (trilinear from donor cell centers)
// Trilinear from the 8 donor cell centers, with KFLOW-style hole-corner masking:
// any donor corner that is not IB_ACTIVE (hole/blanked) is dropped and the remaining
// active-corner weights are renormalized, so we NEVER inject stale hole-cell data.
// A clean donor (all 8 active) has weight-sum 1 exactly -> identical to plain trilinear.
__device__ inline void triInterp(const RecvDon& R, const float* __restrict__ w,
                                 const char* __restrict__ ib, float wi[NV]) {
  float cx[2] = {1.f - R.wx, R.wx}, cy[2] = {1.f - R.wy, R.wy}, cz[2] = {1.f - R.wz, R.wz};
  float cw[8]; long off[8]; float wsum = 0.f; int idx = 0;
  for (int dk = 0; dk < 2; dk++) for (int dj = 0; dj < 2; dj++) for (int di = 0; di < 2; di++, idx++) {
    long o = (long)dk*R.donSK + (long)dj*R.donSJ + (long)di*R.donSI;
    off[idx] = o;
    float cwt = cz[dk]*cy[dj]*cx[di];
    bool active = (ib == nullptr || R.ibB < 0) ? true : (ib[R.ibB + o] == IB_ACTIVE);
    cw[idx] = active ? cwt : 0.f;
    wsum += cw[idx];
  }
  float inv = (wsum > 1e-6f) ? 1.f / wsum : 0.f;
  #pragma unroll
  for (int v = 0; v < NV; v++) {
    long base = R.donB + (long)v * R.donS;
    float acc = 0.f;
    if (inv > 0.f) {
      #pragma unroll
      for (int c = 0; c < 8; c++) acc += cw[c] * w[base + off[c]];
      acc *= inv;
    } else {   // all 8 corners are holes (should not happen): plain unmasked trilinear
      for (int dk = 0; dk < 2; dk++) for (int dj = 0; dj < 2; dj++) for (int di = 0; di < 2; di++)
        acc += cz[dk]*cy[dj]*cx[di] * w[base + (long)dk*R.donSK + (long)dj*R.donSJ + (long)di*R.donSI];
    }
    wi[v] = acc;
  }
  wi[0] = fmaxf(wi[0], 1e-8f); wi[4] = fmaxf(wi[4], 1e-8f);
}

// Catmull-Rom (C1) cubic weights for a point at fraction t in [0,1] between p0 and p1,
// using the 4-point stencil {p_-1, p0, p1, p2}.  Sum of weights = 1.
__device__ inline void catmull4(float t, float w[4]) {
  float t2 = t*t, t3 = t2*t;
  w[0] = -0.5f*t3 + t2 - 0.5f*t;       // p_{-1}
  w[1] =  1.5f*t3 - 2.5f*t2 + 1.f;     // p0
  w[2] = -1.5f*t3 + 2.f*t2 + 0.5f*t;   // p1
  w[3] =  0.5f*t3 - 0.5f*t2;           // p2
}

// tri-cubic (4x4x4) Catmull-Rom interpolation: C1-continuous across donor cell faces,
// so a receiver point sweeping through the donor mesh sees no derivative kinks -> the
// overset interface adds far less spurious n/rev than trilinear.
__device__ inline void triCubic(const RecvDon& R, const float* __restrict__ w, float wi[NV]) {
  float cx[4], cy[4], cz[4];
  catmull4(R.wx, cx); catmull4(R.wy, cy); catmull4(R.wz, cz);
  long si = R.donSI, sj = R.donSJ, sk = R.donSK;
  long oi[4] = {-si, 0, si, 2*si}, oj[4] = {-sj, 0, sj, 2*sj}, ok[4] = {-sk, 0, sk, 2*sk};
  #pragma unroll
  for (int v = 0; v < NV; v++) {
    long base = R.donB + (long)v * R.donS;
    float acc = 0.f, lo = 3.4e38f, hi = -3.4e38f;
    for (int dk = 0; dk < 4; dk++) for (int dj = 0; dj < 4; dj++) for (int di = 0; di < 4; di++) {
      float val = w[base + oi[di] + oj[dj] + ok[dk]];
      acc += cz[dk]*cy[dj]*cx[di] * val;
      // bound over the inner 2x2x2 (the trilinear-clean stencil) for a monotone limiter
      if (di>=1 && di<=2 && dj>=1 && dj<=2 && dk>=1 && dk<=2) { lo = fminf(lo, val); hi = fmaxf(hi, val); }
    }
    wi[v] = fminf(hi, fmaxf(lo, acc));   // clamp cubic to the local range: no overshoot, robust to hole/ghost cells in the outer ring
  }
  wi[0] = fmaxf(wi[0], 1e-8f); wi[4] = fmaxf(wi[4], 1e-8f);
}

__device__ inline void interpDonor(const RecvDon& R, const float* __restrict__ w,
                                   const char* __restrict__ ib, float wi[NV], float cubic) {
  triInterp(R, w, ib, wi);
  if (cubic > 0.f) {   // blend toward the (limited) tri-cubic; both are bounded to the donor 8-cell range
    float wc[NV]; triCubic(R, w, wc);
    #pragma unroll
    for (int v = 0; v < NV; v++) wi[v] += cubic * (wc[v] - wi[v]);
    wi[0] = fmaxf(wi[0], 1e-8f); wi[4] = fmaxf(wi[4], 1e-8f);
  }
}

__device__ inline void storeRecv(long b, int st, const float wi[NV],
                                 float* __restrict__ w, float* __restrict__ q, Thermo th) {
  #pragma unroll
  for (int v = 0; v < NV; v++) w[b + (long)v*st] = wi[v];
  q[b]           = wi[0];
  q[b + (long)st]   = wi[0]*wi[1];
  q[b + 2L*st]      = wi[0]*wi[2];
  q[b + 3L*st]      = wi[0]*wi[3];
  q[b + 4L*st]      = th_E(wi[0], wi[4], 0.5f*wi[0]*(wi[1]*wi[1] + wi[2]*wi[2] + wi[3]*wi[3]), th);
  q[b + 5L*st]      = wi[0]*wi[5];
}

// Conservative-variable path: qi[] are interpolated conserved vars (rho, rho*u.., rho*E, rho*nut).
// Store q directly (discretely consistent with donor conserved state) and derive primitive w.
__device__ inline void storeRecvCons(long b, int st, const float qi[NV],
                                     float* __restrict__ w, float* __restrict__ q, Thermo th) {
  float rho = fmaxf(qi[0], 1e-8f), ri = 1.f / rho;
  float u = qi[1]*ri, v = qi[2]*ri, ww = qi[3]*ri;
  float p = fmaxf(th_p(rho, qi[4] - 0.5f*rho*(u*u + v*v + ww*ww), th), 1e-8f);
  q[b]            = rho;
  q[b + (long)st] = qi[1]; q[b + 2L*st] = qi[2]; q[b + 3L*st] = qi[3];
  q[b + 4L*st]    = qi[4]; q[b + 5L*st] = qi[5];
  w[b]            = rho;
  w[b + (long)st] = u; w[b + 2L*st] = v; w[b + 3L*st] = ww;
  w[b + 4L*st]    = p; w[b + 5L*st] = qi[5]*ri;
}

__global__ void oversetKernel(const Recv* __restrict__ rv, long n,
                              float* __restrict__ w, float* __restrict__ q,
                              const char* __restrict__ ib, Thermo th, float cubic, int cons) {
  const float* src = cons ? q : w;    // interpolate conserved vars (cons) or primitive (default)
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    Recv R = rv[t];
    RecvDon D; D.donB = R.donB; D.donS = R.donS;
    D.donSI = R.donSI; D.donSJ = R.donSJ; D.donSK = R.donSK;
    D.wx = R.wx; D.wy = R.wy; D.wz = R.wz; D.ibB = R.ibB;
    float vi[NV];
    interpDonor(D, src, ib, vi, cubic);
    if (cons) storeRecvCons(R.dstB, R.dstS, vi, w, q, th);
    else      storeRecv    (R.dstB, R.dstS, vi, w, q, th);
  }
}

__global__ void packDon(const RecvDon* __restrict__ dn, long n, const float* __restrict__ w,
                        const float* __restrict__ q, const char* __restrict__ ib,
                        float* __restrict__ buf, float cubic, int cons) {
  const float* src = cons ? q : w;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    float vi[NV];
    interpDonor(dn[t], src, ib, vi, cubic);
    #pragma unroll
    for (int v = 0; v < NV; v++) buf[t*NV + v] = vi[v];
  }
}

__global__ void unpackRecv(const Addr* __restrict__ a, long n, const float* __restrict__ buf,
                           float* __restrict__ w, float* __restrict__ q, Thermo th, int cons) {
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    float vi[NV];
    #pragma unroll
    for (int v = 0; v < NV; v++) vi[v] = buf[t*NV + v];
    if (cons) storeRecvCons(a[t].b, a[t].s, vi, w, q, th);
    else      storeRecv    (a[t].b, a[t].s, vi, w, q, th);
  }
}

void oversetExchange(Sim& s) {
  for (int d = 0; d < s.ndev; d++) {
    if (!s.rSameN[d]) continue;
    CUCHK(cudaSetDevice(d));
    int nb = (int)std::min((s.rSameN[d] + 255) / 256, (long)65535);
    const char* ibMask = s.cfg.oversetHoleMask ? s.dev[d].ib : nullptr;
    oversetKernel<<<nb, 256>>>(s.rSame[d], s.rSameN[d], s.dev[d].w, s.dev[d].q, ibMask, s.thermo, s.cfg.oversetCubic, s.cfg.oversetConservative);
  }
  if (s.rX.empty()) return;
  for (auto& X : s.rX) {
    CUCHK(cudaSetDevice(X.sd));
    int nb = (int)std::min((X.n + 255) / 256, (long)65535);
    packDon<<<nb, 256>>>(X.don, X.n, s.dev[X.sd].w, s.dev[X.sd].q, s.cfg.oversetHoleMask ? s.dev[X.sd].ib : nullptr, X.bs, s.cfg.oversetCubic, s.cfg.oversetConservative);
  }
  syncAll(s);
  for (auto& X : s.rX)
    CUCHK(cudaMemcpyPeer(X.bd, X.dd, X.bs, X.sd, X.n * NV * 4));
  for (auto& X : s.rX) {
    CUCHK(cudaSetDevice(X.dd));
    int nb = (int)std::min((X.n + 255) / 256, (long)65535);
    unpackRecv<<<nb, 256>>>(X.dst, X.n, X.bd, s.dev[X.dd].w, s.dev[X.dd].q, s.thermo, s.cfg.oversetConservative);
  }
}

// interpolate the donor INCREMENT Δq -> receiver Δq (implicit overset boundary, OVERFLOW 2.4d /
// Derlaga 2021). Same Recv geometry + hole-mask as the state exchange, trilinear, but NO
// positivity clamp (increments are signed) and NO prim/cons conversion — Δq has the same
// NV*totC layout as q. Called between point-RB sweeps so the receiver's Δq tracks the donor's
// Δq inside the linear solve: the inter-grid coupling becomes implicit, not lagged one subiter.
__global__ void oversetDqKernel(const Recv* __restrict__ rv, long n,
                                const float* __restrict__ dqsrc, float* __restrict__ dqdst,
                                const char* __restrict__ ib) {
  for (long t = blockIdx.x*(long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x*blockDim.x) {
    Recv R = rv[t];
    float cx[2]={1.f-R.wx,R.wx}, cy[2]={1.f-R.wy,R.wy}, cz[2]={1.f-R.wz,R.wz};
    float cw[8]; long off[8]; float wsum=0.f; int idx=0;
    for (int dk=0;dk<2;dk++) for (int dj=0;dj<2;dj++) for (int di=0;di<2;di++,idx++) {
      long oo=(long)dk*R.donSK + (long)dj*R.donSJ + (long)di*R.donSI; off[idx]=oo;
      float cwt=cz[dk]*cy[dj]*cx[di];
      bool act=(ib==nullptr || R.ibB<0) ? true : (ib[R.ibB+oo]==IB_ACTIVE);
      cw[idx]=act?cwt:0.f; wsum+=cw[idx];
    }
    float inv=(wsum>1e-6f)?1.f/wsum:0.f;
    #pragma unroll
    for (int v=0;v<NV;v++) {
      long base=R.donB+(long)v*R.donS; float acc=0.f;
      if (inv>0.f) { for (int c=0;c<8;c++) acc+=cw[c]*dqsrc[base+off[c]]; acc*=inv; }
      else for (int dk=0;dk<2;dk++) for (int dj=0;dj<2;dj++) for (int di=0;di<2;di++)
        acc+=cz[dk]*cy[dj]*cx[di]*dqsrc[base+(long)dk*R.donSK+(long)dj*R.donSJ+(long)di*R.donSI];
      dqdst[R.dstB+(long)v*R.dstS]=acc;
    }
  }
}

void oversetExchangeDq(Sim& s) {   // single-GPU (rSame) path; cross-device (rX) omitted — runs are 1 GPU
  for (int d = 0; d < s.ndev; d++) {
    if (!s.rSameN[d]) continue;
    CUCHK(cudaSetDevice(d));
    int nb = (int)std::min((s.rSameN[d] + 255) / 256, (long)65535);
    const char* ibMask = s.cfg.oversetHoleMask ? s.dev[d].ib : nullptr;
    oversetDqKernel<<<nb, 256>>>(s.rSame[d], s.rSameN[d], s.dev[d].dq, s.dev[d].dq, ibMask);
  }
}

// copy Δq into MATCH ghosts (same MPair list as the state exchange — matchKernel works on any
// NV-slab array). With overset_implicit the point-RB stencil includes IB_RECV neighbors, and
// match ghosts are IB_RECV by default, so this implicitly couples block seams (incl. the
// PERIODIC seam of rotating O-grids). Cylinder validation: dual-time iteration error
// concentrates at the seam where the implicit operator is cut (2x wall-p spike, mode-1,
// 1/rev grid-locked force, scales with under-convergence) — this exchange closes the cut.
__global__ void matchDqK(const MPair* __restrict__ mp, long n, float* __restrict__ dq, float scale,
                         float* __restrict__ redf) {
  for (long t = blockIdx.x*(long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x*blockDim.x) {
    MPair m = mp[t];
    #pragma unroll
    for (int v = 0; v < NV; v++) {
      float sv = dq[m.sb + (long)v*m.ss];
      if (redf) atomicMax((int*)redf, __float_as_int(fabsf(sv)));   // DIAG: max |source dq|
      dq[m.db + (long)v*m.ds] = scale * sv;
    }
  }
}
void matchExchangeDq(Sim& s) {     // single-GPU (mSame) path; cross-device (mX) omitted
  for (int d = 0; d < s.ndev; d++) {
    if (!s.mSameN[d]) continue;
    CUCHK(cudaSetDevice(d));
    int nb = (int)std::min((s.mSameN[d] + 255) / 256, (long)65535);
    matchDqK<<<nb, 256>>>(s.mSame[d], s.mSameN[d], s.dev[d].dq, 1.0f, nullptr);
  }
}

// =============================================================== BC reverse-mode adjoint (face patches)
// transpose of the ghost = B(interior) map, folding ghost W-bar into the interior source
// cells' W-bar. wall/symmetry are linear (analytic); farfield (Riemann) is nonlinear ->
// local FD of the 6x6 ghost/interior map. Face patches only (corner/edge coupling omitted:
// it perturbs only the residual of cells at the very domain corners).
__device__ inline void farfieldGhost(const float Wi[NV], float nx, float ny, float nz,
                                     float3 uinf, float pinf, float nutinf, float Wg[NV]) {
  float ri=Wi[0], ui=Wi[1], vi=Wi[2], wi=Wi[3], pi2=Wi[4], nti=Wi[5];
  float ci=sqrtf(GAM*pi2/ri);
  float uni=ui*nx+vi*ny+wi*nz, unf=uinf.x*nx+uinf.y*ny+uinf.z*nz;
  float rb,ub,vb,wb,pb,nb2;
  if(uni>=ci){ rb=ri;ub=ui;vb=vi;wb=wi;pb=pi2;nb2=nti; }
  else if(unf<=-1.f){ rb=1.f;ub=uinf.x;vb=uinf.y;wb=uinf.z;pb=pinf;nb2=nutinf; }
  else{ float Rp=uni+2.f*ci/GM1, Rm=unf-2.f/GM1;
    float unb=0.5f*(Rp+Rm), cb=0.25f*GM1*(Rp-Rm), sent, unref;
    if(unb>0.f){ sent=pi2/powf(ri,GAM); ub=ui;vb=vi;wb=wi; unref=uni; nb2=nti; }
    else       { sent=pinf; ub=uinf.x;vb=uinf.y;wb=uinf.z; unref=unf; nb2=nutinf; }
    ub+=(unb-unref)*nx; vb+=(unb-unref)*ny; wb+=(unb-unref)*nz;
    rb=powf(cb*cb/(GAM*sent),1.f/GM1); pb=rb*cb*cb/GAM; }
  Wg[0]=rb;Wg[1]=ub;Wg[2]=vb;Wg[3]=wb;Wg[4]=pb;Wg[5]=nb2;
}

__global__ void bcJTxK(Blk B, Patch P, float twall, const float* __restrict__ w,
                       const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                       float3 uinf, float pinf, float nutinf, float* __restrict__ wbar) {
  int na=P.a1-P.a0+1, nb=P.b1-P.b0+1;
  int ta=blockIdx.x*blockDim.x+threadIdx.x, tb=blockIdx.y*blockDim.y+threadIdx.y;
  if(ta>=na||tb>=nb) return;
  int a=P.a0+ta, b=P.b0+tb;
  int dir=P.face/2, side=P.face%2, nmDir=(dir==0)?B.ni:(dir==1)?B.nj:B.nk;
  int naDir,nbDir; if(dir==0){naDir=B.nj;nbDir=B.nk;} else if(dir==1){naDir=B.nk;nbDir=B.ni;} else {naDir=B.ni;nbDir=B.nj;}
  long o=(long)NV*B.coff, ncT=B.ncT;
  float S[3],C[3]; int fpl=side?nmDir:0;
  int aN=min(max(a,0),naDir-1), bN=min(max(b,0),nbDir-1);
  if(dir==0)faceI(B,x,y,z,fpl,aN,bN,S,C); else if(dir==1)faceJ(B,x,y,z,bN,fpl,aN,S,C); else faceK(B,x,y,z,aN,bN,fpl,S,C);
  float sgn=side?1.f:-1.f, amag=sqrtf(S[0]*S[0]+S[1]*S[1]+S[2]*S[2])+1e-30f;
  float nx=sgn*S[0]/amag, ny=sgn*S[1]/amag, nz=sgn*S[2]/amag;
  for(int g=1;g<=NG;g++){
    int mg=side?(nmDir-1+g):-g, mi=side?(nmDir-g):(g-1), m0=side?(nmDir-1):0;
    long cg=cellFromFace(B,P.face,mg,a,b), cm=cellFromFace(B,P.face,mi,a,b), c0=cellFromFace(B,P.face,m0,a,b);
    float gb[NV]; for(int v=0;v<NV;v++) gb[v]=wbar[o+v*ncT+cg];
    if(P.type==BC_WALL){
      atomicAdd(&wbar[o+0*ncT+cm], gb[0]);       // rho: +1  (adiabatic)
      atomicAdd(&wbar[o+1*ncT+cm], -gb[1]);      // u,v,w: -1 (no-slip mirror, static wall)
      atomicAdd(&wbar[o+2*ncT+cm], -gb[2]);
      atomicAdd(&wbar[o+3*ncT+cm], -gb[3]);
      atomicAdd(&wbar[o+4*ncT+cm], gb[4]);       // p: +1
      atomicAdd(&wbar[o+5*ncT+cm], -gb[5]);      // nut: -1
    } else if(P.type==BC_SYMM || P.type==BC_SLIPWALL){
      atomicAdd(&wbar[o+0*ncT+cm], gb[0]); atomicAdd(&wbar[o+4*ncT+cm], gb[4]); atomicAdd(&wbar[o+5*ncT+cm], gb[5]);
      float d=gb[1]*nx+gb[2]*ny+gb[3]*nz;        // R=I-2nn^T is symmetric -> apply to ghost vel adjoint
      atomicAdd(&wbar[o+1*ncT+cm], gb[1]-2.f*d*nx);
      atomicAdd(&wbar[o+2*ncT+cm], gb[2]-2.f*d*ny);
      atomicAdd(&wbar[o+3*ncT+cm], gb[3]-2.f*d*nz);
    } else if(P.type==BC_FARF){
      float Wi[NV]; for(int v=0;v<NV;v++) Wi[v]=w[o+v*ncT+c0];
      float Wp[NV],Wm[NV];
      for(int k=0;k<NV;k++){ float e=1e-3f*fmaxf(fabsf(Wi[k]),1e-3f), sv=Wi[k];
        Wi[k]=sv+e; farfieldGhost(Wi,nx,ny,nz,uinf,pinf,nutinf,Wp);
        Wi[k]=sv-e; farfieldGhost(Wi,nx,ny,nz,uinf,pinf,nutinf,Wm); Wi[k]=sv;
        float acc=0; for(int m=0;m<NV;m++) acc+=(Wp[m]-Wm[m])*gb[m];
        atomicAdd(&wbar[o+k*ncT+c0], acc/(2.f*e)); }
    } else if(P.type==BC_EXTRAP||P.type==BC_OVERSET||P.type==BC_SUPOUT){
      for(int v=0;v<NV;v++) atomicAdd(&wbar[o+v*ncT+c0], gb[v]);
    } else if(P.type==BC_PRESOUT){   // p ghost = 2*pinf - p_int (d/dp_int = -1); rest zero-gradient
      for(int v=0;v<NV;v++){ if(v==4) atomicAdd(&wbar[o+v*ncT+c0], -gb[v]); else atomicAdd(&wbar[o+v*ncT+c0], gb[v]); }
    } else if(P.type==BC_VELIN){     // only p ghost = p_int depends on interior; rho/vel/nut are fixed
      atomicAdd(&wbar[o+4*ncT+c0], gb[4]);
    } // BC_SUPINF: ghost is freestream constant -> no interior dependence
  }
}

void bcFluxJTx(Sim& s, float* wbar) {
  float3 u=make_float3(s.uinf[0],s.uinf[1],s.uinf[2]);
  int nsp=(int)s.patch.size();
  for(int p=0;p<nsp;p++){ const Patch& P=s.patch[p];
    if(P.type==BC_MATCH) continue;
    const Blk& B=s.blk[P.blk]; CUCHK(cudaSetDevice(B.dev)); DevMem& D=s.dev[B.dev];
    dim3 tb(16,16), g((P.a1-P.a0+16)/16,(P.b1-P.b0+16)/16);
    bcJTxK<<<g,tb>>>(B,P,s.cfg.twall,D.w,D.x,D.y,D.z,u,s.pinf,s.nutinf,wbar);
  }
}
