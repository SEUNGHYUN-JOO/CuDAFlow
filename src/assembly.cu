// GPU overset assembly (single device): hole cutting, fringe marking, donor
// search (Newton walk on the dual grid) and receiver-list construction run
// entirely on the GPU, so moving-grid / AMR reconnection costs milliseconds.
#include "common.h"
#include "metrics.cuh"

void amrBlank(Sim& s);   // amr.cu (no-op when AMR off)

#define BINN 48
#define BIN3 (BINN*BINN*BINN)

// ---------------- float atomic min/max (order-preserving int mapping) ----------------
__device__ inline int fkey(float f) { int i = __float_as_int(f); return (i >= 0) ? i : (i ^ 0x7fffffff); }
__device__ inline void atomicMinF(int* a, float v) { atomicMin(a, fkey(v)); }
__device__ inline void atomicMaxF(int* a, float v) { atomicMax(a, fkey(v)); }
static inline int fkeyHost(float f) { int i; memcpy(&i, &f, 4); return (i >= 0) ? i : (i ^ 0x7fffffff); }
static inline float unkey(int i) { int j = (i >= 0) ? i : (i ^ 0x7fffffff); float f; memcpy(&f, &j, 4); return f; }

// ================================================================ iblank kernels
__global__ void resetIbK(Blk B, char* ib) {
  for (long c = blockIdx.x * (long)blockDim.x + threadIdx.x; c < B.ncT; c += (long)gridDim.x * blockDim.x)
    ib[B.coff + c] = IB_RECV;
  // interior pass below overwrites
}
__global__ void resetIbIntK(Blk B, char* ib) {
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    ib[B.coff + cidx(B, i, j, k)] = IB_ACTIVE;
  }
}

// wall faces of one patch -> concatenated arrays (centers + inward normals)
__global__ void wallFaceK(Blk B, Patch P, const float* x, const float* y, const float* z,
                          float3* wfC, float3* wfN, int base) {
  int na = P.a1 - P.a0 + 1, nb = P.b1 - P.b0 + 1;
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= na * nb) return;
  int a = P.a0 + t % na, b = P.b0 + t / na;
  int dir = P.face / 2, side = P.face % 2;
  int fpl = side ? ((dir == 0) ? B.ni : (dir == 1) ? B.nj : B.nk) : 0;
  float sgn = side ? -1.f : 1.f;
  float S[3], C[3];
  if (dir == 0) faceI(B, x, y, z, fpl, a, b, S, C);
  else if (dir == 1) faceJ(B, x, y, z, b, fpl, a, S, C);
  else faceK(B, x, y, z, a, b, fpl, S, C);
  float m = sqrtf(S[0]*S[0] + S[1]*S[1] + S[2]*S[2]) + 1e-30f;
  wfC[base + t] = make_float3(C[0], C[1], C[2]);
  wfN[base + t] = make_float3(sgn*S[0]/m, sgn*S[1]/m, sgn*S[2]/m);
}

// hole cut: blank cells of B inside the body defined by faces [base, base+nw)
__global__ void holeCutK(Blk B, const float* x, const float* y, const float* z,
                         const float3* wfC, const float3* wfN, int base, int nw,
                         float holeOff, char* ib, float3 wbb0, float3 wbb1) {
  __shared__ float3 tc[128], tn[128];
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x;
       t < ((n + blockDim.x - 1) / blockDim.x) * blockDim.x; t += (long)gridDim.x * blockDim.x) {
    bool live = t < n;
    float cx = 0, cy = 0, cz = 0;
    int i = 0, j = 0, k = 0;
    if (live) {
      i = t % B.ni; j = (t / B.ni) % B.nj; k = t / ((long)B.ni * B.nj);
      float C[3];
      cellCenter(B, x, y, z, i, j, k, C);
      cx = C[0]; cy = C[1]; cz = C[2];
      // only cells inside the body's (padded) wall bbox are hole candidates;
      // this prevents open-surface blocks (split blade: tube + caps) from
      // spuriously blanking the half-space beyond their open ends.
      float pad = holeOff + 1e-6f;
      if (cx < wbb0.x-pad || cx > wbb1.x+pad || cy < wbb0.y-pad ||
          cy > wbb1.y+pad || cz < wbb0.z-pad || cz > wbb1.z+pad) live = false;
    }
    float dmin = 3.4e38f; float3 bc{}, bn{};
    for (int b0 = 0; b0 < nw; b0 += 128) {
      int m = min(128, nw - b0);
      if (threadIdx.x < (unsigned)m) { tc[threadIdx.x] = wfC[base + b0 + threadIdx.x]; tn[threadIdx.x] = wfN[base + b0 + threadIdx.x]; }
      __syncthreads();
      if (live) for (int p = 0; p < m; p++) {
        float dx = cx - tc[p].x, dy = cy - tc[p].y, dz = cz - tc[p].z;
        float d2 = dx*dx + dy*dy + dz*dz;
        if (d2 < dmin) { dmin = d2; bc = tc[p]; bn = tn[p]; }
      }
      __syncthreads();
    }
    if (live) {
      float dot = (cx - bc.x)*bn.x + (cy - bc.y)*bn.y + (cz - bc.z)*bn.z;
      if (dot < holeOff) ib[B.coff + cidx(B, i, j, k)] = IB_HOLE;
    }
  }
}

// fringe layer `lay`: active cells adjacent to holes / previous layer
__global__ void fringeK(Blk B, char* ib, int lay) {
  long n = (long)B.ni * B.nj * B.nk;
  long sd[3] = {1, B.nit, (long)B.nit * B.njt};
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = B.coff + cidx(B, i, j, k);
    if (ib[c] != IB_ACTIVE) continue;
    for (int d = 0; d < 3; d++) for (int pm = -1; pm <= 1; pm += 2) {
      char v = ib[c + pm * sd[d]];
      if (v == IB_HOLE || (lay > 0 && v == (char)(100 + lay - 1))) { ib[c] = (char)(100 + lay); return; }
    }
  }
}
__global__ void mapLayersK(Blk B, char* ib) {
  for (long c = blockIdx.x * (long)blockDim.x + threadIdx.x; c < B.ncT; c += (long)gridDim.x * blockDim.x)
    if (ib[B.coff + c] >= 100) ib[B.coff + c] = IB_RECV;
}

__global__ void patchFringeK(Blk B, Patch P, char* ib) {
  int na = P.a1 - P.a0 + 1, nb = P.b1 - P.b0 + 1;
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= na * nb) return;
  int a = P.a0 + t % na, b = P.b0 + t / na;
  int dir = P.face / 2, side = P.face % 2;
  int nmDir = (dir == 0) ? B.ni : (dir == 1) ? B.nj : B.nk;
  for (int g = 0; g < NG; g++) {
    int m = side ? (nmDir - 1 - g) : g;
    long c;
    if (dir == 0) c = cidx(B, m, a, b);
    else if (dir == 1) c = cidx(B, b, m, a);
    else c = cidx(B, a, b, m);
    if (ib[B.coff + c] == IB_ACTIVE) ib[B.coff + c] = IB_RECV;
  }
}

// receiver compaction
__global__ void compactK(Blk B, int id, const char* ib, const float* x, const float* y, const float* z,
                         Recv* rec, float3* rpos, int* rblk, int* cnt, long maxRecv) {
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = cidx(B, i, j, k);
    if (ib[B.coff + c] != IB_RECV) continue;
    int idx = atomicAdd(cnt, 1);
    if (idx >= maxRecv) continue;
    float C[3];
    cellCenter(B, x, y, z, i, j, k, C);
    rec[idx].dstB = (long)NV * B.coff + c;
    rec[idx].dstS = (int)B.ncT;
    rpos[idx] = make_float3(C[0], C[1], C[2]);
    rblk[idx] = id;
  }
}

// ================================================================ donor machinery
__global__ void bboxK(Blk B, const float* x, const float* y, const float* z, int* bb) {
  long n = (long)B.niN * B.njN * B.nkN;
  float mn[3] = {3.4e38f, 3.4e38f, 3.4e38f}, mx[3] = {-3.4e38f, -3.4e38f, -3.4e38f};
  for (long p = blockIdx.x * (long)blockDim.x + threadIdx.x; p < n; p += (long)gridDim.x * blockDim.x) {
    long q = B.noff + p;
    mn[0] = fminf(mn[0], x[q]); mx[0] = fmaxf(mx[0], x[q]);
    mn[1] = fminf(mn[1], y[q]); mx[1] = fmaxf(mx[1], y[q]);
    mn[2] = fminf(mn[2], z[q]); mx[2] = fmaxf(mx[2], z[q]);
  }
  for (int m = 0; m < 3; m++) { atomicMinF(&bb[m], mn[m]); atomicMaxF(&bb[3 + m], mx[m]); }
}

__global__ void binK(DonorBlk DB, const float* x, const float* y, const float* z, int* bins) {
  const Blk B = DB.B;
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    float C[3];
    cellCenter(B, x, y, z, i, j, k, C);
    int idc[3];
    for (int m = 0; m < 3; m++) {
      float ext = DB.bb1[m] - DB.bb0[m] + 1e-30f;
      idc[m] = max(0, min(BINN - 1, (int)((C[m] - DB.bb0[m]) / ext * BINN)));
    }
    bins[DB.binOff + ((long)idc[2]*BINN + idc[1])*BINN + idc[0]] = (int)t;
  }
}

__device__ bool newtonSTUf(const float P[8][3], const float3 p, float& s, float& t, float& u) {
  s = t = u = 0.5f;
  for (int it = 0; it < 15; it++) {
    float w[8] = { (1-s)*(1-t)*(1-u), s*(1-t)*(1-u), (1-s)*t*(1-u), s*t*(1-u),
                   (1-s)*(1-t)*u,     s*(1-t)*u,     (1-s)*t*u,     s*t*u };
    float ws[8] = { -(1-t)*(1-u), (1-t)*(1-u), -t*(1-u), t*(1-u), -(1-t)*u, (1-t)*u, -t*u, t*u };
    float wt[8] = { -(1-s)*(1-u), -s*(1-u), (1-s)*(1-u), s*(1-u), -(1-s)*u, -s*u, (1-s)*u, s*u };
    float wu[8] = { -(1-s)*(1-t), -s*(1-t), -(1-s)*t, -s*t, (1-s)*(1-t), s*(1-t), (1-s)*t, s*t };
    float F[3] = {-p.x, -p.y, -p.z}, Js[3] = {0,0,0}, Jt[3] = {0,0,0}, Ju[3] = {0,0,0};
    #pragma unroll
    for (int c = 0; c < 8; c++)
      #pragma unroll
      for (int m = 0; m < 3; m++) {
        F[m] += w[c]*P[c][m]; Js[m] += ws[c]*P[c][m]; Jt[m] += wt[c]*P[c][m]; Ju[m] += wu[c]*P[c][m];
      }
    float det = Js[0]*(Jt[1]*Ju[2]-Jt[2]*Ju[1]) - Jt[0]*(Js[1]*Ju[2]-Js[2]*Ju[1]) + Ju[0]*(Js[1]*Jt[2]-Js[2]*Jt[1]);
    if (fabsf(det) < 1e-30f) return false;
    float di = 1.f/det;
    float ds = -( F[0]*(Jt[1]*Ju[2]-Jt[2]*Ju[1]) - Jt[0]*(F[1]*Ju[2]-F[2]*Ju[1]) + Ju[0]*(F[1]*Jt[2]-F[2]*Jt[1]) )*di;
    float dt = -( Js[0]*(F[1]*Ju[2]-F[2]*Ju[1]) - F[0]*(Js[1]*Ju[2]-Js[2]*Ju[1]) + Ju[0]*(Js[1]*F[2]-Js[2]*F[1]) )*di;
    float du = -( Js[0]*(Jt[1]*F[2]-Jt[2]*F[1]) - Jt[0]*(Js[1]*F[2]-Js[2]*F[1]) + F[0]*(Js[1]*Jt[2]-Js[2]*Jt[1]) )*di;
    s += ds; t += dt; u += du;
    if (fabsf(ds) + fabsf(dt) + fabsf(du) < 1e-6f) break;
    if (fabsf(s) + fabsf(t) + fabsf(u) > 100.f) break;
  }
  return true;
}

__device__ bool walkSearchD(const DonorBlk& DB, const int* bins,
                            const float* x, const float* y, const float* z, const float3 p,
                            int& io, int& jo, int& ko, float& so, float& to, float& uo,
                            bool failsafe = false) {
  const Blk B = DB.B;
  int n[3] = {B.ni, B.nj, B.nk};
  int nd[3];
  for (int m = 0; m < 3; m++) { nd[m] = DB.per[m] ? n[m] : n[m]-1; if (nd[m] < 1) return false; }
  if (p.x < DB.bb0[0] || p.x > DB.bb1[0] || p.y < DB.bb0[1] || p.y > DB.bb1[1] ||
      p.z < DB.bb0[2] || p.z > DB.bb1[2]) return false;
  float pp[3] = {p.x, p.y, p.z};
  int c3[3];
  if (DB.binOff < 0) {   // Cartesian brick: analytic seed from normalized bbox coords
    float nn3[3] = {(float)B.ni, (float)B.nj, (float)B.nk};
    for (int m = 0; m < 3; m++) {
      float ext = DB.bb1[m] - DB.bb0[m] + 1e-30f;
      c3[m] = max(0, min((int)nn3[m] - 1, (int)((pp[m] - DB.bb0[m]) / ext * nn3[m])));
    }
  } else {
    int idc[3];
    for (int m = 0; m < 3; m++) {
      float ext = DB.bb1[m] - DB.bb0[m] + 1e-30f;
      idc[m] = max(0, min(BINN - 1, (int)((pp[m] - DB.bb0[m]) / ext * BINN)));
    }
    int seed = -1;
    for (int rad = 0; rad < 5 && seed < 0; rad++)
      for (int dk = -rad; dk <= rad && seed < 0; dk++)
        for (int dj = -rad; dj <= rad && seed < 0; dj++)
          for (int di = -rad; di <= rad && seed < 0; di++) {
            int bi = idc[0]+di, bj = idc[1]+dj, bk = idc[2]+dk;
            if (bi < 0 || bj < 0 || bk < 0 || bi >= BINN || bj >= BINN || bk >= BINN) continue;
            int v = bins[DB.binOff + ((long)bk*BINN + bj)*BINN + bi];
            if (v >= 0) seed = v;
          }
    if (seed < 0) return false;
    c3[0] = seed % B.ni; c3[1] = (seed / B.ni) % B.nj; c3[2] = seed / (B.ni * B.nj);
  }
  for (int m = 0; m < 3; m++) c3[m] = min(c3[m], nd[m]-1);
  int stuck = 0;
  for (int hop = 0; hop < 200; hop++) {
    float P[8][3];
    for (int c = 0; c < 8; c++) {
      int ii = c3[0] + (c & 1), jj = c3[1] + ((c >> 1) & 1), kk = c3[2] + ((c >> 2) & 1);
      if (DB.per[0]) ii %= n[0];
      if (DB.per[1]) jj %= n[1];
      if (DB.per[2]) kk %= n[2];
      float C[3];
      cellCenter(B, x, y, z, ii, jj, kk, C);
      P[c][0] = C[0]; P[c][1] = C[1]; P[c][2] = C[2];
    }
    float st, tt, ut;
    if (!newtonSTUf(P, p, st, tt, ut)) { if (failsafe) break; return false; }
    const float tol = 0.02f;
    if (st > -tol && st < 1+tol && tt > -tol && tt < 1+tol && ut > -tol && ut < 1+tol) {
      io = c3[0]; jo = c3[1]; ko = c3[2];
      so = fminf(1.f, fmaxf(0.f, st));
      to = fminf(1.f, fmaxf(0.f, tt));
      uo = fminf(1.f, fmaxf(0.f, ut));
      return true;
    }
    float stu[3] = {st, tt, ut};
    int moved = 0;
    for (int m = 0; m < 3; m++) {
      int d = (int)floorf(stu[m]);
      d = max(-8, min(8, d));
      int nn;
      if (DB.per[m]) nn = ((c3[m] + d) % nd[m] + nd[m]) % nd[m];
      else nn = max(0, min(nd[m]-1, c3[m] + d));
      if (nn != c3[m]) moved = 1;
      c3[m] = nn;
    }
    if (!moved) { if (++stuck > 1) { if (failsafe) break; return false; } }
    else stuck = 0;
  }
  if (failsafe) {   // no containing cell within the block -> nearest cell reached (clamped fractional coords)
    io = c3[0]; jo = c3[1]; ko = c3[2];
    float P[8][3];
    for (int c = 0; c < 8; c++) {
      int ii = c3[0] + (c & 1), jj = c3[1] + ((c >> 1) & 1), kk = c3[2] + ((c >> 2) & 1);
      if (DB.per[0]) ii %= n[0]; if (DB.per[1]) jj %= n[1]; if (DB.per[2]) kk %= n[2];
      float C[3]; cellCenter(B, x, y, z, ii, jj, kk, C); P[c][0]=C[0]; P[c][1]=C[1]; P[c][2]=C[2];
    }
    float st, tt, ut;
    if (newtonSTUf(P, p, st, tt, ut)) {
      so = fminf(1.f, fmaxf(0.f, st)); to = fminf(1.f, fmaxf(0.f, tt)); uo = fminf(1.f, fmaxf(0.f, ut));
    } else { so = to = uo = 0.5f; }
    return true;
  }
  return false;
}

__global__ void donorK(const DonorBlk* dblks, int nd2, const int* bins,
                       const float* x, const float* y, const float* z, const char* ib,
                       Recv* rec, const float3* rpos, const int* rblk, long nRecv, int* orph,
                       int cleanPref) {
  for (long r = blockIdx.x * (long)blockDim.x + threadIdx.x; r < nRecv; r += (long)gridDim.x * blockDim.x) {
    float3 p = rpos[r];
    int me = rblk[r];
    int bi = -1, di2 = 0, dj2 = 0, dk2 = 0; float ds = 0, dt = 0, du = 0;
    float bestVol = 3.4e38f; int bestClean = 0;
    for (int d = 0; d < nd2; d++) {
      if (dblks[d].id == me) continue;
      const DonorBlk DB = dblks[d];
      int ii, jj, kk; float st, tt, ut;
      if (!walkSearchD(DB, bins, x, y, z, p, ii, jj, kk, st, tt, ut)) continue;
      const Blk B = DB.B;
      int nb3[3] = {B.ni, B.nj, B.nk};
      int clean = 1;
      for (int cc = 0; cc < 8; cc++) {
        int i2 = ii + (cc&1), j2 = jj + ((cc>>1)&1), k2 = kk + ((cc>>2)&1);
        if (DB.per[0]) i2 %= nb3[0];
        if (DB.per[1]) j2 %= nb3[1];
        if (DB.per[2]) k2 %= nb3[2];
        if (ib[B.coff + cidx(B, i2, j2, k2)] != IB_ACTIVE) { clean = 0; break; }
      }
      // With hole-masking on, a "dirty" donor still interpolates cleanly, so the clean
      // preference is optional. Disabling it makes donor choice depend only on geometry
      // (smallest cell), which is temporally stable -> no donor "flip" as the blade sweeps
      // hole boundaries (the 4/rev culprit). cleanPref=0 -> pick smallest-vol containing cell.
      if (!cleanPref) clean = 0;
      float C0[3], C7[3];
      cellCenter(B, x, y, z, ii, jj, kk, C0);
      int i7 = ii+1, j7 = jj+1, k7 = kk+1;
      if (DB.per[0]) i7 %= nb3[0];
      if (DB.per[1]) j7 %= nb3[1];
      if (DB.per[2]) k7 %= nb3[2];
      cellCenter(B, x, y, z, i7, j7, k7, C7);
      float dx = C7[0]-C0[0], dy = C7[1]-C0[1], dz = C7[2]-C0[2];
      float vol = fabsf(dx*dy*dz) + fabsf(dx) + fabsf(dy) + fabsf(dz) + 1e-30f;
      if (clean > bestClean || (clean == bestClean && vol < bestVol)) {
        bestClean = clean; bestVol = vol;
        bi = d; di2 = ii; dj2 = jj; dk2 = kk; ds = st; dt = tt; du = ut;
      }
    }
    if (bi < 0) {   // failsafe: no containing cell -> nearest valid donor (never orphan a fringe)
      float bestD = 3.4e38f;
      for (int d = 0; d < nd2; d++) {
        if (dblks[d].id == me) continue;
        const DonorBlk DB = dblks[d];
        int ii, jj, kk; float st, tt, ut;
        if (!walkSearchD(DB, bins, x, y, z, p, ii, jj, kk, st, tt, ut, true)) continue;
        const Blk B = DB.B;
        float Cc[3]; cellCenter(B, x, y, z, ii, jj, kk, Cc);
        float dx = Cc[0]-p.x, dy = Cc[1]-p.y, dz = Cc[2]-p.z, dd = dx*dx + dy*dy + dz*dz;
        if (dd < bestD) { bestD = dd; bi = d; di2 = ii; dj2 = jj; dk2 = kk; ds = st; dt = tt; du = ut; }
      }
    }
    Recv R = rec[r];
    if (bi < 0) {
      atomicAdd(orph, 1);
      R.donB = R.dstB; R.donS = R.dstS;
      R.donSI = 1; R.donSJ = 1; R.donSK = 1;   // degenerate self-copy (should not happen with failsafe)
      R.wx = R.wy = R.wz = 0.f;
      R.ibB = -1;                              // sentinel: skip hole masking on self-copy
    } else {
      const Blk D = dblks[bi].B;
      long sj = D.nit, sk = (long)D.nit * D.njt;
      R.donB = (long)NV * D.coff + cidx(D, di2, dj2, dk2);
      R.donS = (int)D.ncT;
      R.donSI = (dblks[bi].per[0] && di2 == D.ni-1) ? (1 - D.ni) : 1;
      R.donSJ = (int)((dblks[bi].per[1] && dj2 == D.nj-1) ? (1 - D.nj)*sj : sj);
      R.donSK = (int)((dblks[bi].per[2] && dk2 == D.nk-1) ? (1 - D.nk)*sk : sk);
      R.wx = ds; R.wy = dt; R.wz = du;
      R.ibB = (long)D.coff + cidx(D, di2, dj2, dk2);   // donor base cell for hole-corner masking
    }
    rec[r] = R;
  }
}

// implicit hole cutting: an ACTIVE cell yields to a FINER overlapping
// cell in another grid (finest cell wins). Marks such cells so the coarse background
// over the fine near-body mesh interpolates from it (eliminates double-solving).
__global__ void ihcMarkK(Blk B, int myid, const DonorBlk* dblks, int nd2, const int* bins,
                         const float* x, const float* y, const float* z,
                         const float* vol, const char* ib, char* mark,
                         float ratioOn, float ratioHold, const char* ibPrev) {
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = cidx(B, i, j, k);
    if (ib[B.coff + c] != IB_ACTIVE) continue;          // holes/existing receivers unchanged
    // fringe hysteresis: hold a cell that was a receiver last step (looser threshold) so the
    // fringe is stable as the mesh moves; a new cell needs a clearly finer donor to be marked
    float thr = (ibPrev && ibPrev[B.coff + c] == IB_RECV) ? ratioHold : ratioOn;
    float myVol = vol[B.coff + c];
    float C[3]; cellCenter(B, x, y, z, i, j, k, C);
    float3 p = make_float3(C[0], C[1], C[2]);
    for (int d = 0; d < nd2; d++) {
      if (dblks[d].id == myid) continue;
      const DonorBlk DB = dblks[d];
      int ii, jj, kk; float st, tt, ut;
      if (!walkSearchD(DB, bins, x, y, z, p, ii, jj, kk, st, tt, ut)) continue;
      const Blk D = DB.B;
      long dc = cidx(D, ii, jj, kk);
      if (ib[D.coff + dc] == IB_HOLE) continue;          // donor must carry data
      if (vol[D.coff + dc] < thr * myVol) { mark[B.coff + c] = 1; break; }  // finer donor (hysteresis-gated)
    }
  }
}
__global__ void applyMarkK(Blk B, char* ib, const char* mark) {
  for (long c = blockIdx.x * (long)blockDim.x + threadIdx.x; c < B.ncT; c += (long)gridDim.x * blockDim.x)
    if (mark[B.coff + c] && ib[B.coff + c] == IB_ACTIVE) ib[B.coff + c] = IB_RECV;
}

// ================================================================ host orchestration
static inline int gsz(long n) { return (int)std::min((n + 255) / 256, (long)65535); }

void gpuAsmInit(Sim& s) {
  auto& A = s.ga;
  if (A.inited) return;
  A.inited = 1;
  CUCHK(cudaSetDevice(0));
  A.maxRecv = s.dev[0].totC / 4 + 65536;
  CUCHK(cudaMalloc(&A.rec, A.maxRecv * sizeof(Recv)));
  CUCHK(cudaMalloc(&A.rpos, A.maxRecv * sizeof(float3)));
  CUCHK(cudaMalloc(&A.rblk, A.maxRecv * sizeof(int)));
  CUCHK(cudaMalloc(&A.cnt, 2 * sizeof(int)));
  // wall faces: static per-block counts from patches
  int nblkMax = (int)s.blk.size() + (s.cfg.amr ? s.cfg.maxBricks : 0);
  A.wfOff.assign(nblkMax + 1, 0);
  A.wfCnt.assign(nblkMax, 0);
  long tot = 0;
  for (auto& P : s.patch)
    if (P.type == BC_WALL || P.type == BC_SLIPWALL) A.wfCnt[P.blk] += (long)(P.a1 - P.a0 + 1) * (P.b1 - P.b0 + 1);
  for (int b = 0; b < nblkMax; b++) A.wfOff[b + 1] = A.wfOff[b] + A.wfCnt[b];
  tot = A.wfOff[nblkMax];
  if (tot) {
    CUCHK(cudaMalloc(&A.wfC, tot * sizeof(float3)));
    CUCHK(cudaMalloc(&A.wfN, tot * sizeof(float3)));
  }
  // donor descriptors for all possible blocks; walk-seed bins only for the
  // static (curvilinear) blocks — Cartesian bricks use analytic seeds
  CUCHK(cudaMalloc(&A.dblks, nblkMax * sizeof(DonorBlk)));
  A.nDon = (int)s.blk.size();          // static count at init = bin-table count
  CUCHK(cudaMalloc(&A.bins, (long)A.nDon * BIN3 * sizeof(int)));
  // previous-step iblank for fringe hysteresis (init active -> no held cells on first assembly)
  CUCHK(cudaMalloc(&A.ibPrev, s.dev[0].totC));
  CUCHK(cudaMemset(A.ibPrev, IB_ACTIVE, s.dev[0].totC));
}

void buildWallFacesGPU(Sim& s) {
  auto& A = s.ga;
  DevMem& D = s.dev[0];
  std::vector<int> fill((int)s.blk.size(), 0);
  for (auto& P : s.patch) {
    if (P.type != BC_WALL && P.type != BC_SLIPWALL) continue;
    const Blk& B = s.blk[P.blk];
    int n = (P.a1 - P.a0 + 1) * (P.b1 - P.b0 + 1);
    wallFaceK<<<(n + 127)/128, 128>>>(B, P, D.x, D.y, D.z, A.wfC, A.wfN, A.wfOff[P.blk] + fill[P.blk]);
    fill[P.blk] += n;
  }
}

void oversetAssembleGPU(Sim& s, bool verbose) {
  CUCHK(cudaSetDevice(0));
  auto& A = s.ga;
  DevMem& D = s.dev[0];
  gpuAsmInit(s);
  int nb = (int)s.blk.size();

  // periodic dirs (from self-match patches)
  std::vector<std::array<int,3>> per(nb, {0,0,0});
  for (auto& P : s.patch)
    if (P.type == BC_MATCH && P.donorBlk == P.blk &&
        P.face/2 == P.donorFace/2 && P.face != P.donorFace)
      per[P.blk][P.face/2] = 1;

  // 1) reset iblank
  for (auto& B : s.blk) {
    resetIbK<<<gsz(B.ncT), 256>>>(B, D.ib);
    resetIbIntK<<<gsz((long)B.ni*B.nj*B.nk), 256>>>(B, D.ib);
  }
  // 2) hole cutting (every body cuts every other block)
  buildWallFacesGPU(s);
  // per-body wall-face bbox (host) -> restricts hole candidates like the CPU path
  long wtot = A.wfOff[nb];
  std::vector<float3> hwf(wtot);
  if (wtot) CUCHK(cudaMemcpy(hwf.data(), A.wfC, wtot * sizeof(float3), cudaMemcpyDeviceToHost));
  std::vector<float3> wbb0(nb), wbb1(nb);
  for (int bd = 0; bd < nb; bd++) {
    float3 lo = make_float3(3.4e38f,3.4e38f,3.4e38f), hi = make_float3(-3.4e38f,-3.4e38f,-3.4e38f);
    for (long f = A.wfOff[bd]; f < A.wfOff[bd] + A.wfCnt[bd]; f++) {
      lo.x = fminf(lo.x, hwf[f].x); hi.x = fmaxf(hi.x, hwf[f].x);
      lo.y = fminf(lo.y, hwf[f].y); hi.y = fmaxf(hi.y, hwf[f].y);
      lo.z = fminf(lo.z, hwf[f].z); hi.z = fmaxf(hi.z, hwf[f].z);
    }
    wbb0[bd] = lo; wbb1[bd] = hi;
  }
  for (int bd = 0; bd < nb; bd++) {
    if (!A.wfCnt[bd]) continue;
    for (auto& B : s.blk) {
      if (&B == &s.blk[bd]) continue;
      holeCutK<<<gsz((long)B.ni*B.nj*B.nk), 128>>>(B, D.x, D.y, D.z, A.wfC, A.wfN,
                                                   A.wfOff[bd], A.wfCnt[bd], s.cfg.holeOffset, D.ib,
                                                   wbb0[bd], wbb1[bd]);
    }
  }
  // 2b) AMR coverage blanking (coarse cells under finer bricks)
  amrBlank(s);
  // 2c) donor descriptors: bbox + bins  (built before receiver marking so implicit hole cutting can search)
  int* bb;
  CUCHK(cudaMalloc(&bb, nb * 6 * sizeof(int)));
  {
    std::vector<int> init(nb * 6);
    for (int b = 0; b < nb; b++) for (int m = 0; m < 3; m++) {
      init[6*b + m] = fkeyHost(3.4e38f); init[6*b + 3 + m] = fkeyHost(-3.4e38f);
    }
    CUCHK(cudaMemcpy(bb, init.data(), nb * 6 * sizeof(int), cudaMemcpyHostToDevice));
  }
  for (int b = 0; b < nb; b++)
    bboxK<<<gsz((long)s.blk[b].niN*s.blk[b].njN*s.blk[b].nkN), 256>>>(s.blk[b], D.x, D.y, D.z, bb + 6*b);
  std::vector<int> hbb(nb * 6);
  CUCHK(cudaMemcpy(hbb.data(), bb, nb * 6 * sizeof(int), cudaMemcpyDeviceToHost));
  CUCHK(cudaFree(bb));
  int nBin = A.nDon;   // bin tables exist for the first nDon (static) blocks
  A.hdblks.resize(nb);
  for (int b = 0; b < nb; b++) {
    DonorBlk& DB = A.hdblks[b];
    DB.B = s.blk[b]; DB.id = b;
    for (int m = 0; m < 3; m++) {
      DB.per[m] = per[b][m];
      DB.bb0[m] = unkey(hbb[6*b + m]); DB.bb1[m] = unkey(hbb[6*b + 3 + m]);
    }
    DB.binOff = (b < (int)A.hdblks.size() && b < nBin) ? b * BIN3 : -1;
  }
  CUCHK(cudaMemcpy(A.dblks, A.hdblks.data(), nb * sizeof(DonorBlk), cudaMemcpyHostToDevice));
  CUCHK(cudaMemset(A.bins, 0xff, (long)nBin * BIN3 * sizeof(int)));
  for (int b = 0; b < nBin && b < nb; b++)
    binK<<<gsz((long)s.blk[b].ni*s.blk[b].nj*s.blk[b].nk), 256>>>(A.hdblks[b], D.x, D.y, D.z, A.bins);
  // 2d) implicit hole cutting: an active cell yields to a FINER overlapping donor (finest wins)
  if (s.cfg.oversetIHC) {
    char* mark;
    CUCHK(cudaMalloc(&mark, D.totC));
    CUCHK(cudaMemset(mark, 0, D.totC));
    for (int b = 0; b < nb; b++)
      ihcMarkK<<<gsz((long)s.blk[b].ni*s.blk[b].nj*s.blk[b].nk), 128>>>(
        s.blk[b], b, A.dblks, nb, A.bins, D.x, D.y, D.z, D.vol, D.ib, mark,
        s.cfg.ihcRatio, s.cfg.ihcHold, A.ibPrev);
    for (int b = 0; b < nb; b++)
      applyMarkK<<<gsz(s.blk[b].ncT), 256>>>(s.blk[b], D.ib, mark);
    CUCHK(cudaFree(mark));
  }
  // 3) fringe around true holes + overset outer-boundary patches
  for (int lay = 0; lay < NG; lay++)
    for (auto& B : s.blk) fringeK<<<gsz((long)B.ni*B.nj*B.nk), 256>>>(B, D.ib, lay);
  for (auto& B : s.blk) mapLayersK<<<gsz(B.ncT), 256>>>(B, D.ib);
  for (auto& P : s.patch) {
    if (P.type != BC_OVERSET) continue;
    int n = (P.a1 - P.a0 + 1) * (P.b1 - P.b0 + 1);
    patchFringeK<<<(n + 127)/128, 128>>>(s.blk[P.blk], P, D.ib);
  }
  // 4) receiver compaction
  CUCHK(cudaMemset(A.cnt, 0, 2 * sizeof(int)));
  for (int b = 0; b < nb; b++)
    compactK<<<gsz((long)s.blk[b].ni*s.blk[b].nj*s.blk[b].nk), 256>>>(
      s.blk[b], b, D.ib, D.x, D.y, D.z, A.rec, A.rpos, A.rblk, A.cnt, A.maxRecv);
  // 6) donor search
  int hc[2];
  CUCHK(cudaMemcpy(hc, A.cnt, 2 * sizeof(int), cudaMemcpyDeviceToHost));
  long nRecv = hc[0];
  if (nRecv > A.maxRecv) { fprintf(stderr, "GPU assembly: receiver overflow (%ld > %ld)\n", nRecv, A.maxRecv); exit(1); }
  int* orph;
  CUCHK(cudaMalloc(&orph, 4));
  CUCHK(cudaMemset(orph, 0, 4));
  if (nRecv)
    donorK<<<gsz(nRecv), 128>>>(A.dblks, nb, A.bins, D.x, D.y, D.z, D.ib,
                                A.rec, A.rpos, A.rblk, nRecv, orph, s.cfg.oversetCleanPref);
  int nOrphan = 0;
  CUCHK(cudaMemcpy(&nOrphan, orph, 4, cudaMemcpyDeviceToHost));
  CUCHK(cudaFree(orph));
  // 7) publish (persistent buffer; not owned by oversetFree)
  s.rSame.assign(s.ndev, nullptr); s.rSameN.assign(s.ndev, 0);
  s.rSame[0] = A.rec; s.rSameN[0] = nRecv;
  s.rX.clear();
  if (A.ibPrev) CUCHK(cudaMemcpy(A.ibPrev, D.ib, D.totC, cudaMemcpyDeviceToDevice));  // save iblank for next-step fringe hysteresis
  if (verbose) {
    printf("overset(GPU): %ld receivers, %d orphans, %d blocks\n", nRecv, nOrphan, nb);
    if (nOrphan) fprintf(stderr, "WARNING: %d orphan receivers (insufficient overlap)\n", nOrphan);
  }
}
