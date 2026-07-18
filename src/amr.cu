// Octree-of-bricks AMR over a (near-uniform Cartesian) background block.
// Bricks are fixed-size Cartesian blocks drawn from a preallocated pool slot,
// coupled to everything else through the standard overset machinery:
//   - level l spacing = h0 / 2^l, brick = bs^3 cells on an aligned lattice
//   - coarse cells under a finer brick are blanked (+ fringe -> receivers)
//   - new bricks are prolongated from their parent, removed bricks restricted back
// Requires single GPU + GPU assembly.
#include "common.h"
#include "metrics.cuh"
#include <algorithm>
#include <set>

// defined in geom.cu (host-side launch stubs have external linkage)
__global__ void volKernel(Blk B, const float* x, const float* y, const float* z, float* vol, float vfloor);
__global__ void wallDistKernel(Blk B, const float* x, const float* y, const float* z,
                               const float3* wf, int nw, float* wd);

static inline int gsz(long n) { return (int)std::min((n + 255) / 256, (long)65535); }
__device__ inline int fkeyA(float f) { int i = __float_as_int(f); return (i >= 0) ? i : (i ^ 0x7fffffff); }

// ---------------- brick lattice helpers (host) ----------------
struct Lat { double org[3], H[3]; int n[3]; };
static Lat latAt(const Sim& s, int lev) {
  Lat L;
  for (int m = 0; m < 3; m++) {
    L.org[m] = s.amr.org[m];
    L.H[m] = (double)s.cfg.brick * s.amr.h0[m] / (1 << lev);
    L.n[m] = s.amr.lat[lev][m];
  }
  return L;
}
static long latIdx(const Lat& L, int i, int j, int k) { return ((long)k * L.n[1] + j) * L.n[0] + i; }

// ================================================================ kernels
__global__ void brickNodesK(Blk B, float* x, float* y, float* z,
                            float3 org, float3 h) {
  long n = (long)B.niN * B.njN * B.nkN;
  for (long p = blockIdx.x * (long)blockDim.x + threadIdx.x; p < n; p += (long)gridDim.x * blockDim.x) {
    int i = p % B.niN, j = (p / B.niN) % B.njN, k = p / ((long)B.niN * B.njN);
    x[B.noff + p] = org.x + i * h.x;
    y[B.noff + p] = org.y + j * h.y;
    z[B.noff + p] = org.z + k * h.z;
  }
}

// trilinear prolongation of Q from parent cells (analytic Cartesian parent)
__global__ void prolongK(Blk C, Blk P, float3 pOrg, float3 ph,
                         const float* x, const float* y, const float* z,
                         float* q, float* qn, float* qn1, int unst) {
  long n = (long)C.ni * C.nj * C.nk;
  long oc = (long)NV * C.coff, op = (long)NV * P.coff;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % C.ni, j = (t / C.ni) % C.nj, k = t / ((long)C.ni * C.nj);
    float Cc[3];
    cellCenter(C, x, y, z, i, j, k, Cc);
    float tx = (Cc[0] - pOrg.x) / ph.x - 0.5f;
    float ty = (Cc[1] - pOrg.y) / ph.y - 0.5f;
    float tz = (Cc[2] - pOrg.z) / ph.z - 0.5f;
    int pi = max(0, min(P.ni - 2, (int)floorf(tx)));
    int pj = max(0, min(P.nj - 2, (int)floorf(ty)));
    int pk = max(0, min(P.nk - 2, (int)floorf(tz)));
    float wx = fminf(1.f, fmaxf(0.f, tx - pi)), wy = fminf(1.f, fmaxf(0.f, ty - pj)), wz = fminf(1.f, fmaxf(0.f, tz - pk));
    long cc = cidx(C, i, j, k);
    #pragma unroll
    for (int v = 0; v < NV; v++) {
      float acc = 0.f;
      for (int dk = 0; dk < 2; dk++) for (int dj = 0; dj < 2; dj++) for (int di = 0; di < 2; di++) {
        float w3 = (di ? wx : 1.f-wx) * (dj ? wy : 1.f-wy) * (dk ? wz : 1.f-wz);
        acc += w3 * q[op + (long)v*P.ncT + cidx(P, pi+di, pj+dj, pk+dk)];
      }
      long a = oc + (long)v*C.ncT + cc;
      q[a] = acc;
      if (unst) { qn[a] = acc; qn1[a] = acc; }
    }
  }
}

// restriction: parent cells covered by child brick = average of 2^3 children
__global__ void restrictK(Blk C, Blk P, int oi, int oj, int ok,
                          float* q, float* qn, float* qn1, int unst) {
  int np = C.ni / 2;
  long n = (long)np * np * (C.nk / 2);
  long oc = (long)NV * C.coff, op = (long)NV * P.coff;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % np, j = (t / np) % np, k = t / ((long)np * np);
    long pc = cidx(P, oi + i, oj + j, ok + k);
    #pragma unroll
    for (int v = 0; v < NV; v++) {
      float acc = 0.f;
      for (int dk = 0; dk < 2; dk++) for (int dj = 0; dj < 2; dj++) for (int di = 0; di < 2; di++)
        acc += q[oc + (long)v*C.ncT + cidx(C, 2*i+di, 2*j+dj, 2*k+dk)];
      acc *= 0.125f;
      long a = op + (long)v*P.ncT + pc;
      q[a] = acc;
      if (unst) { qn[a] = acc; qn1[a] = acc; }
    }
  }
}

// blank cells of a level-`lev` block covered by level lev+1 bricks (shrunk core)
__global__ void blankK(Blk B, const float* x, const float* y, const float* z, char* ib,
                       const int* latMap, int3 latN, float3 org, float3 H, float3 margin) {
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    float C[3];
    cellCenter(B, x, y, z, i, j, k, C);
    int si = (int)floorf((C[0] - org.x) / H.x);
    int sj = (int)floorf((C[1] - org.y) / H.y);
    int sk = (int)floorf((C[2] - org.z) / H.z);
    if (si < 0 || sj < 0 || sk < 0 || si >= latN.x || sj >= latN.y || sk >= latN.z) continue;
    if (latMap[((long)sk * latN.y + sj) * latN.x + si] < 0) continue;
    float bx0 = org.x + si*H.x + margin.x, bx1 = org.x + (si+1)*H.x - margin.x;
    float by0 = org.y + sj*H.y + margin.y, by1 = org.y + (sj+1)*H.y - margin.y;
    float bz0 = org.z + sk*H.z + margin.z, bz1 = org.z + (sk+1)*H.z - margin.z;
    if (C[0] > bx0 && C[0] < bx1 && C[1] > by0 && C[1] < by1 && C[2] > bz0 && C[2] < bz1) {
      long c = B.coff + cidx(B, i, j, k);
      if (ib[c] == IB_ACTIVE) ib[c] = IB_HOLE;
    }
  }
}

// vorticity sensor: atomicMax of h*|curl u| into per-level site arrays
__global__ void sensK(Blk B, const float* __restrict__ w, const float* __restrict__ vol,
                      const float* x, const float* y, const float* z, const char* ib,
                      float* s1, float* s2, float* s3, int3 n1, int3 n2, int3 n3,
                      float3 org, float3 H1, int levels) {
  long o = (long)NV * B.coff;
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = cidx(B, i, j, k);
    if (ib[B.coff + c] != IB_ACTIVE) continue;
    long si = 1, sj = B.nit, sk = (long)B.nit * B.njt;
    float V = fmaxf(vol[B.coff + c], 1e-30f);
    float gu[3] = {0,0,0}, gv[3] = {0,0,0}, gw[3] = {0,0,0};
    float S[3], C[3];
    for (int d = 0; d < 3; d++) {
      long st = (d == 0) ? si : (d == 1) ? sj : sk;
      for (int pm = 0; pm < 2; pm++) {
        if (d == 0) faceI(B, x, y, z, i + pm, j, k, S, C);
        else if (d == 1) faceJ(B, x, y, z, i, j + pm, k, S, C);
        else faceK(B, x, y, z, i, j, k + pm, S, C);
        float sgn = pm ? 1.f : -1.f;
        long cn = c + (pm ? st : -st);
        float fu = 0.5f*(w[o + B.ncT + c] + w[o + B.ncT + cn]);
        float fv = 0.5f*(w[o + 2*B.ncT + c] + w[o + 2*B.ncT + cn]);
        float fw2 = 0.5f*(w[o + 3*B.ncT + c] + w[o + 3*B.ncT + cn]);
        for (int m = 0; m < 3; m++) { gu[m] += sgn*fu*S[m]; gv[m] += sgn*fv*S[m]; gw[m] += sgn*fw2*S[m]; }
      }
    }
    float Vi = 1.f / V;
    float wx = (gw[1]-gv[2])*Vi, wy = (gu[2]-gw[0])*Vi, wz = (gv[0]-gu[1])*Vi;
    float sv = cbrtf(V) * sqrtf(wx*wx + wy*wy + wz*wz);
    float Cc[3];
    cellCenter(B, x, y, z, i, j, k, Cc);
    for (int l = 1; l <= levels && l <= 3; l++) {
      float hs = 1.f / (1 << (l - 1));
      float Hx = H1.x*hs, Hy = H1.y*hs, Hz = H1.z*hs;
      int3 ln = (l == 1) ? n1 : (l == 2) ? n2 : n3;
      float* sa = (l == 1) ? s1 : (l == 2) ? s2 : s3;
      int a = (int)floorf((Cc[0]-org.x)/Hx), b = (int)floorf((Cc[1]-org.y)/Hy), csk = (int)floorf((Cc[2]-org.z)/Hz);
      if (a < 0 || b < 0 || csk < 0 || a >= ln.x || b >= ln.y || csk >= ln.z) continue;
      atomicMax((int*)&sa[((long)csk*ln.y + b)*ln.x + a], fkeyA(sv));
    }
  }
}

// ================================================================ host: init
void amrInit(Sim& s) {
  if (!s.cfg.amr) return;
  if (s.ndev != 1 || !s.cfg.gpuAsm) { fprintf(stderr, "amr requires single GPU + gpu_assembly\n"); exit(1); }
  auto& A = s.amr;
  A.on = 1;
  const Blk& B0 = s.blk[s.cfg.amrBase];
  const float *hx = s.hostX(B0), *hy = s.hostY(B0), *hz = s.hostZ(B0);
  long lastN = nidx(B0, B0.ni, B0.nj, B0.nk);
  A.org[0] = hx[B0.noff]; A.org[1] = hy[B0.noff]; A.org[2] = hz[B0.noff];
  double ext[3] = { hx[B0.noff + lastN] - A.org[0], hy[B0.noff + lastN] - A.org[1], hz[B0.noff + lastN] - A.org[2] };
  A.h0[0] = ext[0] / B0.ni; A.h0[1] = ext[1] / B0.nj; A.h0[2] = ext[2] / B0.nk;
  int bs = s.cfg.brick;
  if (bs < 4 || bs % 2) { fprintf(stderr, "brick size must be even, >= 4\n"); exit(1); }
  int bdim[3] = {B0.ni, B0.nj, B0.nk};
  for (int l = 1; l <= s.cfg.amrLevels && l <= 3; l++) {
    float* sa;
    for (int m = 0; m < 3; m++) A.lat[l][m] = std::max(1, (bdim[m] * (1 << l)) / bs);
    long ns = (long)A.lat[l][0] * A.lat[l][1] * A.lat[l][2];
    CUCHK(cudaMalloc(&sa, ns * 4));
    A.sens.push_back(sa);
    CUCHK(cudaMalloc(&s.ga.latMap[l], ns * sizeof(int)));
    CUCHK(cudaMemset(s.ga.latMap[l], 0xff, ns * sizeof(int)));
  }
  A.nStaticBlk = (int)s.blk.size();
  A.nStaticPatch = (int)s.patch.size();
  for (int p = s.cfg.maxBricks - 1; p >= 0; p--) A.freeSlots.push_back(p);
  CUCHK(cudaMalloc(&A.dBricks, s.cfg.maxBricks * sizeof(Blk)));
  double perBrick = A.brickNcT * 4.0 * (NV * ((s.cfg.unsteady && s.cfg.implicitOn) ? 6 : 4) + 6) + A.brickNN * 12.0;
  printf("amr: base %d (%dx%dx%d, h=%.3g %.3g %.3g), brick %d^3, %d levels, pool %d (%.0f MB)\n",
         s.cfg.amrBase, B0.ni, B0.nj, B0.nk, A.h0[0], A.h0[1], A.h0[2],
         bs, s.cfg.amrLevels, s.cfg.maxBricks, s.cfg.maxBricks * perBrick / 1e6);
}

// coverage blanking hook called from GPU assembly
void amrBlank(Sim& s) {
  if (!s.amr.on) return;
  DevMem& D = s.dev[0];
  for (int l = 1; l <= s.cfg.amrLevels && l <= 3; l++) {
    Lat L = latAt(s, l);
    float3 margin = make_float3((NG + 2) * (float)(s.amr.h0[0] / (1 << l)) * 1.01f,
                                (NG + 2) * (float)(s.amr.h0[1] / (1 << l)) * 1.01f,
                                (NG + 2) * (float)(s.amr.h0[2] / (1 << l)) * 1.01f);
    int3 ln = make_int3(L.n[0], L.n[1], L.n[2]);
    float3 org = make_float3(L.org[0], L.org[1], L.org[2]);
    float3 H = make_float3(L.H[0], L.H[1], L.H[2]);
    // blank the base block (level 0) under level-1, bricks of level l-1 under level l
    if (l == 1) {
      const Blk& B = s.blk[s.cfg.amrBase];
      blankK<<<gsz((long)B.ni*B.nj*B.nk), 256>>>(B, D.x, D.y, D.z, D.ib, s.ga.latMap[1], ln, org, H, margin);
    } else {
      for (auto& br : s.amr.bricks) {
        if (br.level != l - 1) continue;
        const Blk& B = s.blk[br.blkIdx];
        blankK<<<gsz((long)B.ni*B.nj*B.nk), 256>>>(B, D.x, D.y, D.z, D.ib, s.ga.latMap[l], ln, org, H, margin);
      }
    }
  }
}

// ================================================================ host: adaptation
static void rebuildBricks(Sim& s, std::vector<Sim::BrickRec>& newSet) {
  auto& A = s.amr;
  int bs = s.cfg.brick;
  s.blk.resize(A.nStaticBlk);
  s.patch.resize(A.nStaticPatch);
  A.bricks = newSet;
  for (auto& br : A.bricks) {
    Blk B{};
    B.ni = B.nj = B.nk = bs;
    B.nit = B.njt = B.nkt = bs + 2*NG;
    B.ncT = (long)B.nit * B.njt * B.nkt;
    B.niN = B.njN = B.nkN = bs + 1;
    B.coff = A.poolCellBase + (long)br.slot * A.brickNcT;
    B.noff = A.poolNodeBase + (long)br.slot * A.brickNN;
    B.dev = 0; B.moving = 0;
    br.blkIdx = (int)s.blk.size();
    s.blk.push_back(B);
    for (int f = 0; f < 6; f++) {
      Patch P{};
      P.blk = br.blkIdx; P.face = f; P.type = BC_OVERSET;
      P.a0 = 0; P.b0 = 0;
      P.a1 = bs - 1; P.b1 = bs - 1;
      s.patch.push_back(P);
    }
  }
  // device Blk array for batched kernels (bricks are contiguous after statics)
  if (!A.bricks.empty())
    CUCHK(cudaMemcpy(A.dBricks, s.blk.data() + A.nStaticBlk,
                     A.bricks.size() * sizeof(Blk), cudaMemcpyHostToDevice));
  // lattice -> blkIdx maps
  for (int l = 1; l <= s.cfg.amrLevels && l <= 3; l++) {
    Lat L = latAt(s, l);
    long ns = (long)L.n[0] * L.n[1] * L.n[2];
    std::vector<int> hm(ns, -1);
    for (auto& br : A.bricks)
      if (br.level == l) hm[latIdx(L, br.li, br.lj, br.lk)] = br.blkIdx;
    CUCHK(cudaMemcpy(s.ga.latMap[l], hm.data(), ns * sizeof(int), cudaMemcpyHostToDevice));
  }
}

void amrAdapt(Sim& s, bool verbose) {
  if (!s.amr.on) return;
  CUCHK(cudaSetDevice(0));
  auto& A = s.amr;
  DevMem& D = s.dev[0];
  int bs = s.cfg.brick, LV = std::min(s.cfg.amrLevels, 3);
  int unst = (s.cfg.unsteady && s.cfg.implicitOn) ? 1 : 0;

  // ---- sensor
  for (int l = 1; l <= LV; l++) {
    long ns = (long)A.lat[l][0] * A.lat[l][1] * A.lat[l][2];
    CUCHK(cudaMemset(A.sens[l-1], 0, ns * 4));
  }
  Lat L1 = latAt(s, 1);
  int3 n1 = make_int3(A.lat[1][0], A.lat[1][1], A.lat[1][2]);
  int3 n2 = LV >= 2 ? make_int3(A.lat[2][0], A.lat[2][1], A.lat[2][2]) : n1;
  int3 n3 = LV >= 3 ? make_int3(A.lat[3][0], A.lat[3][1], A.lat[3][2]) : n1;
  float* s2 = LV >= 2 ? A.sens[1] : A.sens[0];
  float* s3 = LV >= 3 ? A.sens[2] : A.sens[0];
  {
    const Blk& B = s.blk[s.cfg.amrBase];
    sensK<<<gsz((long)B.ni*B.nj*B.nk), 256>>>(B, D.w, D.vol, D.x, D.y, D.z, D.ib,
      A.sens[0], s2, s3, n1, n2, n3,
      make_float3(L1.org[0], L1.org[1], L1.org[2]), make_float3(L1.H[0], L1.H[1], L1.H[2]), LV);
  }
  for (auto& br : A.bricks) {
    const Blk& B = s.blk[br.blkIdx];
    sensK<<<gsz((long)B.ni*B.nj*B.nk), 256>>>(B, D.w, D.vol, D.x, D.y, D.z, D.ib,
      A.sens[0], s2, s3, n1, n2, n3,
      make_float3(L1.org[0], L1.org[1], L1.org[2]), make_float3(L1.H[0], L1.H[1], L1.H[2]), LV);
  }
  CUCHK(cudaDeviceSynchronize());

  // ---- decisions (host)
  std::vector<std::vector<float>> hs(LV);
  for (int l = 1; l <= LV; l++) {
    long ns = (long)A.lat[l][0] * A.lat[l][1] * A.lat[l][2];
    hs[l-1].resize(ns);
    CUCHK(cudaMemcpy(hs[l-1].data(), A.sens[l-1], ns * 4, cudaMemcpyDeviceToHost));
  }
  auto key = [](int l, int i, int j, int k) { return (((long)l*4096 + k)*4096 + j)*4096 + i; };
  float thr = s.cfg.amrThresh, cthr = s.cfg.amrCoarsen * s.cfg.amrThresh;
  std::set<long> have;
  for (auto& br : A.bricks) have.insert(key(br.level, br.li, br.lj, br.lk));
  // candidates over threshold (hysteresis for existing bricks), sorted by sensor:
  // the pool budget (max_bricks) is enforced by taking the highest-sensor sites
  // together with their ancestor chains, so the cap acts as an adaptive threshold.
  std::vector<std::pair<float, std::array<int,4>>> cand;
  for (int l = 1; l <= LV; l++) {
    Lat L = latAt(s, l);
    for (int k = 0; k < L.n[2]; k++) for (int j = 0; j < L.n[1]; j++) for (int i = 0; i < L.n[0]; i++) {
      float sv = hs[l-1][latIdx(L, i, j, k)];
      bool exists = have.count(key(l, i, j, k));
      if (sv > thr || (exists && sv > cthr)) cand.push_back({sv, {l, i, j, k}});
    }
  }
  std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  long capacity = s.cfg.maxBricks;
  std::set<long> want;
  float thrEff = thr;
  for (auto& cd : cand) {
    int l = cd.second[0], i = cd.second[1], j = cd.second[2], k = cd.second[3];
    // ancestor chain down to level 1
    std::vector<long> chain;
    int ci = i, cj = j, ck = k;
    for (int cl = l; cl >= 1; cl--) {
      long kk = key(cl, ci, cj, ck);
      if (!want.count(kk)) chain.push_back(kk);
      ci /= 2; cj /= 2; ck /= 2;
    }
    if ((long)want.size() + (long)chain.size() > capacity) { thrEff = cd.first; continue; }
    for (long kk : chain) want.insert(kk);
  }
  if (thrEff > thr && verbose)
    printf("amr: pool full, effective threshold raised to %.4g (want capped at %ld)\n", thrEff, capacity);

  // ---- removals (restrict first, parents get data)
  std::vector<Sim::BrickRec> keep;
  int nRem = 0;
  for (int l = LV; l >= 1; l--) {   // finest first so parents still exist
    for (auto& br : A.bricks) {
      if (br.level != l) continue;
      if (want.count(key(br.level, br.li, br.lj, br.lk))) continue;
      // restrict into parent
      const Blk& C = s.blk[br.blkIdx];
      if (l == 1) {
        const Blk& P = s.blk[s.cfg.amrBase];
        restrictK<<<gsz((long)(bs/2)*(bs/2)*(bs/2)), 256>>>(C, P, br.li*bs/2, br.lj*bs/2, br.lk*bs/2,
                                                            D.q, D.qn, D.qn1, unst);
      } else {
        int found = -1;
        for (auto& pb : A.bricks)
          if (pb.level == l-1 && pb.li == br.li/2 && pb.lj == br.lj/2 && pb.lk == br.lk/2) { found = pb.blkIdx; break; }
        if (found >= 0)
          restrictK<<<gsz((long)(bs/2)*(bs/2)*(bs/2)), 256>>>(C, s.blk[found],
            (br.li & 1)*bs/2, (br.lj & 1)*bs/2, (br.lk & 1)*bs/2, D.q, D.qn, D.qn1, unst);
      }
      A.freeSlots.push_back(br.slot);
      nRem++;
    }
  }
  for (auto& br : A.bricks)
    if (want.count(key(br.level, br.li, br.lj, br.lk))) keep.push_back(br);

  // ---- creations
  std::vector<Sim::BrickRec> created;
  for (int l = 1; l <= LV; l++) {
    Lat L = latAt(s, l);
    for (long w : want) {
      int wl = (int)(w / (4096L*4096*4096));
      if (wl != l) continue;
      long rem = w % (4096L*4096*4096);
      int wk = (int)(rem / (4096L*4096)), wj = (int)((rem / 4096) % 4096), wi = (int)(rem % 4096);
      if (have.count(w)) continue;
      if (A.freeSlots.empty()) break;
      Sim::BrickRec br{l, wi, wj, wk, A.freeSlots.back(), -1};
      A.freeSlots.pop_back();
      created.push_back(br);
      keep.push_back(br);
    }
  }
  if (!nRem && created.empty()) return;

  // temp Blk for new bricks to fill nodes/Q before global rebuild
  CUCHK(cudaDeviceSynchronize());
  std::vector<Sim::BrickRec> newSet = keep;
  // rebuild block/patch/lattice tables first so parent lookups use final layout
  // (parents of created bricks are pre-existing: base or kept bricks)
  std::vector<Sim::BrickRec> oldBricks = A.bricks;
  rebuildBricks(s, newSet);

  for (auto& br : A.bricks) {
    bool isNew = false;
    for (auto& cb : created)
      if (cb.level == br.level && cb.li == br.li && cb.lj == br.lj && cb.lk == br.lk) { isNew = true; break; }
    if (!isNew) continue;
    const Blk& B = s.blk[br.blkIdx];
    Lat L = latAt(s, br.level);
    float3 borg = make_float3(L.org[0] + br.li*L.H[0], L.org[1] + br.lj*L.H[1], L.org[2] + br.lk*L.H[2]);
    float3 bh = make_float3(L.H[0]/bs, L.H[1]/bs, L.H[2]/bs);
    brickNodesK<<<gsz((long)B.niN*B.njN*B.nkN), 256>>>(B, D.x, D.y, D.z, borg, bh);
    volKernel<<<gsz((long)bs*bs*bs), 256>>>(B, D.x, D.y, D.z, D.vol, s.cfg.volFloor);
    // prolongate from parent
    if (br.level == 1) {
      const Blk& P = s.blk[s.cfg.amrBase];
      prolongK<<<gsz((long)bs*bs*bs), 256>>>(B, P,
        make_float3(A.org[0], A.org[1], A.org[2]), make_float3(A.h0[0], A.h0[1], A.h0[2]),
        D.x, D.y, D.z, D.q, D.qn, D.qn1, unst);
    } else {
      for (auto& pb : A.bricks)
        if (pb.level == br.level-1 && pb.li == br.li/2 && pb.lj == br.lj/2 && pb.lk == br.lk/2) {
          Lat Lp = latAt(s, pb.level);
          prolongK<<<gsz((long)bs*bs*bs), 256>>>(B, s.blk[pb.blkIdx],
            make_float3(Lp.org[0] + pb.li*Lp.H[0], Lp.org[1] + pb.lj*Lp.H[1], Lp.org[2] + pb.lk*Lp.H[2]),
            make_float3(Lp.H[0]/bs, Lp.H[1]/bs, Lp.H[2]/bs),
            D.x, D.y, D.z, D.q, D.qn, D.qn1, unst);
          break;
        }
    }
    // wall distance for the new brick
    long wfTot = s.ga.wfOff.empty() ? 0 : s.ga.wfOff.back();
    if (wfTot) {
      buildWallFacesGPU(s);
      wallDistKernel<<<gsz((long)bs*bs*bs), 256>>>(B, D.x, D.y, D.z, s.ga.wfC, (int)wfTot, D.wd);
    }
  }
  CUCHK(cudaDeviceSynchronize());
  oversetAssembleGPU(s, false);
  if (verbose) {
    long cells = 0;
    for (auto& br : A.bricks) { (void)br; cells += (long)bs*bs*bs; }
    printf("amr: %zu bricks (+%zu, -%d), %ld brick cells\n", A.bricks.size(), created.size(), nRem, cells);
  }
}
