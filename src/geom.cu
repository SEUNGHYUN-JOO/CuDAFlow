#include "common.h"
#include "metrics.cuh"

// suppress the per-call "wall distance / geometry" prints during the shape-adjoint
// colored finite-difference sweeps (design.cu), which call these hundreds of times.
bool gGeomQuiet = false;

__global__ void volKernel(Blk B, const float* x, const float* y, const float* z, float* vol, float vfloor) {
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
    float vv = v / 3.f;
    // singular-line grids (structured CRM etc.) have collapsed ~0-volume cells -> R=flux/vol
    // is 0/0. Floor the volume: the explicit update dq=R*dt with dt=CFL*vol/lambda cancels vol,
    // so a floored cell stays bounded (freestream: net flux 0 -> dq 0). Gated by vol_floor>0.
    vol[B.coff + cidx(B, i, j, k)] = (vfloor > 0.f) ? fmaxf(vv, vfloor) : vv;
  }
}

void computeGeometry(Sim& s) {
  // extend device 0 with the AMR brick pool (uniform slots)
  if (s.cfg.amr) {
    if (s.ndev != 1) { fprintf(stderr, "amr requires a single GPU\n"); exit(1); }
    int bs = s.cfg.brick;
    s.amr.brickNcT = (long)(bs + 2*NG) * (bs + 2*NG) * (bs + 2*NG);
    s.amr.brickNN = (long)(bs + 1) * (bs + 1) * (bs + 1);
    s.amr.poolCellBase = s.dev[0].totC;
    s.amr.poolNodeBase = s.dev[0].totN;
    s.dev[0].totC += (long)s.cfg.maxBricks * s.amr.brickNcT;
    s.dev[0].totN += (long)s.cfg.maxBricks * s.amr.brickNN;
    // keep host-side totals / staging layout consistent with the pool
    s.totC = s.dev[0].totC;
    s.totN = s.dev[0].totN;
    s.hx.resize(s.totN, 0.f); s.hy.resize(s.totN, 0.f); s.hz.resize(s.totN, 0.f);
  }
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    DevMem& D = s.dev[d];
    long nCopy = (s.cfg.amr && d == 0) ? s.amr.poolNodeBase : D.totN;   // host has static nodes only
    CUCHK(cudaMalloc(&D.x, D.totN * 4));
    CUCHK(cudaMalloc(&D.y, D.totN * 4));
    CUCHK(cudaMalloc(&D.z, D.totN * 4));
    CUCHK(cudaMemcpy(D.x, s.hx.data() + s.devNodeBase[d], nCopy * 4, cudaMemcpyHostToDevice));
    CUCHK(cudaMemcpy(D.y, s.hy.data() + s.devNodeBase[d], nCopy * 4, cudaMemcpyHostToDevice));
    CUCHK(cudaMemcpy(D.z, s.hz.data() + s.devNodeBase[d], nCopy * 4, cudaMemcpyHostToDevice));

    CUCHK(cudaMalloc(&D.q,  (long)NV * D.totC * 4));
    CUCHK(cudaMalloc(&D.w,  (long)NV * D.totC * 4));
    CUCHK(cudaMalloc(&D.r,  (long)NV * D.totC * 4));
    CUCHK(cudaMalloc(&D.dq, (long)NV * D.totC * 4));
    CUCHK(cudaMemset(D.q, 0, (long)NV * D.totC * 4));
    CUCHK(cudaMemset(D.w, 0, (long)NV * D.totC * 4));
    if (s.cfg.unsteady && s.cfg.implicitOn) {
      CUCHK(cudaMalloc(&D.qn,  (long)NV * D.totC * 4));
      CUCHK(cudaMalloc(&D.qn1, (long)NV * D.totC * 4));
    }
    CUCHK(cudaMalloc(&D.vol, D.totC * 4));
    CUCHK(cudaMalloc(&D.wd, D.totC * 4));
    CUCHK(cudaMalloc(&D.dtl, D.totC * 4));
    CUCHK(cudaMalloc(&D.diag, D.totC * 4));
    CUCHK(cudaMalloc(&D.dsa, D.totC * 4));
    CUCHK(cudaMalloc(&D.mut, D.totC * 4));
    if (s.cfg.shockSensor >= 2) { CUCHK(cudaMalloc(&D.shk, D.totC * 4)); CUCHK(cudaMemset(D.shk, 0, D.totC * 4)); }
    if (s.cfg.turb == TURB_SA || s.cfg.adjoint || s.cfg.fiml || !s.cfg.betaFile.empty()) {
      CUCHK(cudaMalloc(&D.beta, D.totC * 4));
      std::vector<float> one(D.totC, 1.f);
      CUCHK(cudaMemcpy(D.beta, one.data(), D.totC * 4, cudaMemcpyHostToDevice));  // beta = 1 (baseline)
    }
    if (s.cfg.implicitLine) {
      CUCHK(cudaMalloc(&D.triLo, D.totC * 4)); CUCHK(cudaMalloc(&D.triDi, D.totC * 4));
      CUCHK(cudaMalloc(&D.triUp, D.totC * 4)); CUCHK(cudaMalloc(&D.rhsS, (long)NV * D.totC * 4));
      CUCHK(cudaMalloc(&D.dadiCp, (long)NV * D.totC * 4));
    }
    CUCHK(cudaMalloc(&D.ib, D.totC));
    CUCHK(cudaMalloc(&D.red, 8 * sizeof(double)));
    CUCHK(cudaMalloc(&D.redf, 4 * sizeof(float)));
    CUCHK(cudaMemset(D.ib, IB_ACTIVE, D.totC));
    CUCHK(cudaMemset(D.dsa, 0, D.totC * 4));
    CUCHK(cudaMemset(D.mut, 0, D.totC * 4));
    CUCHK(cudaMemset(D.wd, 0x7f, D.totC * 4)); // huge
  }
  for (auto& B : s.blk) {
    CUCHK(cudaSetDevice(B.dev));
    DevMem& D = s.dev[B.dev];
    long n = (long)B.ni * B.nj * B.nk;
    int nb = (int)std::min((n + 255) / 256, (long)65535);
    volKernel<<<nb, 256>>>(B, D.x, D.y, D.z, D.vol, s.cfg.volFloor);
  }
  syncAll(s);
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    size_t freeB, totB; cudaMemGetInfo(&freeB, &totB);
    printf("dev%d: geometry done, GPU memory used %.0f MB (free %.0f MB)\n",
           d, (totB - freeB) / 1e6, freeB / 1e6);
  }
}

// Blank collapsed singular-line cells (vol floored) as iblank HOLEs so they are excluded
// from the residual norm and the point-implicit update (resKernel/updKernel skip non-ACTIVE
// cells). Their Q is still kept smooth by repairKernel (in updateQ) for neighbours' high-order
// reconstruction. This lets the residual actually converge and stabilises order-5 on structured
// CRM-type grids with singular lines. Gated by vol_floor; run once (static grid).
__global__ void blankKernel(Blk B, const float* __restrict__ vol, char* __restrict__ ib, float thr) {
  long n = (long)B.ni*B.nj*B.nk;
  for (long t = blockIdx.x*(long)blockDim.x+threadIdx.x; t < n; t += (long)gridDim.x*blockDim.x) {
    int i=t%B.ni, j=(t/B.ni)%B.nj, k=t/((long)B.ni*B.nj);
    long c = cidx(B,i,j,k);
    if (vol[B.coff+c] <= thr) ib[B.coff+c] = IB_HOLE;
  }
}
void blankSingular(Sim& s) {
  if (s.cfg.volFloor <= 0.f) return;
  long nblanked = 0;
  for (auto& B : s.blk) {
    CUCHK(cudaSetDevice(B.dev));
    DevMem& D = s.dev[B.dev];
    long n = (long)B.ni*B.nj*B.nk; int nb = (int)std::min((n+255)/256, (long)65535);
    blankKernel<<<nb, 256>>>(B, D.vol, D.ib, 1.5f*s.cfg.volFloor);
  }
  syncAll(s);
  // count (host) for the log
  for (auto& B : s.blk) { DevMem& D = s.dev[B.dev];
    std::vector<char> hib(D.totC); CUCHK(cudaMemcpy(hib.data(), D.ib, D.totC, cudaMemcpyDeviceToHost));
    for (int k=0;k<B.nk;k++)for(int j=0;j<B.nj;j++)for(int i=0;i<B.ni;i++)
      if (hib[B.coff+cidx(B,i,j,k)]==IB_HOLE) nblanked++; }
  printf("singular-cell blanking (vol_floor): %ld collapsed cells -> iblank HOLE\n", nblanked);
}

// recompute cell volumes from the current node positions (used after the mesh is
// deformed: shape-adjoint FD sweeps and mesh warping).
void recomputeGeom(Sim& s) {
  for (auto& B : s.blk) {
    CUCHK(cudaSetDevice(B.dev));
    DevMem& D = s.dev[B.dev];
    long n = (long)B.ni * B.nj * B.nk;
    int nb = (int)std::min((n + 255) / 256, (long)65535);
    volKernel<<<nb, 256>>>(B, D.x, D.y, D.z, D.vol, s.cfg.volFloor);
  }
  syncAll(s);
}

// ---------------------------------------------------------------- rigid-body mesh rotation
void setupMotion(Sim& s) {
  int nb = (int)s.blk.size();
  s.omg.assign(nb, 0.0);
  s.rotAx.assign(nb, {0, 0, 1});
  s.rotC.assign(nb, {0, 0, 0});
  s.haveMotion = !s.cfg.rot.empty();
  if (!s.haveMotion) return;
  for (auto& r : s.cfg.rot) {
    int b = (int)r[0];
    if (b < 0 || b >= nb) { fprintf(stderr, "rotate: bad block %d\n", b); exit(1); }
    double am = sqrt(r[5]*r[5] + r[6]*r[6] + r[7]*r[7]) + 1e-300;
    Blk& B = s.blk[b];
    B.moving = 1;
    for (int m = 0; m < 3; m++) {
      B.mc[m] = (float)r[2 + m];
      s.rotC[b][m] = r[2 + m];
      s.rotAx[b][m] = r[5 + m] / am;
      B.mw[m] = (float)(r[1] * s.rotAx[b][m]);
    }
    s.omg[b] = r[1];
    printf("block %d rotates: omega=%.4g about (%.3g,%.3g,%.3g) axis (%.3g,%.3g,%.3g)\n",
           b, r[1], B.mc[0], B.mc[1], B.mc[2], s.rotAx[b][0], s.rotAx[b][1], s.rotAx[b][2]);
  }
  // keep originals (host + device) so each step applies an absolute rotation (no drift)
  s.hx0 = s.hx; s.hy0 = s.hy; s.hz0 = s.hz;
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    DevMem& D = s.dev[d];
    CUCHK(cudaMalloc(&D.x0, D.totN * 4));
    CUCHK(cudaMalloc(&D.y0, D.totN * 4));
    CUCHK(cudaMalloc(&D.z0, D.totN * 4));
    CUCHK(cudaMemcpy(D.x0, D.x, D.totN * 4, cudaMemcpyDeviceToDevice));
    CUCHK(cudaMemcpy(D.y0, D.y, D.totN * 4, cudaMemcpyDeviceToDevice));
    CUCHK(cudaMemcpy(D.z0, D.z, D.totN * 4, cudaMemcpyDeviceToDevice));
  }
}

__global__ void rotNodesKernel(Blk B, const float* __restrict__ x0, const float* __restrict__ y0,
                               const float* __restrict__ z0, float* __restrict__ x,
                               float* __restrict__ y, float* __restrict__ z,
                               float3 r0, float3 r1, float3 r2, float3 c) {
  long n = (long)B.niN * B.njN * B.nkN;
  for (long p = blockIdx.x * (long)blockDim.x + threadIdx.x; p < n; p += (long)gridDim.x * blockDim.x) {
    long q = B.noff + p;
    float px = x0[q] - c.x, py = y0[q] - c.y, pz = z0[q] - c.z;
    x[q] = c.x + r0.x*px + r0.y*py + r0.z*pz;
    y[q] = c.y + r1.x*px + r1.y*py + r1.z*pz;
    z[q] = c.z + r2.x*px + r2.y*py + r2.z*pz;
  }
}

void moveMesh(Sim& s, double t) {
  for (int b = 0; b < (int)s.blk.size(); b++) {
    Blk& B = s.blk[b];
    if (!B.moving) continue;
    double th = s.omg[b] * t, ct = cos(th), st = sin(th);
    const auto& k = s.rotAx[b];
    double R[3][3];   // Rodrigues
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
      R[i][j] = (i == j ? ct : 0.0) + (1.0 - ct) * k[i] * k[j];
    R[0][1] -= st * k[2]; R[0][2] += st * k[1];
    R[1][0] += st * k[2]; R[1][2] -= st * k[0];
    R[2][0] -= st * k[1]; R[2][1] += st * k[0];
    // device
    CUCHK(cudaSetDevice(B.dev));
    DevMem& D = s.dev[B.dev];
    long n = (long)B.niN * B.njN * B.nkN;
    int ng = (int)std::min((n + 255) / 256, (long)65535);
    rotNodesKernel<<<ng, 256>>>(B, D.x0, D.y0, D.z0, D.x, D.y, D.z,
      make_float3(R[0][0], R[0][1], R[0][2]), make_float3(R[1][0], R[1][1], R[1][2]),
      make_float3(R[2][0], R[2][1], R[2][2]), make_float3(B.mc[0], B.mc[1], B.mc[2]));
    long nc = (long)B.ni * B.nj * B.nk;
    int ngc = (int)std::min((nc + 255) / 256, (long)65535);
    volKernel<<<ngc, 256>>>(B, D.x, D.y, D.z, D.vol, s.cfg.volFloor);
    if (s.ndev == 1 && s.cfg.gpuAsm) continue;   // GPU assembly: host nodes not needed
    // host (for CPU overset re-assembly)
    long o = s.devNodeBase[B.dev] + B.noff;
    for (long p = 0; p < n; p++) {
      double px = s.hx0[o+p] - B.mc[0], py = s.hy0[o+p] - B.mc[1], pz = s.hz0[o+p] - B.mc[2];
      s.hx[o+p] = (float)(B.mc[0] + R[0][0]*px + R[0][1]*py + R[0][2]*pz);
      s.hy[o+p] = (float)(B.mc[1] + R[1][0]*px + R[1][1]*py + R[1][2]*pz);
      s.hz[o+p] = (float)(B.mc[2] + R[2][0]*px + R[2][1]*py + R[2][2]*pz);
    }
  }
  syncAll(s);
}

// ---------------------------------------------------------------- wall distance (brute force, shared-mem tiled)
__global__ void wallDistKernel(Blk B, const float* x, const float* y, const float* z,
                               const float3* wf, int nw, float* wd) {
  __shared__ float3 tile[256];
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x;
       t < ((n + blockDim.x - 1) / blockDim.x) * blockDim.x; t += (long)gridDim.x * blockDim.x) {
    float cx = 0, cy = 0, cz = 0;
    bool live = t < n;
    if (live) {
      int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
      for (int dk = 0; dk < 2; dk++) for (int dj = 0; dj < 2; dj++) for (int di = 0; di < 2; di++) {
        long p = B.noff + nidx(B, i + di, j + dj, k + dk);
        cx += x[p]; cy += y[p]; cz += z[p];
      }
      cx *= 0.125f; cy *= 0.125f; cz *= 0.125f;
    }
    float dmin = 3.4e38f;
    for (int base = 0; base < nw; base += 256) {
      int m = min(256, nw - base);
      if (threadIdx.x < (unsigned)m) tile[threadIdx.x] = wf[base + threadIdx.x];
      __syncthreads();
      if (live) for (int p = 0; p < m; p++) {
        float dx = cx - tile[p].x, dy = cy - tile[p].y, dz = cz - tile[p].z;
        dmin = fminf(dmin, dx*dx + dy*dy + dz*dz);
      }
      __syncthreads();
    }
    if (live) {
      int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
      wd[B.coff + cidx(B, i, j, k)] = sqrtf(dmin);
    }
  }
}

void computeWallDistance(Sim& s) {
  if (s.ndev == 1 && s.cfg.gpuAsm) {   // faces from device nodes (correct for moving grids)
    gpuAsmInit(s);
    buildWallFacesGPU(s);
    int nw = s.ga.wfOff.empty() ? 0 : s.ga.wfOff.back();
    if (!nw) { printf("no walls; wall distance = inf\n"); return; }
    DevMem& D = s.dev[0];
    for (auto& B : s.blk) {
      long n = (long)B.ni * B.nj * B.nk;
      int nb = (int)std::min((n + 255) / 256, (long)65535);
      wallDistKernel<<<nb, 256>>>(B, D.x, D.y, D.z, s.ga.wfC, nw, D.wd);
    }
    CUCHK(cudaDeviceSynchronize());
    if (!gGeomQuiet) printf("wall distance: %d wall faces (GPU)\n", nw);
    return;
  }
  std::vector<float> wc, wn;
  hostWallFaces(s, -1, wc, wn);
  int nw = (int)(wc.size() / 3);
  if (nw == 0) { printf("no walls; wall distance = inf\n"); return; }
  std::vector<float3> h(nw);
  for (int p = 0; p < nw; p++) h[p] = make_float3(wc[3*p], wc[3*p+1], wc[3*p+2]);
  std::vector<float3*> dwf(s.ndev);
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    CUCHK(cudaMalloc(&dwf[d], nw * sizeof(float3)));
    CUCHK(cudaMemcpy(dwf[d], h.data(), nw * sizeof(float3), cudaMemcpyHostToDevice));
  }
  for (auto& B : s.blk) {
    CUCHK(cudaSetDevice(B.dev));
    DevMem& D = s.dev[B.dev];
    long n = (long)B.ni * B.nj * B.nk;
    int nb = (int)std::min((n + 255) / 256, (long)65535);
    wallDistKernel<<<nb, 256>>>(B, D.x, D.y, D.z, dwf[B.dev], nw, D.wd);
  }
  syncAll(s);
  for (int d = 0; d < s.ndev; d++) { CUCHK(cudaSetDevice(d)); CUCHK(cudaFree(dwf[d])); }
  if (!gGeomQuiet) printf("wall distance: %d wall faces\n", nw);
}
