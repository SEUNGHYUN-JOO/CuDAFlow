// Transition statistics: running time-mean of the primitive field and
// span+time-averaged skin friction Cf(Re_x) along a wall patch.
#include "common.h"
#include "metrics.cuh"
#include <vector>
#include <algorithm>

__global__ void accumKernel(Blk B, const float* __restrict__ w, float* __restrict__ wavg) {
  long o = (long)NV * B.coff;
  for (long c = blockIdx.x * (long)blockDim.x + threadIdx.x; c < B.ncT; c += (long)gridDim.x * blockDim.x)
    #pragma unroll
    for (int v = 0; v < NV; v++) wavg[o + v*B.ncT + c] += w[o + v*B.ncT + c];
}

void accumAvg(Sim& s) {
  for (auto& B : s.blk) {
    CUCHK(cudaSetDevice(B.dev));
    DevMem& D = s.dev[B.dev];
    if (!D.wavg) {
      CUCHK(cudaMalloc(&D.wavg, (long)NV * D.totC * 4));
      CUCHK(cudaMemset(D.wavg, 0, (long)NV * D.totC * 4));
    }
    int nb = (int)std::min((B.ncT + 255) / 256, (long)65535);
    accumKernel<<<nb, 256>>>(B, D.w, D.wavg);
  }
  s.avgCount++;
}

// per wall face: streamwise x, Cf, Cp, wall heat flux, Stanton (optionally averaged field).
__global__ void cfKernel(Blk B, Patch P, const float* __restrict__ wsrc, float invN,
                         const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                         float mach, float muinf, float Sc, float pinf, float twall,
                         float* __restrict__ ox, float* __restrict__ ocf,
                         float* __restrict__ ocp, float* __restrict__ oqw, float* __restrict__ och) {
  int nA = P.a1 - P.a0 + 1, nB = P.b1 - P.b0 + 1;
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nA * nB) return;
  int a = P.a0 + t % nA, b = P.b0 + t / nA;      // a = span (k), b = streamwise (i) for jmin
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
  float nx = S[0]/am, ny = S[1]/am, nz = S[2]/am;
  int m0 = side ? nmDir - 1 : 0;
  long c0;
  if (dir == 0) c0 = cidx(B, m0, a, b);
  else if (dir == 1) c0 = cidx(B, b, m0, a);
  else c0 = cidx(B, a, b, m0);
  float rho = wsrc[o + c0]*invN, u = wsrc[o + B.ncT + c0]*invN, v = wsrc[o + 2*B.ncT + c0]*invN,
        ww = wsrc[o + 3*B.ncT + c0]*invN, p = wsrc[o + 4*B.ncT + c0]*invN;
  float cc[3];
  if (dir == 0) cellCenter(B, x, y, z, m0, a, b, cc);
  else if (dir == 1) cellCenter(B, x, y, z, b, m0, a, cc);
  else cellCenter(B, x, y, z, a, b, m0, cc);
  float dn = fabsf((cc[0]-C[0])*nx + (cc[1]-C[1])*ny + (cc[2]-C[2])*nz) + 1e-30f;
  float un = u*nx + v*ny + ww*nz;
  float utx = u - un*nx;                          // streamwise (x) tangential component
  float Tint = GAM * p / fmaxf(rho, 1e-8f);
  float mul = sutherland(Tint, muinf, Sc);
  float tauwx = mul * utx / dn;
  ox[t] = C[0];
  ocf[t] = tauwx / (0.5f * mach * mach);          // Cf = tau_w / (0.5 rho_inf U_inf^2)
  ocp[t] = (p - pinf) / (0.5f * mach * mach);     // Cp
  // wall heat flux q_w = k dT/dn, k = cp*mu/Pr = mu/(GM1*PRL); T_wall=twall (isothermal)
  float Tw = (twall > 0.f) ? twall : Tint;        // adiabatic -> dT/dn=0
  float qw = (mul / (GM1 * PRL)) * (Tint - Tw) / dn;
  oqw[t] = qw;
  float T0 = 1.f + 0.5f * GM1 * mach * mach;       // stagnation temperature (T_inf=1)
  float denom = mach * (1.f / GM1) * fmaxf(T0 - Tw, 1e-6f);   // rho_inf U_inf cp (T0-Tw)
  och[t] = qw / denom;                             // Stanton number
}

void writeCf(Sim& s, const char* fname) {
  // gather all wall patches (or the cf_blk-selected block).  Multiblock walls
  // (e.g. a cylinder+flare split across blocks) are written as consecutive
  // station groups in patch order; post-processing sorts by x.
  std::vector<int> wp;
  for (int p = 0; p < (int)s.patch.size(); p++)
    if (s.patch[p].type == BC_WALL && (s.cfg.cfBlk < 0 || s.patch[p].blk == s.cfg.cfBlk)) wp.push_back(p);
  if (wp.empty()) { fprintf(stderr, "writeCf: no wall patch\n"); return; }
  float Sc = 110.4f / s.cfg.tinf;
  FILE* fp = fopen(fname, "w");
  fprintf(fp, "# x  Re_x  Cf  Cp  q_wall  Stanton   (span+time avg, %ld time samples)\n", s.avgCount);
  fprintf(fp, "# Re_inf/L=%.4g  M_inf=%.4g  Tw/Tinf=%.4g  laminar Cf=0.664/sqrt(Re_x)  turb Cf=0.0576/Re_x^0.2\n",
          s.cfg.reynolds, s.cfg.mach, s.cfg.twall);
  int totStations = 0;
  for (int pi = 0; pi < (int)wp.size(); pi++) {
    Patch P = s.patch[wp[pi]];
    const Blk& B = s.blk[P.blk];
    CUCHK(cudaSetDevice(B.dev));
    DevMem& D = s.dev[B.dev];
    int nA = P.a1 - P.a0 + 1, nB = P.b1 - P.b0 + 1, n = nA * nB;
    const float* src = (s.avgCount > 0 && D.wavg) ? D.wavg : D.w;
    float invN = (s.avgCount > 0 && D.wavg) ? 1.f / (float)s.avgCount : 1.f;
    float *ox, *ocf, *ocp, *oqw, *och;
    CUCHK(cudaMalloc(&ox, n*4)); CUCHK(cudaMalloc(&ocf, n*4)); CUCHK(cudaMalloc(&ocp, n*4));
    CUCHK(cudaMalloc(&oqw, n*4)); CUCHK(cudaMalloc(&och, n*4));
    cfKernel<<<(n + 127)/128, 128>>>(B, P, src, invN, D.x, D.y, D.z,
                                     s.cfg.mach, s.muinf, Sc, s.pinf, s.cfg.twall,
                                     ox, ocf, ocp, oqw, och);
    std::vector<float> hx(n), hcf(n), hcp(n), hqw(n), hch(n);
    CUCHK(cudaMemcpy(hx.data(), ox, n*4, cudaMemcpyDeviceToHost));
    CUCHK(cudaMemcpy(hcf.data(), ocf, n*4, cudaMemcpyDeviceToHost));
    CUCHK(cudaMemcpy(hcp.data(), ocp, n*4, cudaMemcpyDeviceToHost));
    CUCHK(cudaMemcpy(hqw.data(), oqw, n*4, cudaMemcpyDeviceToHost));
    CUCHK(cudaMemcpy(hch.data(), och, n*4, cudaMemcpyDeviceToHost));
    CUCHK(cudaFree(ox)); CUCHK(cudaFree(ocf)); CUCHK(cudaFree(ocp)); CUCHK(cudaFree(oqw)); CUCHK(cudaFree(och));
    // span-average: index b (streamwise) over a (span)
    std::vector<double> sx(nB,0), scf(nB,0), scp(nB,0), sqw(nB,0), sch(nB,0); std::vector<int> cnt(nB,0);
    for (int t = 0; t < n; t++) {
      int b = t / nA;
      sx[b] += hx[t]; scf[b] += hcf[t]; scp[b] += hcp[t]; sqw[b] += hqw[t]; sch[b] += hch[t]; cnt[b]++;
    }
    for (int b = 0; b < nB; b++) {
      if (!cnt[b]) continue;
      double xb = sx[b]/cnt[b];
      double rex = (double)s.cfg.reynolds * xb;
      fprintf(fp, "%.6e  %.6e  %.6e  %.6e  %.6e  %.6e\n",
              xb, rex, scf[b]/cnt[b], scp[b]/cnt[b], sqw[b]/cnt[b], sch[b]/cnt[b]);
    }
    totStations += nB;
  }
  fclose(fp);
  printf("wrote %s (%d stations from %zu wall patch(es), %ld samples%s)\n", fname, totStations, wp.size(),
         s.avgCount, s.cfg.wallOut ? ", Cf/Cp/qw/Stanton" : "");
}

// per-wall-face instantaneous Cf (skin friction), concatenated over wall patches in
// patch order then (a,b) order -- matches the cp-style objective iteration. For the
// skin-friction field-inversion objective.
void computeWallCp(Sim& s, std::vector<float>& out) {   // raw wall pressures (cp target)
  out.clear();
  for (auto& P : s.patch) {
    if (P.type != BC_WALL) continue;
    const Blk& B = s.blk[P.blk]; DevMem& D = s.dev[B.dev];
    std::vector<float> hw((long)NV*D.totC);
    CUCHK(cudaMemcpy(hw.data(), D.w, hw.size()*4, cudaMemcpyDeviceToHost));
    int dir=P.face/2, side=P.face%2, nm=(dir==0)?B.ni:(dir==1)?B.nj:B.nk; int m0=side?nm-1:0;
    for (int b=P.b0;b<=P.b1;b++) for (int a=P.a0;a<=P.a1;a++) {
      long cc; if(dir==0)cc=cidx(B,m0,a,b); else if(dir==1)cc=cidx(B,b,m0,a); else cc=cidx(B,a,b,m0);
      out.push_back(hw[(long)NV*B.coff + 4*B.ncT + cc]);
    }
  }
}
void computeWallCf(Sim& s, std::vector<float>& cf) {
  cf.clear();
  float Sc = 110.4f / s.cfg.tinf;
  static float *ox=nullptr,*ocf=nullptr,*ocp=nullptr,*oqw=nullptr,*och=nullptr; static int cap=0;
  for (auto& P : s.patch) {
    if (P.type != BC_WALL) continue;
    const Blk& B = s.blk[P.blk]; CUCHK(cudaSetDevice(B.dev)); DevMem& D = s.dev[B.dev];
    int n = (P.a1-P.a0+1)*(P.b1-P.b0+1);
    if (n > cap) { if(ox){cudaFree(ox);cudaFree(ocf);cudaFree(ocp);cudaFree(oqw);cudaFree(och);}
      CUCHK(cudaMalloc(&ox,n*4)); CUCHK(cudaMalloc(&ocf,n*4)); CUCHK(cudaMalloc(&ocp,n*4));
      CUCHK(cudaMalloc(&oqw,n*4)); CUCHK(cudaMalloc(&och,n*4)); cap=n; }
    cfKernel<<<(n+127)/128,128>>>(B, P, D.w, 1.f, D.x, D.y, D.z,
                                  s.cfg.mach, s.muinf, Sc, s.pinf, s.cfg.twall, ox, ocf, ocp, oqw, och);
    std::vector<float> h(n); CUCHK(cudaMemcpy(h.data(), ocf, n*4, cudaMemcpyDeviceToHost));
    cf.insert(cf.end(), h.begin(), h.end());
  }
}

// gather the wall SURFACE for a .vtp: per wall face the 4 corner node coords (12 floats),
// and per-face Cp and Cf. Faces concatenated in patch order (a fastest), matching cfKernel.
void wallSurfaceData(Sim& s, std::vector<float>& pts, std::vector<float>& cp, std::vector<float>& cf) {
  pts.clear(); cp.clear(); cf.clear();
  float Sc = 110.4f / s.cfg.tinf;
  static float *ox=nullptr,*ocf=nullptr,*ocp=nullptr,*oqw=nullptr,*och=nullptr; static int cap=0;
  for (auto& P : s.patch) {
    if (P.type != BC_WALL) continue;
    const Blk& B = s.blk[P.blk]; CUCHK(cudaSetDevice(B.dev)); DevMem& D = s.dev[B.dev];
    int nA=P.a1-P.a0+1, nB=P.b1-P.b0+1, n=nA*nB;
    if (n > cap) { if(ox){cudaFree(ox);cudaFree(ocf);cudaFree(ocp);cudaFree(oqw);cudaFree(och);}
      CUCHK(cudaMalloc(&ox,n*4)); CUCHK(cudaMalloc(&ocf,n*4)); CUCHK(cudaMalloc(&ocp,n*4));
      CUCHK(cudaMalloc(&oqw,n*4)); CUCHK(cudaMalloc(&och,n*4)); cap=n; }
    cfKernel<<<(n+127)/128,128>>>(B, P, D.w, 1.f, D.x, D.y, D.z,
                                  s.cfg.mach, s.muinf, Sc, s.pinf, s.cfg.twall, ox, ocf, ocp, oqw, och);
    std::vector<float> hcf(n), hcp(n);
    CUCHK(cudaMemcpy(hcf.data(), ocf, n*4, cudaMemcpyDeviceToHost));
    CUCHK(cudaMemcpy(hcp.data(), ocp, n*4, cudaMemcpyDeviceToHost));
    std::vector<char> hib(B.ncT); CUCHK(cudaMemcpy(hib.data(), D.ib + B.coff, B.ncT, cudaMemcpyDeviceToHost));
    int dir=P.face/2, side=P.face%2;
    int nmC = (dir==0)?B.ni:(dir==1)?B.nj:B.nk; int m0 = side ? nmC-1 : 0;
    int nmN = (dir==0)?B.niN:(dir==1)?B.njN:B.nkN; int fpl = side ? nmN-1 : 0;
    const float *hx=s.hostX(B), *hy=s.hostY(B), *hz=s.hostZ(B);
    for (int t=0; t<n; t++) {
      int a=P.a0+t%nA, b=P.b0+t/nA;
      long wc = (dir==0)?cidx(B,m0,a,b):(dir==1)?cidx(B,b,m0,a):cidx(B,a,b,m0);
      if (hib[wc] != IB_ACTIVE) continue;    // skip blanked singular-cell wall faces
      if (fabsf(hcp[t]) > 3.f || fabsf(hcf[t]) > 0.5f) continue;  // drop singular-junction garbage outliers
      int nd[4][3];
      if (dir==0)      { int v[4][3]={{fpl,a,b},{fpl,a+1,b},{fpl,a+1,b+1},{fpl,a,b+1}}; memcpy(nd,v,sizeof v); }
      else if (dir==1) { int v[4][3]={{b,fpl,a},{b,fpl,a+1},{b+1,fpl,a+1},{b+1,fpl,a}}; memcpy(nd,v,sizeof v); }
      else             { int v[4][3]={{a,b,fpl},{a+1,b,fpl},{a+1,b+1,fpl},{a,b+1,fpl}}; memcpy(nd,v,sizeof v); }
      for (int q=0;q<4;q++){ long p=B.noff+nidx(B,nd[q][0],nd[q][1],nd[q][2]);
        pts.push_back(hx[p]); pts.push_back(hy[p]); pts.push_back(hz[p]); }
      cp.push_back(hcp[t]); cf.push_back(hcf[t]);
    }
  }
}

// per-wall-face instantaneous heat flux q_w (isothermal wall), concatenated in patch order.
// For the wall-heat-flux field-inversion objective. Trivially zero on an adiabatic wall.
void computeWallQw(Sim& s, std::vector<float>& qw) {
  qw.clear();
  float Sc = 110.4f / s.cfg.tinf;
  static float *ox=nullptr,*ocf=nullptr,*ocp=nullptr,*oqw=nullptr,*och=nullptr; static int cap=0;
  for (auto& P : s.patch) {
    if (P.type != BC_WALL) continue;
    const Blk& B = s.blk[P.blk]; CUCHK(cudaSetDevice(B.dev)); DevMem& D = s.dev[B.dev];
    int n = (P.a1-P.a0+1)*(P.b1-P.b0+1);
    if (n > cap) { if(ox){cudaFree(ox);cudaFree(ocf);cudaFree(ocp);cudaFree(oqw);cudaFree(och);}
      CUCHK(cudaMalloc(&ox,n*4)); CUCHK(cudaMalloc(&ocf,n*4)); CUCHK(cudaMalloc(&ocp,n*4));
      CUCHK(cudaMalloc(&oqw,n*4)); CUCHK(cudaMalloc(&och,n*4)); cap=n; }
    cfKernel<<<(n+127)/128,128>>>(B, P, D.w, 1.f, D.x, D.y, D.z,
                                  s.cfg.mach, s.muinf, Sc, s.pinf, s.cfg.twall, ox, ocf, ocp, oqw, och);
    std::vector<float> h(n); CUCHK(cudaMemcpy(h.data(), oqw, n*4, cudaMemcpyDeviceToHost));
    qw.insert(qw.end(), h.begin(), h.end());
  }
}
