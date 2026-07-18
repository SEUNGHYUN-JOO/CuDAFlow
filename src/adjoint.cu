// Discrete adjoint for field-inversion (FIML): the SA production is scaled by a
// per-cell correction beta(x). We form the EXACT discrete Jacobian dR/dQ by
// finite differences with structured graph colouring (the directionally-split
// flux + viscous/SA source give a "star" stencil of +/-3 along each axis plus a
// +/-1 box), solve the transpose adjoint system (dR/dQ)^T psi = -dJ/dQ, and
// assemble dJ/dbeta = dJ/dbeta|_explicit + psi^T dR/dbeta.
//
// The FD Jacobian captures everything the residual sees (reconstruction, AUSMPW+,
// viscous, SA source, boundary conditions via applyBC), so the gradient matches
// brute-force finite differences to FD accuracy. Single block / single GPU.
#include "common.h"
#include "metrics.cuh"
#include <vector>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <utility>
#include <cublas_v2.h>

// residual sign: forward solver drives R = D.r (from computeRHS) to zero.
void syncState(Sim& s);

// ---- structured stencil: cross(+/-3 per axis) U box(+/-1) ----
#define NOFF 39
struct Stencil { int off[NOFF][3]; int n; int P; };
static Stencil buildStencil() {
  Stencil st; st.n = 0; st.P = 7;   // colouring period > 2*halfwidth(3)
  auto add = [&](int a, int b, int c) {
    for (int m = 0; m < st.n; m++) if (st.off[m][0]==a && st.off[m][1]==b && st.off[m][2]==c) return;
    st.off[st.n][0]=a; st.off[st.n][1]=b; st.off[st.n][2]=c; st.n++;
  };
  for (int d = -3; d <= 3; d++) { add(d,0,0); add(0,d,0); add(0,0,d); }   // axis cross +/-3
  for (int a=-1;a<=1;a++) for (int b=-1;b<=1;b++) for (int c=-1;c<=1;c++) add(a,b,c);  // +/-1 box
  return st;
}

// ============================================================ init
void betaInit(Sim& s) {
  if (s.ndev != 1) { fprintf(stderr, "adjoint: single GPU only\n"); exit(1); }
  if (s.blk.size() != 1) fprintf(stderr, "adjoint: validated for single block\n");
  DevMem& D = s.dev[0];
  if (!D.beta) { CUCHK(cudaMalloc(&D.beta, D.totC*4)); std::vector<float> one(D.totC,1.f);
                 CUCHK(cudaMemcpy(D.beta, one.data(), D.totC*4, cudaMemcpyHostToDevice)); }
  CUCHK(cudaMalloc(&D.psi, (long)NV*D.totC*4));
  CUCHK(cudaMalloc(&D.djq, (long)NV*D.totC*4));
  if (!s.cfg.betaFile.empty()) {
    FILE* fp = fopen(s.cfg.betaFile.c_str(), "rb");
    if (fp) {
      const Blk& B = s.blk[0];
      std::vector<float> hb(D.totC, 1.f), interior;
      long ni = (long)B.ni*B.nj*B.nk; interior.resize(ni);
      if (fread(interior.data(), 4, ni, fp) == (size_t)ni) {
        long t = 0;
        for (int k=0;k<B.nk;k++) for (int j=0;j<B.nj;j++) for (int i=0;i<B.ni;i++)
          hb[B.coff + cidx(B,i,j,k)] = interior[t++];
        CUCHK(cudaMemcpy(D.beta, hb.data(), D.totC*4, cudaMemcpyHostToDevice));
        printf("adjoint: beta read from %s\n", s.cfg.betaFile.c_str());
      }
      fclose(fp);
    }
  }
}

// ============================================================ forward solve to steady state
void runForward(Sim& s, int niter, bool verbose) {
  const Cfg& c = s.cfg;
  double res0 = -1;
  auto ramp = [&](int n){ return (c.cflRamp>0 && c.cflMax>c.cfl0) ?
      c.cfl0 + (c.cflMax-c.cfl0)*fminf(1.f,(float)n/c.cflRamp) : c.cfl0; };
  for (int it = 1; it <= niter; it++) {
    float cfl = ramp(it);
    computeRHS(s); computeDt(s, cfl, 0.f); implicitSweeps(s); updateQ(s); syncState(s);
    if (verbose && (it % c.nprint == 0 || it == 1)) {
      double r = resNorm(s); if (res0 < 0) res0 = r;
      printf("  fwd %5d  res %.4e (%.2e)\n", it, r, r/res0);
    }
  }
}

// ============================================================ residual eval R(Q) -> D.r (interior)
static void evalR(Sim& s) { syncState(s); computeRHS(s); }

// ============================================================ objective J and dJ/dQ
// modes: "cd"/"cl" force (0.5*(C-target)^2), "cp" surface pressure match to obj_ref.
static std::vector<float> g_pref;   // reference wall pressures (cp mode), per wall face

double objective(Sim& s) {
  const Cfg& c = s.cfg;
  double J = 0.0;
  if (c.objMode == "cd" || c.objMode == "cl") {
    double F[3]; forces(s, F);
    float alr = c.aoa*(float)M_PI/180.f, qd = 0.5f*c.mach*c.mach*c.aref;
    double val = (c.objMode == "cd") ? (F[0]*cos(alr)+F[1]*sin(alr))/qd
                                     : (-F[0]*sin(alr)+F[1]*cos(alr))/qd;
    J = c.objRaw ? val : 0.5*(val - c.objTarget)*(val - c.objTarget);
  } else if (c.objMode == "cf") {  // skin-friction match: 0.5 sum (Cf - Cf_target)^2
    std::vector<float> cf; computeWallCf(s, cf);
    for (size_t i=0;i<cf.size();i++) { float t=(i<g_pref.size())?g_pref[i]:cf[i];
      J += 0.5*(cf[i]-t)*(cf[i]-t); }
  } else if (c.objMode == "qw") {  // wall heat-flux match: 0.5 sum (q_w - q_w_target)^2
    std::vector<float> qw; computeWallQw(s, qw);
    for (size_t i=0;i<qw.size();i++) { float t=(i<g_pref.size())?g_pref[i]:qw[i];
      J += 0.5*(qw[i]-t)*(qw[i]-t); }
  } else {  // cp: sum over wall faces 0.5 (p_wall - p_ref)^2
    const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
    std::vector<float> hw((long)NV*D.totC);
    CUCHK(cudaMemcpy(hw.data(), D.w, hw.size()*4, cudaMemcpyDeviceToHost));
    long idx = 0;
    for (auto& P : s.patch) {
      if (P.type != BC_WALL) continue;
      int dir = P.face/2, side = P.face%2, nm = (dir==0)?B.ni:(dir==1)?B.nj:B.nk;
      int m0 = side ? nm-1 : 0;
      for (int b=P.b0;b<=P.b1;b++) for (int a=P.a0;a<=P.a1;a++) {
        long cc; if (dir==0) cc=cidx(B,m0,a,b); else if (dir==1) cc=cidx(B,b,m0,a); else cc=cidx(B,a,b,m0);
        float pw = hw[(long)NV*B.coff + 4*B.ncT + cc];
        float pr = (idx < (long)g_pref.size()) ? g_pref[idx] : pw;
        J += 0.5*(pw-pr)*(pw-pr); idx++;
      }
    }
  }
  // Tikhonov regularization on (beta-1)
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  std::vector<float> hb(D.totC), hv(D.totC);
  CUCHK(cudaMemcpy(hb.data(), D.beta, D.totC*4, cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(hv.data(), D.vol, D.totC*4, cudaMemcpyDeviceToHost));
  double Jr = 0;
  for (int k=0;k<B.nk;k++) for (int j=0;j<B.nj;j++) for (int i=0;i<B.ni;i++) {
    long cc = B.coff + cidx(B,i,j,k); Jr += hv[cc]*(hb[cc]-1.)*(hb[cc]-1.);
  }
  return J + 0.5*c.betaReg*Jr;
}

// skin friction Cf as a function of the wall cell's conservative state Q (perfect gas)
__device__ inline float cfFromQ(const float Q[NV], float nx, float ny, float nz, float dn,
                                float inv2M, float muinf, float Sc) {
  float rho=fmaxf(Q[0],1e-8f), ri=1.f/rho;
  float u=Q[1]*ri, v=Q[2]*ri, w=Q[3]*ri;
  float p=fmaxf(GM1*(Q[4]-0.5f*(Q[1]*Q[1]+Q[2]*Q[2]+Q[3]*Q[3])*ri), 1e-8f);
  float un=u*nx+v*ny+w*nz, utx=u-un*nx;
  float T=GAM*p/rho, mul=sutherland(T,muinf,Sc);
  return mul*utx/dn*inv2M;
}
// batched dJ/dQ for the Cf objective: one thread per wall face computes (Cf-target)*dCf/dQ
// entirely locally (Cf depends only on the wall cell). Replaces the O(1000) sequential FD
// evals of the generic path with a single kernel launch.
__global__ void cfDJDQKernel(Blk B, Patch P, const float* __restrict__ q, const float* __restrict__ tgt,
    int tgtOff, int ntgt, const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
    float mach, float muinf, float Sc, float* __restrict__ djq) {
  int nA=P.a1-P.a0+1, nB=P.b1-P.b0+1;
  int t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=nA*nB) return;
  int a=P.a0+t%nA, b=P.b0+t/nA;
  int dir=P.face/2, side=P.face%2, nmDir=(dir==0)?B.ni:(dir==1)?B.nj:B.nk;
  long o=(long)NV*B.coff, ncT=B.ncT;
  float S[3],C[3]; int fpl=side?nmDir:0;
  if(dir==0)faceI(B,x,y,z,fpl,a,b,S,C); else if(dir==1)faceJ(B,x,y,z,b,fpl,a,S,C); else faceK(B,x,y,z,a,b,fpl,S,C);
  float sg=side?1.f:-1.f; S[0]*=sg;S[1]*=sg;S[2]*=sg;
  float am=sqrtf(S[0]*S[0]+S[1]*S[1]+S[2]*S[2])+1e-30f;
  float nx=S[0]/am,ny=S[1]/am,nz=S[2]/am;
  int m0=side?nmDir-1:0; long c0;
  if(dir==0)c0=cidx(B,m0,a,b); else if(dir==1)c0=cidx(B,b,m0,a); else c0=cidx(B,a,b,m0);
  float cc[3];
  if(dir==0)cellCenter(B,x,y,z,m0,a,b,cc); else if(dir==1)cellCenter(B,x,y,z,b,m0,a,cc); else cellCenter(B,x,y,z,a,b,m0,cc);
  float dn=fabsf((cc[0]-C[0])*nx+(cc[1]-C[1])*ny+(cc[2]-C[2])*nz)+1e-30f;
  float inv2M=1.f/(0.5f*mach*mach);
  float Q[NV]; for(int k=0;k<NV;k++) Q[k]=q[o+k*ncT+c0];
  float Cf0=cfFromQ(Q,nx,ny,nz,dn,inv2M,muinf,Sc);
  int idx=tgtOff+t; float resid=Cf0 - ((idx<ntgt)?tgt[idx]:Cf0);
  for(int k=0;k<5;k++){
    float eps=1e-4f*fmaxf(fabsf(Q[k]),1e-3f), sv=Q[k];
    Q[k]=sv+eps; float cp=cfFromQ(Q,nx,ny,nz,dn,inv2M,muinf,Sc);
    Q[k]=sv-eps; float cm=cfFromQ(Q,nx,ny,nz,dn,inv2M,muinf,Sc); Q[k]=sv;
    djq[o+k*ncT+c0]=resid*(cp-cm)/(2.f*eps);
  }
  djq[o+5*ncT+c0]=0.f;
}

// wall heat flux q_w = k dT/dn (k = mu/(GM1 Pr)) as a function of the wall cell's Q; Tw=twall
__device__ inline float qwFromQ(const float Q[NV], float dn, float muinf, float Sc, float twall) {
  float rho=fmaxf(Q[0],1e-8f), ri=1.f/rho;
  float p=fmaxf(GM1*(Q[4]-0.5f*(Q[1]*Q[1]+Q[2]*Q[2]+Q[3]*Q[3])*ri), 1e-8f);
  float T=GAM*p/rho, mul=sutherland(T,muinf,Sc);
  float Tw=(twall>0.f)?twall:T;                 // adiabatic -> Tw=T -> q_w=0
  return (mul/(GM1*PRL))*(T-Tw)/dn;
}
// batched dJ/dQ for the heat-flux objective (one thread per wall face; q_w is local)
__global__ void qwDJDQKernel(Blk B, Patch P, const float* __restrict__ q, const float* __restrict__ tgt,
    int tgtOff, int ntgt, const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
    float muinf, float Sc, float twall, float* __restrict__ djq) {
  int nA=P.a1-P.a0+1, nB=P.b1-P.b0+1;
  int t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=nA*nB) return;
  int a=P.a0+t%nA, b=P.b0+t/nA;
  int dir=P.face/2, side=P.face%2, nmDir=(dir==0)?B.ni:(dir==1)?B.nj:B.nk;
  long o=(long)NV*B.coff, ncT=B.ncT;
  float S[3],C[3]; int fpl=side?nmDir:0;
  if(dir==0)faceI(B,x,y,z,fpl,a,b,S,C); else if(dir==1)faceJ(B,x,y,z,b,fpl,a,S,C); else faceK(B,x,y,z,a,b,fpl,S,C);
  float sg=side?1.f:-1.f; S[0]*=sg;S[1]*=sg;S[2]*=sg;
  float am=sqrtf(S[0]*S[0]+S[1]*S[1]+S[2]*S[2])+1e-30f; float nx=S[0]/am,ny=S[1]/am,nz=S[2]/am;
  int m0=side?nmDir-1:0; long c0;
  if(dir==0)c0=cidx(B,m0,a,b); else if(dir==1)c0=cidx(B,b,m0,a); else c0=cidx(B,a,b,m0);
  float cc[3];
  if(dir==0)cellCenter(B,x,y,z,m0,a,b,cc); else if(dir==1)cellCenter(B,x,y,z,b,m0,a,cc); else cellCenter(B,x,y,z,a,b,m0,cc);
  float dn=fabsf((cc[0]-C[0])*nx+(cc[1]-C[1])*ny+(cc[2]-C[2])*nz)+1e-30f;
  float Q[NV]; for(int k=0;k<NV;k++) Q[k]=q[o+k*ncT+c0];
  float qw0=qwFromQ(Q,dn,muinf,Sc,twall);
  int idx=tgtOff+t; float resid=qw0-((idx<ntgt)?tgt[idx]:qw0);
  for(int k=0;k<5;k++){
    float eps=1e-4f*fmaxf(fabsf(Q[k]),1e-3f), sv=Q[k];
    Q[k]=sv+eps; float p1=qwFromQ(Q,dn,muinf,Sc,twall);
    Q[k]=sv-eps; float m1=qwFromQ(Q,dn,muinf,Sc,twall); Q[k]=sv;
    djq[o+k*ncT+c0]=resid*(p1-m1)/(2.f*eps);
  }
  djq[o+5*ncT+c0]=0.f;
}

// dJ/dQ by finite differences over WALL-adjacent interior cells (where J depends on Q)
void computeDJDQ(Sim& s) {
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  if (s.cfg.adjAD && (s.cfg.objMode=="cd" || s.cfg.objMode=="cl")) {
    void computeDJDQ_AD(Sim&); computeDJDQ_AD(s); return;   // exact AD dJ/dQ (src/cuad_jac.cu)
  }
  CUCHK(cudaMemset(D.djq, 0, (long)NV*D.totC*4));
  if (s.cfg.objMode == "cf" || s.cfg.objMode == "qw") {   // batched local path
    static float* dTgt=nullptr; static int tcap=0; int nsz=(int)g_pref.size();
    if (nsz > tcap) { if(dTgt) cudaFree(dTgt); CUCHK(cudaMalloc(&dTgt, nsz*4)); tcap=nsz; }
    if (nsz) CUCHK(cudaMemcpy(dTgt, g_pref.data(), nsz*4, cudaMemcpyHostToDevice));
    float Sc=110.4f/s.cfg.tinf; int off=0;
    for (auto& P : s.patch) {
      if (P.type != BC_WALL) continue;
      int nf=(P.a1-P.a0+1)*(P.b1-P.b0+1);
      if (s.cfg.objMode == "qw")
        qwDJDQKernel<<<(nf+127)/128,128>>>(B,P,D.q,dTgt,off,nsz,D.x,D.y,D.z,s.muinf,Sc,s.cfg.twall,D.djq);
      else
        cfDJDQKernel<<<(nf+127)/128,128>>>(B,P,D.q,dTgt,off,nsz,D.x,D.y,D.z,s.cfg.mach,s.muinf,Sc,D.djq);
      off += nf;
    }
    return;
  }
  // collect wall interior cells (unique)
  std::vector<long> wcells;
  for (auto& P : s.patch) {
    if (P.type != BC_WALL) continue;
    int dir=P.face/2, side=P.face%2, nm=(dir==0)?B.ni:(dir==1)?B.nj:B.nk; int m0=side?nm-1:0;
    for (int b=P.b0;b<=P.b1;b++) for (int a=P.a0;a<=P.a1;a++) {
      long cc; if(dir==0)cc=cidx(B,m0,a,b); else if(dir==1)cc=cidx(B,b,m0,a); else cc=cidx(B,a,b,m0);
      wcells.push_back(cc);
    }
  }
  std::sort(wcells.begin(), wcells.end()); wcells.erase(std::unique(wcells.begin(),wcells.end()), wcells.end());
  long o = (long)NV*B.coff;
  std::vector<float> hq((long)NV*D.totC);
  CUCHK(cudaMemcpy(hq.data(), D.q, hq.size()*4, cudaMemcpyDeviceToHost));
  double J0 = objective(s);
  std::vector<float> hdj((long)NV*D.totC, 0.f);
  // wall-based objectives (cd/cl/cp/cf) read only the wall cell's own primitives, so
  // cons2prim suffices per perturbation -- far cheaper than a full syncState (BC + the
  // 1000s of periodic match pairs) which is the FIML-loop bottleneck.
  for (long cc : wcells) for (int v = 0; v < NV; v++) {
    long a = o + v*B.ncT + cc;
    float q0 = hq[a], eps = 1e-4f*fmaxf(fabsf(q0), 1e-3f);
    float qn = q0 + eps;
    CUCHK(cudaMemcpy(D.q + a, &qn, 4, cudaMemcpyHostToDevice));
    cons2prim(s);
    double Jp = objective(s);
    float qm = q0 - eps;                                   // CENTRAL difference: the one-sided
    CUCHK(cudaMemcpy(D.q + a, &qm, 4, cudaMemcpyHostToDevice)); // FP32 form cancels badly for CD
    cons2prim(s);                                          // (per-wall-cell dCD is tiny vs CD).
    double Jm = objective(s);
    CUCHK(cudaMemcpy(D.q + a, &q0, 4, cudaMemcpyHostToDevice));
    hdj[a] = (float)((Jp - Jm)/(2.0*eps));
  }
  cons2prim(s);
  CUCHK(cudaMemcpy(D.djq, hdj.data(), hdj.size()*4, cudaMemcpyHostToDevice));
}

// ============================================================ FD-coloured Jacobian dR/dQ
// jac layout: [interior cell i][offset o][row r][col v] = dR_{i,r}/dQ_{i+off[o],v}
static Stencil gSt;
static long jacStride() { return (long)NOFF*NV*NV; }

void buildJacobian(Sim& s) {
  gSt = buildStencil();
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  // periodic i-seam: colouring must divide B.ni (else seam/diagonal blocks alias);
  // exact +/-3 stencil needs P > 6.
  if (s.cfg.adjSeam) { int P=7; while (P<B.ni && (B.ni%P)!=0) P++; gSt.P=P; }
  long ni = (long)B.ni*B.nj*B.nk;
  if (!D.jac) CUCHK(cudaMalloc(&D.jac, ni * jacStride() * 4));
  CUCHK(cudaMemset(D.jac, 0, ni*jacStride()*4));
  long o = (long)NV*B.coff;
  std::vector<float> hq((long)NV*D.totC), R0((long)NV*D.totC), Rp((long)NV*D.totC);
  CUCHK(cudaMemcpy(hq.data(), D.q, hq.size()*4, cudaMemcpyDeviceToHost));
  evalR(s);
  CUCHK(cudaMemcpy(R0.data(), D.r, R0.size()*4, cudaMemcpyDeviceToHost));
  std::vector<float> hjac(ni*jacStride(), 0.f);

  // cuad EXACT AD tangent path: instead of central-FD of R, seed a colored unit dQ and
  // read the exact directional derivative dR = (dR/dQ) dQ (flux+viscous+BC+SA). Same
  // colouring/attribution as the FD path; column = exact (no cancellation -> no 6.85% error).
  void cuadTangentResidualDev(Sim&, float*, float*);   // src/cuad_jac.cu
  bool adMode = s.cfg.adjAD;
  static float *d_qdJ=nullptr, *d_rdJ=nullptr; static long capJ=0;
  if (adMode) { long NCj=(long)NV*D.totC;
    if (capJ<NCj){ if(d_qdJ)cudaFree(d_qdJ); if(d_rdJ)cudaFree(d_rdJ);
                   CUCHK(cudaMalloc(&d_qdJ,NCj*4)); CUCHK(cudaMalloc(&d_rdJ,NCj*4)); capJ=NCj; }
    syncState(s);   // ensure D.w consistent with D.q for the tangent base state
  }

  int P = gSt.P, ncol = P*P*P;
  std::vector<float> Rm((long)NV*D.totC);
  for (int col = 0; col < ncol; col++) {
    int ci = col/(P*P), cj = (col/P)%P, ck = col%P;
    for (int v = 0; v < NV; v++) {
      // perturb all interior cells whose (i%P,j%P,k%P)==(ci,cj,ck), variable v
      std::vector<std::pair<long,float>> pert;
      for (int k=0;k<B.nk;k++) for (int j=0;j<B.nj;j++) for (int i=0;i<B.ni;i++) {
        if (i%P!=ci || j%P!=cj || k%P!=ck) continue;
        long cc = cidx(B,i,j,k); long a = o + v*B.ncT + cc;
        float q0 = hq[a], eps = 3e-4f*fmaxf(fabsf(q0),1e-3f);
        pert.push_back({a, eps});
        if (!adMode) { float qn = q0 + eps; CUCHK(cudaMemcpy(D.q+a, &qn, 4, cudaMemcpyHostToDevice)); }
      }
      if (pert.empty()) continue;
      if (adMode) {
        // seed d_qdJ = 1 at the colored cells' variable v (0 elsewhere) -> exact column
        std::vector<float> hqd((long)NV*D.totC, 0.f);
        for (auto& pr : pert) hqd[pr.first] = 1.f;
        CUCHK(cudaMemcpy(d_qdJ, hqd.data(), hqd.size()*4, cudaMemcpyHostToDevice));
        cuadTangentResidualDev(s, d_qdJ, d_rdJ);
        CUCHK(cudaMemcpy(Rp.data(), d_rdJ, Rp.size()*4, cudaMemcpyDeviceToHost));  // Rp := exact dR
      } else {
        evalR(s);
        CUCHK(cudaMemcpy(Rp.data(), D.r, Rp.size()*4, cudaMemcpyDeviceToHost));
        for (auto& pr : pert) { float qm = hq[pr.first]-pr.second; CUCHK(cudaMemcpy(D.q+pr.first,&qm,4,cudaMemcpyHostToDevice)); }
        evalR(s);
        CUCHK(cudaMemcpy(Rm.data(), D.r, Rm.size()*4, cudaMemcpyDeviceToHost));
        for (auto& pr : pert) CUCHK(cudaMemcpy(D.q+pr.first, &hq[pr.first], 4, cudaMemcpyHostToDevice));
      }
      long li = 0;
      for (int k=0;k<B.nk;k++) for (int j=0;j<B.nj;j++) for (int i=0;i<B.ni;i++, li++) {
        for (int oo = 0; oo < gSt.n; oo++) {
          int nix=i+gSt.off[oo][0], njx=j+gSt.off[oo][1], nkx=k+gSt.off[oo][2];
          if (s.cfg.adjSeam) { if(nix<0) nix+=B.ni; else if(nix>=B.ni) nix-=B.ni; } // periodic i-seam
          if (nix<0||njx<0||nkx<0||nix>=B.ni||njx>=B.nj||nkx>=B.nk) continue;
          if (nix%P!=ci || njx%P!=cj || nkx%P!=ck) continue;
          long cc = cidx(B,i,j,k);
          long ja = o + v*B.ncT + cidx(B,nix,njx,nkx);
          float eps = 3e-4f*fmaxf(fabsf(hq[ja]),1e-3f);
          for (int r=0;r<NV;r++) {
            float dR = adMode ? Rp[o + r*B.ncT + cc]
                              : (Rp[o + r*B.ncT + cc] - Rm[o + r*B.ncT + cc]) / (2.f*eps);
            hjac[li*jacStride() + (long)oo*NV*NV + r*NV + v] = std::isfinite(dR) ? dR : 0.f;
          }
        }
      }
    }
  }
  syncState(s);
  CUCHK(cudaMemcpy(D.jac, hjac.data(), hjac.size()*4, cudaMemcpyHostToDevice));
  double mx=0; long nnan=0; for(float x:hjac){ if(!std::isfinite(x)) nnan++; else mx=fmax(mx,(double)fabsf(x)); }
  printf("  jacobian: max|entry|=%.3e, non-finite=%ld\n", mx, nnan);
  if (adMode) {
    // verify assembly completeness: gJac*qdot should reproduce the validated tangent residual
    // dR (else gSt is missing couplings). Random interior qdot.
    std::vector<float> hqd((long)NV*D.totC, 0.f);
    for (int k=0;k<B.nk;k++) for(int j=0;j<B.nj;j++) for(int i=0;i<B.ni;i++){ long cc=cidx(B,i,j,k);
      for(int v=0;v<NV;v++) hqd[o+v*B.ncT+cc]=0.02f*sinf(1.7f*(v+6*(i+7*j+11*k))); }
    CUCHK(cudaMemcpy(d_qdJ,hqd.data(),hqd.size()*4,cudaMemcpyHostToDevice));
    cuadTangentResidualDev(s, d_qdJ, d_rdJ);
    std::vector<float> dR((long)NV*D.totC); CUCHK(cudaMemcpy(dR.data(),d_rdJ,dR.size()*4,cudaMemcpyDeviceToHost));
    double n=0,d2=0; long li=0; int mi=(B.ni>8)?4:0,mj=(B.nj>8)?4:0,mk=(B.nk>8)?4:0;
    for (int k=0;k<B.nk;k++) for(int j=0;j<B.nj;j++) for(int i=0;i<B.ni;i++,li++){
      bool inside = (i>=mi&&i<B.ni-mi&&j>=mj&&j<B.nj-mj&&k>=mk&&k<B.nk-mk);
      if(!inside) continue;
      long cc=cidx(B,i,j,k);
      for(int r=0;r<NV;r++){ double jv=0;
        for(int oo=0;oo<gSt.n;oo++){ int nix=i+gSt.off[oo][0],njx=j+gSt.off[oo][1],nkx=k+gSt.off[oo][2];
          if(s.cfg.adjSeam){ if(nix<0)nix+=B.ni; else if(nix>=B.ni)nix-=B.ni; }
          if(nix<0||njx<0||nkx<0||nix>=B.ni||njx>=B.nj||nkx>=B.nk) continue;
          long nc=cidx(B,nix,njx,nkx);
          for(int v=0;v<NV;v++) jv += (double)hjac[li*jacStride()+(long)oo*NV*NV+r*NV+v]*hqd[o+v*B.ncT+nc]; }
        double e=jv-dR[o+r*B.ncT+cc]; n+=e*e; d2+=dR[o+r*B.ncT+cc]*dR[o+r*B.ncT+cc]; }
    }
    printf("  AD-jac assembly check: ||gJac*q - dR||/||dR|| = %.3e (0=complete)\n", sqrt(n/(d2+1e-30)));
  }
}

// ============================================================ transpose apply  y = J^T x  (interior)
// (J^T x)_{j,v} = sum_o sum_r jac(j-off[o], o, r, v) * x_{j-off[o], r}
__global__ void jtKernel(Blk B, const float* __restrict__ jac, const int* __restrict__ off, int noff,
                         const float* __restrict__ x, float* __restrict__ y, long jstride) {
  long ni = (long)B.ni*B.nj*B.nk;
  for (long t = blockIdx.x*(long)blockDim.x+threadIdx.x; t < ni; t += (long)gridDim.x*blockDim.x) {
    int i=t%B.ni, j=(t/B.ni)%B.nj, k=t/((long)B.ni*B.nj);
    float acc[NV]; for(int v=0;v<NV;v++) acc[v]=0.f;
    for (int oo=0; oo<noff; oo++) {
      int mi=i-off[3*oo], mj=j-off[3*oo+1], mk=k-off[3*oo+2];       // source cell m = j-off
      if (mi<0||mj<0||mk<0||mi>=B.ni||mj>=B.nj||mk>=B.nk) continue;
      long lm = ((long)mk*B.nj + mj)*B.ni + mi;
      const float* blk = jac + lm*jstride + (long)oo*NV*NV;         // jac(m, oo, r, v)
      float xr[NV];
      long cm = (long)NV*B.coff + cidx(B,mi,mj,mk);
      for (int r=0;r<NV;r++) xr[r] = x[cm + (long)r*B.ncT];
      for (int v=0;v<NV;v++) { float a=0; for(int r=0;r<NV;r++) a += blk[r*NV+v]*xr[r]; acc[v]+=a; }
    }
    long c = (long)NV*B.coff + cidx(B,i,j,k);
    for (int v=0;v<NV;v++) y[c + (long)v*B.ncT] = acc[v];
  }
}

// block-diagonal (center offset) preconditioner: invert 6x6 diagonal block^T
__global__ void blockDiagInv(Blk B, const float* __restrict__ jac, int centerOff, long jstride, float* __restrict__ dinv) {
  long ni = (long)B.ni*B.nj*B.nk;
  for (long t = blockIdx.x*(long)blockDim.x+threadIdx.x; t < ni; t += (long)gridDim.x*blockDim.x) {
    int i=t%B.ni, j=(t/B.ni)%B.nj, k=t/((long)B.ni*B.nj);
    long li = ((long)k*B.nj+j)*B.ni+i;
    const float* blk = jac + li*jstride + (long)centerOff*NV*NV;
    // A^T (we solve J^T): use transpose of the center block
    float A[NV][NV], I[NV][NV];
    for(int r=0;r<NV;r++) for(int v=0;v<NV;v++){ A[r][v]=blk[v*NV+r]; I[r][v]=(r==v)?1.f:0.f; }
    for(int p=0;p<NV;p++){
      float d=A[p][p]; if(fabsf(d)<1e-20f) d=(d<0?-1e-20f:1e-20f);
      float id=1.f/d; for(int v=0;v<NV;v++){A[p][v]*=id; I[p][v]*=id;}
      for(int r=0;r<NV;r++) if(r!=p){ float f=A[r][p]; for(int v=0;v<NV;v++){A[r][v]-=f*A[p][v]; I[r][v]-=f*I[p][v];}}
    }
    float* out = dinv + li*NV*NV;
    for(int r=0;r<NV;r++) for(int v=0;v<NV;v++) out[r*NV+v]=I[r][v];
  }
}

// ============================================================ host adjoint solve (BiCGSTAB)
static std::vector<float> gJac;    // host copy of the Jacobian [ni*jstride]
static int gni, gnj, gnk; static long gNi;

// keep a host copy of the Jacobian from buildJacobian
static void stashJac(Sim& s) {
  const Blk& B = s.blk[0];
  gni=B.ni; gnj=B.nj; gnk=B.nk; gNi=(long)B.ni*B.nj*B.nk;
  gJac.assign(gNi*jacStride(), 0.f);
  CUCHK(cudaMemcpy(gJac.data(), s.dev[0].jac, gJac.size()*4, cudaMemcpyDeviceToHost));
}

static inline long liIdx(int i,int j,int k){ return ((long)k*gnj+j)*gni+i; }

// y = J^T x   (compact interior, NV per cell, layout [li*NV + v])
static void jTapply(const std::vector<double>& x, std::vector<double>& y) {
  y.assign(gNi*NV, 0.0);
  for (int k=0;k<gnk;k++) for (int j=0;j<gnj;j++) for (int i=0;i<gni;i++) {
    long lj = liIdx(i,j,k);
    double acc[NV]={0,0,0,0,0,0};
    for (int oo=0; oo<gSt.n; oo++) {
      int mi=i-gSt.off[oo][0], mj=j-gSt.off[oo][1], mk=k-gSt.off[oo][2];
      if (mi<0||mj<0||mk<0||mi>=gni||mj>=gnj||mk>=gnk) continue;
      long lm=liIdx(mi,mj,mk);
      const float* blk=&gJac[lm*jacStride() + (long)oo*NV*NV];
      for (int v=0;v<NV;v++){ double a=0; for(int r=0;r<NV;r++) a+=blk[r*NV+v]*x[lm*NV+r]; acc[v]+=a; }
    }
    for (int v=0;v<NV;v++) y[lj*NV+v]=acc[v];
  }
}

// ============================================================ first-order-Jacobian preconditioner
// (Kenway, Mader, He & Martins, "Effective adjoint approaches for CFD", PAS 2019.)
// The exact high-order Jacobian is only APPLIED (jTapply); the preconditioner is built
// from a separate FIRST-ORDER approximate Jacobian: pure-upwind reconstruction gives a
// compact +/-1 stencil with strong diagonal dominance (upwind dissipation), which is
// exactly what ILU factors well. We assemble it by the same colored FD (period-3
// colouring on the +/-1 box), transpose it, and factor block-ILU(0); GMRES is
// right-preconditioned so the monitored residual is the true one.
#define NPOFF 27
static Stencil gPSt;                 // +/-1 box stencil of the 1st-order scheme
static std::vector<float> gPjac;     // [gNi * NPOFF*NV*NV]: dR1_i/dQ_{i+off}
static long pjacStride() { return (long)NPOFF*NV*NV; }
static int gPOpp[NPOFF], gPCenter = -1;

static Stencil buildPCStencil() {
  Stencil st; st.n = 0; st.P = 3;                       // halfwidth 1 -> period 3
  for (int a=-1;a<=1;a++) for (int b=-1;b<=1;b++) for (int c=-1;c<=1;c++) {
    st.off[st.n][0]=a; st.off[st.n][1]=b; st.off[st.n][2]=c; st.n++; }
  return st;
}

// colored-FD Jacobian of the FIRST-ORDER residual (order=1, no limiter/blend/sensor)
static void buildPCJacobian(Sim& s) {
  gPSt = buildPCStencil();
  for (int o=0;o<gPSt.n;o++) {
    if (!gPSt.off[o][0] && !gPSt.off[o][1] && !gPSt.off[o][2]) gPCenter = o;
    for (int p=0;p<gPSt.n;p++)
      if (gPSt.off[p][0]==-gPSt.off[o][0] && gPSt.off[p][1]==-gPSt.off[o][1] && gPSt.off[p][2]==-gPSt.off[o][2])
        gPOpp[o] = p;
  }
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  // For the periodic i-seam (imin<->imax O-grid) the colouring must divide B.ni,
  // else i=0 and i=ni-1 alias to the same colour and corrupt the seam/diagonal
  // blocks. Bump the period to the smallest divisor of B.ni that is >= 3.
  if (s.cfg.adjSeam) { int P=3; while (P<B.ni && (B.ni%P)!=0) P++; gPSt.P=P; }
  long ni = (long)B.ni*B.nj*B.nk;
  gPjac.assign(ni*pjacStride(), 0.f);
  // force the first-order spatial scheme for the PC residual
  Cfg& c = s.cfg;
  int o0=c.order, l0=c.limiter, k0=c.kep, ss0=c.shockSensor; float c60=c.central6;
  c.order=1; c.limiter=0; c.kep=0; c.shockSensor=0; c.central6=0.f;
  long o = (long)NV*B.coff;
  std::vector<float> hq((long)NV*D.totC), Rp((long)NV*D.totC), Rm((long)NV*D.totC);
  CUCHK(cudaMemcpy(hq.data(), D.q, hq.size()*4, cudaMemcpyDeviceToHost));
  int P = gPSt.P, ncol = P*P*P;
  for (int col = 0; col < ncol; col++) {
    int ci = col/(P*P), cj = (col/P)%P, ck = col%P;
    for (int v = 0; v < NV; v++) {
      std::vector<std::pair<long,float>> pert;
      for (int k=0;k<B.nk;k++) for (int j=0;j<B.nj;j++) for (int i=0;i<B.ni;i++) {
        if (i%P!=ci || j%P!=cj || k%P!=ck) continue;
        long cc = cidx(B,i,j,k); long a = o + v*B.ncT + cc;
        float q0 = hq[a], eps = 3e-4f*fmaxf(fabsf(q0),1e-3f);
        pert.push_back({a, eps});
        float qn = q0 + eps; CUCHK(cudaMemcpy(D.q+a, &qn, 4, cudaMemcpyHostToDevice));
      }
      if (pert.empty()) continue;
      evalR(s); CUCHK(cudaMemcpy(Rp.data(), D.r, Rp.size()*4, cudaMemcpyDeviceToHost));
      for (auto& pr : pert) { float qm = hq[pr.first]-pr.second; CUCHK(cudaMemcpy(D.q+pr.first,&qm,4,cudaMemcpyHostToDevice)); }
      evalR(s); CUCHK(cudaMemcpy(Rm.data(), D.r, Rm.size()*4, cudaMemcpyDeviceToHost));
      for (auto& pr : pert) CUCHK(cudaMemcpy(D.q+pr.first, &hq[pr.first], 4, cudaMemcpyHostToDevice));
      long li = 0;
      for (int k=0;k<B.nk;k++) for (int j=0;j<B.nj;j++) for (int i=0;i<B.ni;i++, li++) {
        for (int oo = 0; oo < gPSt.n; oo++) {
          int nix=i+gPSt.off[oo][0], njx=j+gPSt.off[oo][1], nkx=k+gPSt.off[oo][2];
          if (s.cfg.adjSeam) { if(nix<0) nix+=B.ni; else if(nix>=B.ni) nix-=B.ni; } // periodic i-seam
          if (nix<0||njx<0||nkx<0||nix>=B.ni||njx>=B.nj||nkx>=B.nk) continue;
          if (nix%P!=ci || njx%P!=cj || nkx%P!=ck) continue;
          long cc = cidx(B,i,j,k);
          long ja = o + v*B.ncT + cidx(B,nix,njx,nkx);
          float eps = 3e-4f*fmaxf(fabsf(hq[ja]),1e-3f);
          for (int r=0;r<NV;r++) {
            float dR = (Rp[o + r*B.ncT + cc] - Rm[o + r*B.ncT + cc]) / (2.f*eps);
            gPjac[li*pjacStride() + (long)oo*NV*NV + r*NV + v] = std::isfinite(dR) ? dR : 0.f;
          }
        }
      }
    }
  }
  c.order=o0; c.limiter=l0; c.kep=k0; c.shockSensor=ss0; c.central6=c60;
  syncState(s);
}

// transposed PC-matrix block At_{i,i+off[oo]} = (pjac[i+off][opp(oo)])^T
static inline void atBlock(long liNb, int oo, double At[NV][NV]) {
  const float* blk = &gPjac[liNb*pjacStride() + (long)gPOpp[oo]*NV*NV];
  for (int r=0;r<NV;r++) for (int v=0;v<NV;v++) At[r][v] = blk[v*NV + r];
}

// block-ILU(0) on the transposed first-order Jacobian: modified diagonal blocks
// D~_i = At_ii - sum_{face-lower j} At_ij D~_j^{-1} At_ji  (7-point fill pattern),
// off-diagonal blocks used unmodified in the L/U triangular sweeps.
static std::vector<double> gILUDinv;   // [gNi*NV*NV], stores D~^{-1}
static bool inv6(double A[NV][NV], double I[NV][NV]) {
  for (int r=0;r<NV;r++) for (int v=0;v<NV;v++) I[r][v] = (r==v);
  for (int p=0;p<NV;p++) {
    int piv=p; double mx=fabs(A[p][p]);
    for (int r=p+1;r<NV;r++) if (fabs(A[r][p])>mx) { mx=fabs(A[r][p]); piv=r; }
    if (mx < 1e-14) return false;
    if (piv!=p) for (int v=0;v<NV;v++) { std::swap(A[p][v],A[piv][v]); std::swap(I[p][v],I[piv][v]); }
    double id=1.0/A[p][p];
    for (int v=0;v<NV;v++) { A[p][v]*=id; I[p][v]*=id; }
    for (int r=0;r<NV;r++) if (r!=p) { double f=A[r][p];
      for (int v=0;v<NV;v++) { A[r][v]-=f*A[p][v]; I[r][v]-=f*I[p][v]; } }
  }
  return true;
}

static void buildILU() {
  gILUDinv.assign(gNi*NV*NV, 0.0);
  const int fd[3][3] = {{-1,0,0},{0,-1,0},{0,0,-1}};   // face-lower neighbours
  long nsing = 0;
  for (int k=0;k<gnk;k++) for (int j=0;j<gnj;j++) for (int i=0;i<gni;i++) {
    long li = liIdx(i,j,k);
    double Dm[NV][NV];
    atBlock(li, gPCenter, Dm);                          // At_ii (transpose handled via opp(center)=center)
    for (int d=0; d<3; d++) {
      int mi=i+fd[d][0], mj=j+fd[d][1], mk=k+fd[d][2];
      if (mi<0||mj<0||mk<0) continue;
      long lm = liIdx(mi,mj,mk);
      // locate the stencil offset index for this face direction
      int ooL=-1;
      for (int oo=0;oo<gPSt.n;oo++)
        if (gPSt.off[oo][0]==fd[d][0] && gPSt.off[oo][1]==fd[d][1] && gPSt.off[oo][2]==fd[d][2]) ooL=oo;
      double L[NV][NV], U[NV][NV];
      atBlock(lm, ooL, L);                              // L_ij = At_{i,j} = (pjac[j][opp(ooL)])^T
      { // U_ji = At_{j,i} = (A_{i,j})^T = (dR1_i/dQ_j)^T = (pjac[i][ooL])^T
        const float* blk = &gPjac[li*pjacStride() + (long)ooL*NV*NV];
        for (int r=0;r<NV;r++) for (int v=0;v<NV;v++) U[r][v] = blk[v*NV + r];
      }
      // Dm -= L * D~_j^{-1} * U
      const double* Dji = &gILUDinv[lm*NV*NV];
      double T[NV][NV];
      for (int r=0;r<NV;r++) for (int v=0;v<NV;v++) { double a=0;
        for (int m=0;m<NV;m++) a += L[r][m]*Dji[m*NV+v]; T[r][v]=a; }
      for (int r=0;r<NV;r++) for (int v=0;v<NV;v++) { double a=0;
        for (int m=0;m<NV;m++) a += T[r][m]*U[m][v]; Dm[r][v]-=a; }
    }
    double I[NV][NV];
    if (!inv6(Dm, I)) { nsing++; for (int r=0;r<NV;r++) for (int v=0;v<NV;v++) I[r][v]=(r==v); }
    for (int r=0;r<NV;r++) for (int v=0;v<NV;v++) gILUDinv[li*NV*NV + r*NV + v] = I[r][v];
  }
  if (nsing) printf("  ILU: %ld singular diagonal blocks (identity fallback)\n", nsing);
}

// apply z = M^{-1} x with M = (D~+L) D~^{-1} (D~+U): forward then backward block sweep
static void precondILU(const std::vector<double>& x, std::vector<double>& z) {
  static std::vector<double> u; u.assign(gNi*NV, 0.0);
  z.assign(gNi*NV, 0.0);
  double s[NV], At[NV][NV];
  // forward: (D~+L) u = x   (all lexicographically-lower neighbour blocks in L)
  for (int k=0;k<gnk;k++) for (int j=0;j<gnj;j++) for (int i=0;i<gni;i++) {
    long li = liIdx(i,j,k);
    for (int v=0;v<NV;v++) s[v] = x[li*NV+v];
    for (int oo=0;oo<gPSt.n;oo++) {
      if (oo==gPCenter) continue;
      int mi=i+gPSt.off[oo][0], mj=j+gPSt.off[oo][1], mk=k+gPSt.off[oo][2];
      if (mi<0||mj<0||mk<0||mi>=gni||mj>=gnj||mk>=gnk) continue;
      long lm = liIdx(mi,mj,mk);
      if (lm >= li) continue;                            // lower triangle only
      atBlock(lm, oo, At);
      for (int r=0;r<NV;r++) { double a=0; for (int v=0;v<NV;v++) a += At[r][v]*u[lm*NV+v]; s[r]-=a; }
    }
    const double* Di = &gILUDinv[li*NV*NV];
    for (int r=0;r<NV;r++) { double a=0; for (int v=0;v<NV;v++) a += Di[r*NV+v]*s[v]; u[li*NV+r]=a; }
  }
  // backward: (I + D~^{-1} U) z = u
  for (int k=gnk-1;k>=0;k--) for (int j=gnj-1;j>=0;j--) for (int i=gni-1;i>=0;i--) {
    long li = liIdx(i,j,k);
    for (int v=0;v<NV;v++) s[v] = 0.0;
    for (int oo=0;oo<gPSt.n;oo++) {
      if (oo==gPCenter) continue;
      int mi=i+gPSt.off[oo][0], mj=j+gPSt.off[oo][1], mk=k+gPSt.off[oo][2];
      if (mi<0||mj<0||mk<0||mi>=gni||mj>=gnj||mk>=gnk) continue;
      long lm = liIdx(mi,mj,mk);
      if (lm <= li) continue;                            // upper triangle only
      atBlock(lm, oo, At);
      for (int r=0;r<NV;r++) { double a=0; for (int v=0;v<NV;v++) a += At[r][v]*z[lm*NV+v]; s[r]-=a; }
    }
    const double* Di = &gILUDinv[li*NV*NV];
    for (int r=0;r<NV;r++) { double a=0; for (int v=0;v<NV;v++) a += Di[r*NV+v]*s[v]; z[li*NV+r]=u[li*NV+r]+a; }
  }
}
static double vdot(const std::vector<double>&a,const std::vector<double>&b){ double s=0; for(size_t i=0;i<a.size();i++) s+=a[i]*b[i]; return s; }

// y = J1^T x  -- transpose matvec with the COMPACT 1st-order Jacobian (matrix-free mode).
// (J1^T x)_{c,v} = sum_oo sum_r pjac[m=c-off[oo], oo, r, v] * x_{m,r}.
static void jTapply1(const std::vector<double>& x, std::vector<double>& y) {
  y.assign(gNi*NV, 0.0);
  for (int k=0;k<gnk;k++) for (int j=0;j<gnj;j++) for (int i=0;i<gni;i++) {
    long lj = liIdx(i,j,k);
    double acc[NV]={0,0,0,0,0,0};
    for (int oo=0; oo<gPSt.n; oo++) {
      int mi=i-gPSt.off[oo][0], mj=j-gPSt.off[oo][1], mk=k-gPSt.off[oo][2];
      if (mi<0||mj<0||mk<0||mi>=gni||mj>=gnj||mk>=gnk) continue;
      long lm=liIdx(mi,mj,mk);
      const float* blk=&gPjac[lm*pjacStride() + (long)oo*NV*NV];
      for (int v=0;v<NV;v++){ double a=0; for(int r=0;r<NV;r++) a+=blk[r*NV+v]*x[lm*NV+r]; acc[v]+=a; }
    }
    for (int v=0;v<NV;v++) y[lj*NV+v]=acc[v];
  }
}

// exact matrix-free operator: y = J^T x via the hand-coded reverse-mode adjoint of the
// FULL residual (convective + viscous + SA source) plus the BC transpose. No stored
// Jacobian -- the true high-order transpose, machine-exact, assembled by atomicAdd scatter.
__global__ void cons2primTK(Blk B, const float* q, const float* wbar, const char* ib, float* qbar);
__global__ void saJTxWbarK(Blk B, const float* w, const float* x, const float* xg, const float* yg,
    const float* zg, const float* vol, const float* wd, const char* ib, const float* beta,
    float muinf, float Sc, float* wbar);
static Sim* gSimPtr = nullptr;
static float *dXe=nullptr, *dQe=nullptr, *dWe=nullptr;
static void exactJTx(const std::vector<double>& xc, std::vector<double>& yc) {
  Sim& s=*gSimPtr; const Blk& B=s.blk[0]; DevMem& D=s.dev[0];
  long np=(long)NV*D.totC, o=(long)NV*B.coff, nn=(long)B.ni*B.nj*B.nk;
  int nb=(int)std::min((nn+255)/256,(long)65535);
  if(!dXe){ CUCHK(cudaMalloc(&dXe,np*4)); CUCHK(cudaMalloc(&dQe,np*4)); CUCHK(cudaMalloc(&dWe,np*4)); }
  std::vector<float> hx(np,0.f);
  for(int k=0;k<gnk;k++)for(int j=0;j<gnj;j++)for(int i=0;i<gni;i++){ long li=liIdx(i,j,k),c=cidx(B,i,j,k);
    for(int v=0;v<NV;v++) hx[o+v*B.ncT+c]=(float)xc[li*NV+v]; }
  CUCHK(cudaMemcpy(dXe,hx.data(),np*4,cudaMemcpyHostToDevice));
  cons2prim(s); applyBC(s);                                  // BC-consistent ghosts in D.w
  CUCHK(cudaMemset(dWe,0,np*4));
  convFluxJTx(s,dXe,dWe); viscFluxJTx(s,dXe,dWe);
  saJTxWbarK<<<nb,256>>>(B,D.w,dXe,D.x,D.y,D.z,D.vol,D.wd,D.ib,D.beta,s.muinf,110.4f/s.cfg.tinf,dWe);
  bcFluxJTx(s,dWe);                                          // fold ghost W-bar into interior
  cons2primTK<<<nb,256>>>(B,D.q,dWe,D.ib,dQe);
  std::vector<float> hq(np); CUCHK(cudaMemcpy(hq.data(),dQe,np*4,cudaMemcpyDeviceToHost));
  yc.assign(gNi*NV,0.0);
  for(int k=0;k<gnk;k++)for(int j=0;j<gnj;j++)for(int i=0;i<gni;i++){ long li=liIdx(i,j,k),c=cidx(B,i,j,k);
    for(int v=0;v<NV;v++) yc[li*NV+v]=hq[o+v*B.ncT+c]; }
}

// operator dispatch: 0 stored exact FD Jacobian, 1 matrix-free 1st-order, 2 exact matrix-free reverse
static int gUseMF = 0;
static void applyAT(const std::vector<double>& x, std::vector<double>& y) {
  if (gUseMF==2) exactJTx(x, y); else if (gUseMF==1) jTapply1(x, y); else jTapply(x, y);
}

// RIGHT-preconditioned restarted GMRES(m) for A x = b, A = J^T, M^-1 = block-ILU(0)
// of the transposed first-order Jacobian (PETSc GMRES + ILU-preconditioned
// approximate Jacobian, right preconditioning so the monitored residual is the TRUE
// residual). Solves A M^-1 y = b, then x = M^-1 y.
static double gmresSolve(const std::vector<double>& b, std::vector<double>& x,
                         double tol, int m, int maxOuter, bool verbose) {
  long n = (long)b.size();
  std::vector<double> tmp(n), tmp2(n), w(n), r(n);
  double bnrm = sqrt(vdot(b, b)); if (bnrm < 1e-300) bnrm = 1.0;
  std::vector<std::vector<double>> V(m+1, std::vector<double>(n, 0.0));
  std::vector<double> H((m+1)*m), cs(m), sn(m), y(m+1);
  int totalit = 0; double rn = 1e30;
  for (int outer = 0; outer < maxOuter; outer++) {
    applyAT(x, tmp); for (long i=0;i<n;i++) r[i] = b[i]-tmp[i];       // true residual
    double beta = sqrt(vdot(r,r)); rn = beta/bnrm;
    if (rn < tol) break;
    for (long i=0;i<n;i++) V[0][i] = r[i]/beta;
    std::fill(y.begin(), y.end(), 0.0); y[0] = beta;
    std::fill(H.begin(), H.end(), 0.0);
    int kk;
    for (kk = 0; kk < m; kk++) {
      precondILU(V[kk], tmp2); applyAT(tmp2, w);                      // w = A M^-1 v_kk
      for (int i=0;i<=kk;i++) { double h=vdot(w,V[i]); H[i*m+kk]=h; for(long q=0;q<n;q++) w[q]-=h*V[i][q]; }
      double hkk = sqrt(vdot(w,w)); H[(kk+1)*m+kk]=hkk;
      if (hkk > 1e-300) for(long q=0;q<n;q++) V[kk+1][q]=w[q]/hkk;
      for (int i=0;i<kk;i++) { double t1=H[i*m+kk], t2=H[(i+1)*m+kk];
        H[i*m+kk]=cs[i]*t1+sn[i]*t2; H[(i+1)*m+kk]=-sn[i]*t1+cs[i]*t2; }
      double h1=H[kk*m+kk], h2=H[(kk+1)*m+kk], rr=hypot(h1,h2); if(rr<1e-300) rr=1e-300;
      cs[kk]=h1/rr; sn[kk]=h2/rr;
      H[kk*m+kk]=cs[kk]*h1+sn[kk]*h2; H[(kk+1)*m+kk]=0.0;
      double t1=cs[kk]*y[kk], t2=-sn[kk]*y[kk]; y[kk]=t1; y[kk+1]=t2;
      rn = fabs(y[kk+1])/bnrm; totalit++;
      if (verbose && totalit%25==0) printf("  adj gmres %4d  |r|/|b| %.3e\n", totalit, rn);
      if (rn < tol) { kk++; break; }
    }
    int kd = kk; std::vector<double> yk(kd);
    for (int i=kd-1;i>=0;i--){ double su=y[i]; for(int jj=i+1;jj<kd;jj++) su-=H[i*m+jj]*yk[jj];
      yk[i]=su/((fabs(H[i*m+i])>1e-300)?H[i*m+i]:1e-300); }
    for (long q=0;q<n;q++) tmp[q]=0.0;
    for (int i=0;i<kd;i++) for(long q=0;q<n;q++) tmp[q]+=yk[i]*V[i][q];
    precondILU(tmp, tmp2);                                            // x += M^-1 (V y)
    for (long q=0;q<n;q++) x[q]+=tmp2[q];
    if (rn < tol) break;
  }
  return rn;
}

// ============================================================ GPU matrix-free adjoint solve
// Device linear algebra for mf mode: matvec y=J1^T x and a multi-colour block symmetric
// Gauss-Seidel preconditioner (both use only the compact 1st-order Jacobian). GMRES vector
// ops run through cuBLAS in double precision; the small Hessenberg/Givens stay on host.
// The 27-point stencil is coloured by (i,j,k) parity (4 colours in 2D, 8 in 3D): same-colour
// cells are never neighbours, so each colour sweep is fully parallel -- unlike a lexicographic
// ILU whose triangular solves are sequential recurrences.
static float*  dPjac1 = nullptr;    // [gNi * NPOFF*NV*NV] device 1st-order Jacobian
static int*    dPoff1 = nullptr;    // [NPOFF*3] device stencil offsets
static double* dCinv1 = nullptr;    // [gNi * NV*NV] transposed centre-block inverse
static double* dCp1 = nullptr;      // [gNi * NV*NV] Thomas C' scratch (j-line solve)
static double* dDp1 = nullptr;      // [gNi * NV]    Thomas d' scratch
static double *dV=nullptr,*dr=nullptr,*dw=nullptr,*dt2=nullptr,*dvy=nullptr,*dAx=nullptr;
static cublasHandle_t gCub = nullptr;
static int gMFm = 60;

__global__ void jt1Kernel(int ni,int nj,int nk, const float* __restrict__ pjac,
                          const int* __restrict__ off, int noff, long stride,
                          const double* __restrict__ x, double* __restrict__ y) {
  long n=(long)ni*nj*nk;
  for(long t=blockIdx.x*(long)blockDim.x+threadIdx.x; t<n; t+=(long)gridDim.x*blockDim.x){
    int i=t%ni, j=(t/ni)%nj, k=t/((long)ni*nj);
    double acc[NV]; for(int v=0;v<NV;v++) acc[v]=0.0;
    for(int oo=0;oo<noff;oo++){
      int mi=i-off[oo*3], mj=j-off[oo*3+1], mk=k-off[oo*3+2];
      if(mi<0||mj<0||mk<0||mi>=ni||mj>=nj||mk>=nk) continue;
      long lm=((long)mk*nj+mj)*ni+mi;
      const float* blk=pjac+lm*stride+(long)oo*NV*NV;
      for(int v=0;v<NV;v++){ double a=0; for(int r=0;r<NV;r++) a+=blk[r*NV+v]*x[lm*NV+r]; acc[v]+=a; }
    }
    for(int v=0;v<NV;v++) y[t*NV+v]=acc[v];
  }
}

// per-cell inverse of the transposed centre block (+ tiny relative regularization)
__global__ void cinv1Kernel(int ni,int nj,int nk, const float* __restrict__ pjac,
                            int centerOff, long stride, double* __restrict__ cinv) {
  long n=(long)ni*nj*nk;
  for(long t=blockIdx.x*(long)blockDim.x+threadIdx.x; t<n; t+=(long)gridDim.x*blockDim.x){
    const float* blk=pjac+t*stride+(long)centerOff*NV*NV;
    double A[NV][NV], I[NV][NV];
    for(int r=0;r<NV;r++) for(int v=0;v<NV;v++){ A[r][v]=blk[v*NV+r]; I[r][v]=(r==v)?1.0:0.0; } // transpose
    for(int p=0;p<NV;p++){
      int piv=p; double mx=fabs(A[p][p]);
      for(int r=p+1;r<NV;r++) if(fabs(A[r][p])>mx){mx=fabs(A[r][p]);piv=r;}
      if(piv!=p) for(int v=0;v<NV;v++){ double s=A[p][v];A[p][v]=A[piv][v];A[piv][v]=s; s=I[p][v];I[p][v]=I[piv][v];I[piv][v]=s; }
      double d=A[p][p]; if(fabs(d)<1e-30) d=(d<0?-1e-30:1e-30);
      double id=1.0/d; for(int v=0;v<NV;v++){A[p][v]*=id;I[p][v]*=id;}
      for(int r=0;r<NV;r++) if(r!=p){ double f=A[r][p]; for(int v=0;v<NV;v++){A[r][v]-=f*A[p][v];I[r][v]-=f*I[p][v];} }
    }
    double* out=cinv+t*NV*NV;
    for(int r=0;r<NV;r++) for(int v=0;v<NV;v++) out[r*NV+v]=I[r][v];
  }
}

// 6x6 in-register solve of A y = rhs (Gauss-Jordan with partial pivoting), rhs overwritten by y
__device__ inline void blkSolve6(double A[NV][NV], double y[NV]) {
  for(int p=0;p<NV;p++){
    int piv=p; double mx=fabs(A[p][p]);
    for(int r=p+1;r<NV;r++) if(fabs(A[r][p])>mx){mx=fabs(A[r][p]);piv=r;}
    if(piv!=p){ for(int v=0;v<NV;v++){double s=A[p][v];A[p][v]=A[piv][v];A[piv][v]=s;} double s=y[p];y[p]=y[piv];y[piv]=s; }
    double d=A[p][p]; if(fabs(d)<1e-30) d=(d<0?-1e-30:1e-30); double id=1.0/d;
    for(int v=0;v<NV;v++) A[p][v]*=id; y[p]*=id;
    for(int r=0;r<NV;r++) if(r!=p){ double f=A[r][p]; for(int v=0;v<NV;v++) A[r][v]-=f*A[p][v]; y[r]-=f*y[p]; }
  }
}
// 6x6 * 6x6 -> C = M^-1 * B  (solve M C = B, columns of B)
__device__ inline void blkMatSolve6(double M[NV][NV], const double B[NV][NV], double C[NV][NV]) {
  double A[NV][NV], col[NV];
  for(int c=0;c<NV;c++){
    for(int r=0;r<NV;r++){ for(int v=0;v<NV;v++) A[r][v]=M[r][v]; col[r]=B[r][c]; }
    blkSolve6(A,col);
    for(int r=0;r<NV;r++) C[r][c]=col[r];
  }
}

// generic line-implicit block Gauss-Seidel along one axis (0=i,1=j,2=k): one thread per
// line, red/black-coloured by the two transverse indices' parity. Solves the block-
// tridiagonal along the axis exactly (block Thomas); off-line couplings frozen from z.
// Applied alternately along i and j (ADI) so BOTH the streamwise-convection and the
// stretched wall-normal coupling are captured -- point/single-line relaxation stalls
// because it resolves only one of these. C'/d' live in cell-indexed global scratch.
__device__ inline void cellIJK(int axis,int pos,int t1,int t2,int ni,int nj,int nk,int& i,int& j,int& k){
  if(axis==0){ i=pos; j=t1; k=t2; } else if(axis==1){ i=t1; j=pos; k=t2; } else { i=t1; j=t2; k=pos; }
}
__global__ void lineGSK(int ni,int nj,int nk,int axis,int color, const float* __restrict__ pjac,
                        const int* __restrict__ off, int noff, long stride,
                        const double* __restrict__ rhs, double* __restrict__ z,
                        double* __restrict__ Cp, double* __restrict__ dp, int subOff, int supOff, int cocen) {
  int La = (axis==0)?ni:(axis==1)?nj:nk;
  int T1 = (axis==0)?nj:ni;                       // transverse extent 1
  int T2 = (axis==0)?nk:(axis==1)?nk:nj;          // transverse extent 2
  long nline=(long)T1*T2;
  for(long L=blockIdx.x*(long)blockDim.x+threadIdx.x; L<nline; L+=(long)gridDim.x*blockDim.x){
    int t1=L%T1, t2=L/T1;
    if( ((t1&1)+2*(t2&1)) != color ) continue;
    int i,j,k; long lprev=-1;
    for(int p=0;p<La;p++){                          // forward Thomas
      cellIJK(axis,p,t1,t2,ni,nj,nk,i,j,k); long c=((long)k*nj+j)*ni+i;
      double b[NV][NV], d[NV];
      const float* bc=pjac+c*stride+(long)cocen*NV*NV;
      for(int r=0;r<NV;r++) for(int v=0;v<NV;v++) b[r][v]=bc[v*NV+r];
      for(int r=0;r<NV;r++) d[r]=rhs[c*NV+r];
      for(int oo=0;oo<noff;oo++){
        if(oo==cocen||oo==subOff||oo==supOff) continue;    // skip center & axis +/-1 (tridiag)
        int mi=i-off[oo*3], mj=j-off[oo*3+1], mk=k-off[oo*3+2];
        if(mi<0||mj<0||mk<0||mi>=ni||mj>=nj||mk>=nk) continue;
        long lm=((long)mk*nj+mj)*ni+mi;
        const float* blk=pjac+lm*stride+(long)oo*NV*NV;
        for(int v=0;v<NV;v++){ double a=0; for(int r=0;r<NV;r++) a+=blk[r*NV+v]*z[lm*NV+r]; d[v]-=a; }
      }
      if(p>0){                                      // sub block couples pos-1: (pjac[prev, supOff])^T
        const float* as=pjac+lprev*stride+(long)supOff*NV*NV; double a[NV][NV];
        for(int r=0;r<NV;r++) for(int v=0;v<NV;v++) a[r][v]=as[v*NV+r];
        const double* Cpm=Cp+lprev*NV*NV; const double* dpm=dp+lprev*NV;
        for(int r=0;r<NV;r++){ for(int v=0;v<NV;v++){ double s=0; for(int q=0;q<NV;q++) s+=a[r][q]*Cpm[q*NV+v]; b[r][v]-=s; }
                               double sd=0; for(int q=0;q<NV;q++) sd+=a[r][q]*dpm[q]; d[r]-=sd; }
      }
      double Cj[NV][NV];
      if(p<La-1){                                   // super block couples pos+1: (pjac[next, subOff])^T
        int ni2,nj2,nk2; cellIJK(axis,p+1,t1,t2,ni,nj,nk,ni2,nj2,nk2); long cpp=((long)nk2*nj+nj2)*ni+ni2;
        const float* cs=pjac+cpp*stride+(long)subOff*NV*NV; double cc[NV][NV];
        for(int r=0;r<NV;r++) for(int v=0;v<NV;v++) cc[r][v]=cs[v*NV+r];
        blkMatSolve6(b,cc,Cj);
        double* Cpo=Cp+c*NV*NV; for(int r=0;r<NV;r++) for(int v=0;v<NV;v++) Cpo[r*NV+v]=Cj[r][v];
      }
      blkSolve6(b,d);
      double* dpo=dp+c*NV; for(int r=0;r<NV;r++) dpo[r]=d[r];
      lprev=c;
    }
    long lnext=-1;
    for(int p=La-1;p>=0;p--){                        // back substitution
      cellIJK(axis,p,t1,t2,ni,nj,nk,i,j,k); long c=((long)k*nj+j)*ni+i;
      const double* dpc=dp+c*NV; double zc[NV]; for(int r=0;r<NV;r++) zc[r]=dpc[r];
      if(p<La-1){ const double* Cpc=Cp+c*NV*NV;
        for(int r=0;r<NV;r++){ double s=0; for(int v=0;v<NV;v++) s+=Cpc[r*NV+v]*z[lnext*NV+v]; zc[r]-=s; } }
      for(int r=0;r<NV;r++) z[c*NV+r]=zc[r];
      lnext=c;
    }
  }
}

static inline int nblk(long n){ return (int)std::min((n+255)/256,(long)65535); }
static int gPim=-1,gPip=-1,gPjm=-1,gPjp=-1;   // stencil indices of (-1,0,0)/(+1,0,0)/(0,-1,0)/(0,+1,0)

// z = M^-1 rhs : alternating-direction (i then j) symmetric red/black line-GS sweeps
static void precondMF_GPU(long n, const double* rhs, double* z, int ni,int nj,int nk,long stride,int noff) {
  CUCHK(cudaMemset(z, 0, n*sizeof(double)));
  int nci=(nk>1)?4:2, ncj=(nk>1)?4:2;
  int nbi=nblk((long)nj*nk), nbj=nblk((long)ni*nk);
  for(int sw=0; sw<2; sw++){
    for(int c=0;c<ncj;c++)    lineGSK<<<nbj,128>>>(ni,nj,nk,1,c,dPjac1,dPoff1,noff,stride,rhs,z,dCp1,dDp1,gPjm,gPjp,gPCenter); // j-lines
    for(int c=0;c<nci;c++)    lineGSK<<<nbi,128>>>(ni,nj,nk,0,c,dPjac1,dPoff1,noff,stride,rhs,z,dCp1,dDp1,gPim,gPip,gPCenter); // i-lines
    for(int c=nci-1;c>=0;c--) lineGSK<<<nbi,128>>>(ni,nj,nk,0,c,dPjac1,dPoff1,noff,stride,rhs,z,dCp1,dDp1,gPim,gPip,gPCenter);
    for(int c=ncj-1;c>=0;c--) lineGSK<<<nbj,128>>>(ni,nj,nk,1,c,dPjac1,dPoff1,noff,stride,rhs,z,dCp1,dDp1,gPjm,gPjp,gPCenter);
  }
}

// compact(double [li*NV+v]) <-> padded(float [o+v*ncT+c]) index remap (li == lexicographic)
__global__ void scatterCompactK(Blk B, int ni,int nj,int nk, const double* __restrict__ dx, float* __restrict__ xpad) {
  long o=(long)NV*B.coff, n=(long)ni*nj*nk;
  for(long t=blockIdx.x*(long)blockDim.x+threadIdx.x; t<n; t+=(long)gridDim.x*blockDim.x){
    int i=t%ni, j=(t/ni)%nj, k=t/((long)ni*nj); long c=cidx(B,i,j,k);
    for(int v=0;v<NV;v++) xpad[o+v*B.ncT+c]=(float)dx[t*NV+v];
  }
}
__global__ void gatherCompactK(Blk B, int ni,int nj,int nk, const float* __restrict__ qpad, double* __restrict__ dy) {
  long o=(long)NV*B.coff, n=(long)ni*nj*nk;
  for(long t=blockIdx.x*(long)blockDim.x+threadIdx.x; t<n; t+=(long)gridDim.x*blockDim.x){
    int i=t%ni, j=(t/ni)%nj, k=t/((long)ni*nj); long c=cidx(B,i,j,k);
    for(int v=0;v<NV;v++) dy[t*NV+v]=(double)qpad[o+v*B.ncT+c];
  }
}
// GPU-resident exact operator y = J^T x (compact double): scatter -> hand-coded reverse
// chain (D.w fixed, set once) -> gather. No host round-trip, no cons2prim/applyBC per matvec.
static bool gExactMF = false;
static void exactJTx_devOp(const double* dx, double* dy) {
  Sim& s=*gSimPtr; const Blk& B=s.blk[0]; DevMem& D=s.dev[0];
  long np=(long)NV*D.totC, nn=(long)B.ni*B.nj*B.nk; int nb=nblk(nn);
  if(!dXe){ CUCHK(cudaMalloc(&dXe,np*4)); CUCHK(cudaMalloc(&dQe,np*4)); CUCHK(cudaMalloc(&dWe,np*4)); }
  CUCHK(cudaMemset(dXe,0,np*4));
  scatterCompactK<<<nb,256>>>(B,B.ni,B.nj,B.nk,dx,dXe);
  CUCHK(cudaMemset(dWe,0,np*4));
  convFluxJTx(s,dXe,dWe); viscFluxJTx(s,dXe,dWe);
  saJTxWbarK<<<nb,256>>>(B,D.w,dXe,D.x,D.y,D.z,D.vol,D.wd,D.ib,D.beta,s.muinf,110.4f/s.cfg.tinf,dWe);
  bcFluxJTx(s,dWe);
  cons2primTK<<<nb,256>>>(B,D.q,dWe,D.ib,dQe);
  gatherCompactK<<<nb,256>>>(B,B.ni,B.nj,B.nk,dQe,dy);
}

// right-preconditioned GMRES(m) entirely on device (cuBLAS vector ops). Returns |r|/|b|.
// operator = 1st-order jt1Kernel (mode 1) or GPU-resident exact reverse (mode 2, gExactMF).
static double gmresSolveMF_GPU(long n, double* dx, const double* db, double tol,
                               int m, int maxOuter, bool verbose, int ni,int nj,int nk,long stride,int noff) {
  int nb=nblk((long)ni*nj*nk);
  auto A = [&](const double* in, double* out){
    if(gExactMF) exactJTx_devOp(in,out);
    else jt1Kernel<<<nb,256>>>(ni,nj,nk,dPjac1,dPoff1,noff,stride,in,out); };
  double bnrm; cublasDnrm2(gCub,n,db,1,&bnrm); if(bnrm<1e-300) bnrm=1.0;
  std::vector<double> H((m+1)*m), cs(m), sn(m), y(m+1);
  double rn=1e30; int totalit=0;
  for(int outer=0; outer<maxOuter; outer++){
    A(dx,dAx);                                                        // r = b - A x
    cublasDcopy(gCub,n,db,1,dr,1); double m1=-1.0; cublasDaxpy(gCub,n,&m1,dAx,1,dr,1);
    double beta; cublasDnrm2(gCub,n,dr,1,&beta); rn=beta/bnrm;
    if(rn<tol) break;
    double inv=1.0/beta; cublasDcopy(gCub,n,dr,1,dV,1); cublasDscal(gCub,n,&inv,dV,1);
    std::fill(y.begin(),y.end(),0.0); y[0]=beta; std::fill(H.begin(),H.end(),0.0);
    int kk;
    for(kk=0;kk<m;kk++){
      precondMF_GPU(n,dV+(long)kk*n,dt2,ni,nj,nk,stride,noff); A(dt2,dw);   // w = A M^-1 v_kk
      for(int i=0;i<=kk;i++){ double h; cublasDdot(gCub,n,dw,1,dV+(long)i*n,1,&h);
        H[i*m+kk]=h; double mh=-h; cublasDaxpy(gCub,n,&mh,dV+(long)i*n,1,dw,1); }
      double hkk; cublasDnrm2(gCub,n,dw,1,&hkk); H[(kk+1)*m+kk]=hkk;
      if(hkk>1e-300){ double ih=1.0/hkk; cublasDcopy(gCub,n,dw,1,dV+(long)(kk+1)*n,1); cublasDscal(gCub,n,&ih,dV+(long)(kk+1)*n,1); }
      for(int i=0;i<kk;i++){ double t1=H[i*m+kk],t2=H[(i+1)*m+kk];
        H[i*m+kk]=cs[i]*t1+sn[i]*t2; H[(i+1)*m+kk]=-sn[i]*t1+cs[i]*t2; }
      double h1=H[kk*m+kk],h2=H[(kk+1)*m+kk],rr=hypot(h1,h2); if(rr<1e-300) rr=1e-300;
      cs[kk]=h1/rr; sn[kk]=h2/rr; H[kk*m+kk]=cs[kk]*h1+sn[kk]*h2; H[(kk+1)*m+kk]=0.0;
      double t1=cs[kk]*y[kk]; y[kk+1]=-sn[kk]*y[kk]; y[kk]=t1;
      rn=fabs(y[kk+1])/bnrm; totalit++;
      if(verbose && totalit%25==0) printf("  adj gmres(gpu) %4d  |r|/|b| %.3e\n", totalit, rn);
      if(rn<tol){ kk++; break; }
    }
    int kd=kk; std::vector<double> yk(kd);
    for(int i=kd-1;i>=0;i--){ double su=y[i]; for(int jj=i+1;jj<kd;jj++) su-=H[i*m+jj]*yk[jj];
      yk[i]=su/((fabs(H[i*m+i])>1e-300)?H[i*m+i]:1e-300); }
    CUCHK(cudaMemset(dvy,0,n*sizeof(double)));
    for(int i=0;i<kd;i++){ cublasDaxpy(gCub,n,&yk[i],dV+(long)i*n,1,dvy,1); }
    precondMF_GPU(n,dvy,dt2,ni,nj,nk,stride,noff);                    // x += M^-1 (V y)
    double one=1.0; cublasDaxpy(gCub,n,&one,dt2,1,dx,1);
    if(rn<tol) break;
  }
  return rn;
}

// preconditioned Richardson (piggyback / fixed-point) adjoint: psi_{k+1} = psi_k +
// omega * M^-1 (b - A psi_k), with A = (dR/dQ)^T (reverse-mode matvec) and M^-1 the
// ADI preconditioner. Converges at the forward pseudo-time rate and never solves the
// near-singular steady operator directly, so it does not stall or amplify the
// marginal mode the way GMRES does. Returns the final |r|/|b|.
static double richardsonSolveMF_GPU(long n, double* dx, const double* db, int maxit,
                                    double omega, bool verbose, int ni,int nj,int nk,
                                    long stride,int noff) {
  int nb=nblk((long)ni*nj*nk);
  auto A = [&](const double* in, double* out){
    if(gExactMF) exactJTx_devOp(in,out);
    else jt1Kernel<<<nb,256>>>(ni,nj,nk,dPjac1,dPoff1,noff,stride,in,out); };
  double bnrm; cublasDnrm2(gCub,n,db,1,&bnrm); if(bnrm<1e-300) bnrm=1.0;
  double rn=1e30;
  for(int k=0;k<maxit;k++){
    A(dx,dAx);                                             // A psi
    cublasDcopy(gCub,n,db,1,dr,1);                         // r = b
    double m1=-1.0; cublasDaxpy(gCub,n,&m1,dAx,1,dr,1);    // r = b - A psi
    double rnorm; cublasDnrm2(gCub,n,dr,1,&rnorm); rn=rnorm/bnrm;
    if(verbose && k%50==0) printf("  adj richardson %5d  |r|/|b| %.3e\n", k, rn);
    if(rn<1e-8) break;
    precondMF_GPU(n,dr,dt2,ni,nj,nk,stride,noff);          // z = M^-1 r
    cublasDaxpy(gCub,n,&omega,dt2,1,dx,1);                 // psi += omega z
  }
  return rn;
}

// build device 1st-order Jacobian + centre inverse, run GPU GMRES, return psi (compact host)
static double solveAdjointMF_GPU(Sim& s, const std::vector<double>& bHost, std::vector<double>& psiHost) {
  const Blk& B=s.blk[0];
  long ni=(long)B.ni*B.nj*B.nk, n=ni*NV, stride=pjacStride();
  if(!gCub) cublasCreate(&gCub);
  if(!dPjac1){
    CUCHK(cudaMalloc(&dPjac1, ni*stride*4));
    CUCHK(cudaMalloc(&dPoff1, (long)gPSt.n*3*4));
    CUCHK(cudaMalloc(&dCinv1, ni*NV*NV*8));
    CUCHK(cudaMalloc(&dCp1, ni*NV*NV*8)); CUCHK(cudaMalloc(&dDp1, ni*NV*8));
    CUCHK(cudaMalloc(&dr,n*8)); CUCHK(cudaMalloc(&dw,n*8)); CUCHK(cudaMalloc(&dt2,n*8));
    CUCHK(cudaMalloc(&dvy,n*8)); CUCHK(cudaMalloc(&dAx,n*8));
    CUCHK(cudaMalloc(&dV,(long)(gMFm+1)*n*8));
    std::vector<int> off(gPSt.n*3);
    for(int o=0;o<gPSt.n;o++){ int a=gPSt.off[o][0],b=gPSt.off[o][1],c=gPSt.off[o][2];
      off[o*3]=a; off[o*3+1]=b; off[o*3+2]=c;
      if(a==-1&&b==0&&c==0) gPim=o;   if(a==1&&b==0&&c==0) gPip=o;
      if(a==0&&b==-1&&c==0) gPjm=o;   if(a==0&&b==1&&c==0) gPjp=o; }
    CUCHK(cudaMemcpy(dPoff1, off.data(), (long)gPSt.n*3*4, cudaMemcpyHostToDevice));
  }
  CUCHK(cudaMemcpy(dPjac1, gPjac.data(), ni*stride*4, cudaMemcpyHostToDevice));
  double *dx,*db; CUCHK(cudaMalloc(&dx,n*8)); CUCHK(cudaMalloc(&db,n*8));
  CUCHK(cudaMemset(dx,0,n*8));
  CUCHK(cudaMemcpy(db, bHost.data(), n*8, cudaMemcpyHostToDevice));
  // capped tol/restarts: for FIML a moderately-converged adjoint gives a good-enough
  // descent direction. On periodic-seam O-grids the 1st-order operator/ADI omit the wrap
  // coupling, so the last orders of the linear residual stall -- capping avoids wasting
  // thousands of stalled matvecs per gradient.
  double rn = (s.cfg.adjFixedPoint > 0)
      ? richardsonSolveMF_GPU(n,dx,db, s.cfg.adjFixedPoint, s.cfg.adjOmega, false,
                              B.ni,B.nj,B.nk,stride,gPSt.n)
      : gmresSolveMF_GPU(n,dx,db,1e-6,gMFm,5,false,B.ni,B.nj,B.nk,stride,gPSt.n);
  psiHost.assign(n,0.0);
  CUCHK(cudaMemcpy(psiHost.data(), dx, n*8, cudaMemcpyDeviceToHost));
  cudaFree(dx); cudaFree(db);
  return rn;
}

// ---- PETSc adjoint (adjoint_petsc.cpp) ----
extern "C" double petscAdjSolve2(int n, int bs,
    long nA, const int* browA, const int* bcolA, const double* blocksA,
    long nP, const int* browP, const int* bcolP, const double* blocksP,
    const double* b, double* x, int maxit, double rtol, int ilu_levels, int verbose);

// Assemble the transpose adjoint matrix M = J^T from a stored Jacobian + stencil
// as block triples (interior stencil + O-grid periodic i-seam).
static void assembleAdjBlocks(Sim& s, const std::vector<float>& Jac,
                              const Stencil& St, long stride,
                              std::vector<int>& brow, std::vector<int>& bcol,
                              std::vector<double>& blocks) {
  brow.clear(); bcol.clear(); blocks.clear();
  brow.reserve((long)gNi * St.n);
  for (int k=0;k<gnk;k++) for (int j=0;j<gnj;j++) for (int i=0;i<gni;i++) {
    long lm = liIdx(i,j,k);
    for (int oo=0; oo<St.n; oo++) {
      int ii=i+St.off[oo][0], jj=j+St.off[oo][1], kk=k+St.off[oo][2];
      if (s.cfg.adjSeam) { if(ii<0) ii+=gni; else if(ii>=gni) ii-=gni; } // periodic i-seam
      if (ii<0||ii>=gni||jj<0||jj>=gnj||kk<0||kk>=gnk) continue;
      long lj = liIdx(ii,jj,kk);
      const float* blk = &Jac[lm*stride + (long)oo*NV*NV];
      bool nz=false; for(int e=0;e<NV*NV;e++) if(blk[e]!=0.f){nz=true;break;}
      if(!nz) continue;
      brow.push_back((int)lj); bcol.push_back((int)lm);
      for (int v=0;v<NV;v++) for (int r=0;r<NV;r++) blocks.push_back((double)blk[r*NV+v]); // J^T block
    }
  }
}

// Operator/preconditioner structure: operator = EXACT Jacobian (gJac, matvec only), preconditioner
// = 1st-order Jacobian (gPjac, ILU-factored). Solve J^T psi = b with PETSc GMRES.
static double petscAdjointSolve(Sim& s, const std::vector<double>& b,
                                std::vector<double>& psi) {
  std::vector<int> browA, bcolA, browP, bcolP;
  std::vector<double> blocksA, blocksP;
  bool exact = !gJac.empty();
  if (exact) assembleAdjBlocks(s, gJac, gSt, jacStride(), browA, bcolA, blocksA);
  else       assembleAdjBlocks(s, gPjac, gPSt, pjacStride(), browA, bcolA, blocksA);
  assembleAdjBlocks(s, gPjac, gPSt, pjacStride(), browP, bcolP, blocksP);   // 1st-order PC
  printf("  adj PETSc: operator=%s (%ld blk), PC=1st-order (%ld blk)\n",
         exact?"EXACT":"1st-order", (long)browA.size(), (long)browP.size());
  psi.assign((long)gNi*NV, 0.0);
  return petscAdjSolve2((int)gNi, NV,
      (long)browA.size(), browA.data(), bcolA.data(), blocksA.data(),
      (long)browP.size(), browP.data(), bcolP.data(), blocksP.data(),
      b.data(), psi.data(), 2000, 1e-6, s.cfg.adjIlu, 1);
}

void solveAdjoint(Sim& s) {
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  gni=B.ni; gnj=B.nj; gnk=B.nk; gNi=(long)B.ni*B.nj*B.nk;
  gUseMF = s.cfg.mfAdjoint; gSimPtr = &s;   // 0 stored-exact, 1 gpu-1st-order, 2 exact-matrix-free (GPU)
  gExactMF = (gUseMF==2);
  if (gUseMF==0) stashJac(s);     // stored exact 39-block Jacobian (operator for mode 0)
  buildPCJacobian(s);             // compact 1st-order Jacobian: preconditioner (all modes) / mode-1 operator
  if (gUseMF==0 && !s.cfg.adjPetsc) buildILU();  // host ILU (mode 0; skip for PETSc)
  if (gUseMF==2) { cons2prim(s); applyBC(s); }   // fix D.w once (exact operator reads it every matvec)
  // rhs b = -dJ/dQ (compact interior)
  std::vector<float> hdj((long)NV*D.totC);
  CUCHK(cudaMemcpy(hdj.data(), D.djq, hdj.size()*4, cudaMemcpyDeviceToHost));
  long o=(long)NV*B.coff;
  std::vector<double> b(gNi*NV), psi(gNi*NV,0.0);
  for(int k=0;k<gnk;k++)for(int j=0;j<gnj;j++)for(int i=0;i<gni;i++){ long li=liIdx(i,j,k), cc=cidx(B,i,j,k);
    for(int v=0;v<NV;v++) b[li*NV+v] = -hdj[o+(long)v*B.ncT+cc]; }
  // : assemble the block-sparse transpose Jacobian and solve with
  // PETSc GMRES + ILU(k) (handles the O-grid seam the compact ADI cannot).
  double rn;
  if (s.cfg.adjPetsc) {
    rn = petscAdjointSolve(s, b, psi);
    printf("  adj PETSc GMRES+ILU(%d) final |r|/|b| %.3e\n", s.cfg.adjIlu, rn);
  } else {
    // modes 1 & 2 -> GPU cuBLAS GMRES (ADI precond); mode 0 -> host ILU-GMRES (stored Jacobian)
    rn = (gUseMF>=1) ? solveAdjointMF_GPU(s, b, psi)
                     : gmresSolve(b, psi, 1e-8, 120, 20, true);
    printf("  adj gmres final |r|/|b| %.3e\n", rn);
  }
  // scatter psi to D.psi (padded)
  std::vector<float> hp((long)NV*D.totC, 0.f);
  for(int k=0;k<gnk;k++)for(int j=0;j<gnj;j++)for(int i=0;i<gni;i++){ long li=liIdx(i,j,k), cc=cidx(B,i,j,k);
    for(int v=0;v<NV;v++) hp[o+(long)v*B.ncT+cc]=(float)psi[li*NV+v]; }
  CUCHK(cudaMemcpy(D.psi, hp.data(), hp.size()*4, cudaMemcpyHostToDevice));
}

// ============================================================ gradient dJ/dbeta
void gradient(Sim& s, std::vector<float>& g) {
  const Blk& B=s.blk[0]; DevMem& D=s.dev[0]; long o=(long)NV*B.coff;
  // dR/dbeta (diagonal, SA eq only): one residual eval with beta bumped uniformly
  std::vector<float> R0((long)NV*D.totC), Rp((long)NV*D.totC), hb(D.totC), hv(D.totC);
  CUCHK(cudaMemcpy(hb.data(), D.beta, D.totC*4, cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(hv.data(), D.vol, D.totC*4, cudaMemcpyDeviceToHost));
  evalR(s); CUCHK(cudaMemcpy(R0.data(), D.r, R0.size()*4, cudaMemcpyDeviceToHost));
  float eps=1e-4f; std::vector<float> hb2(D.totC); for(long c=0;c<D.totC;c++) hb2[c]=hb[c]+eps;
  CUCHK(cudaMemcpy(D.beta, hb2.data(), D.totC*4, cudaMemcpyHostToDevice));
  evalR(s); CUCHK(cudaMemcpy(Rp.data(), D.r, Rp.size()*4, cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(D.beta, hb.data(), D.totC*4, cudaMemcpyHostToDevice)); syncState(s);
  std::vector<float> hpsi((long)NV*D.totC);
  CUCHK(cudaMemcpy(hpsi.data(), D.psi, hpsi.size()*4, cudaMemcpyDeviceToHost));
  g.assign(gNi, 0.f);
  long t=0;
  for(int k=0;k<B.nk;k++)for(int j=0;j<B.nj;j++)for(int i=0;i<B.ni;i++,t++){
    long cc=cidx(B,i,j,k);
    float dRdb = (Rp[o+5*B.ncT+cc] - R0[o+5*B.ncT+cc]) / eps;   // dR_SA,i / dbeta_i
    float reg  = s.cfg.betaReg * hv[cc] * (hb[cc]-1.f);         // dJ_reg/dbeta_i
    g[t] = reg + hpsi[o+5*B.ncT+cc] * dRdb;
  }
}

void computeDJDQ(Sim& s);   // fwd decl (defined above)

// write beta interior field to file
static void writeBeta(Sim& s, const char* fn) {
  const Blk& B=s.blk[0]; DevMem& D=s.dev[0];
  std::vector<float> hb(D.totC), interior((long)B.ni*B.nj*B.nk);
  CUCHK(cudaMemcpy(hb.data(), D.beta, D.totC*4, cudaMemcpyDeviceToHost));
  long t=0; for(int k=0;k<B.nk;k++)for(int j=0;j<B.nj;j++)for(int i=0;i<B.ni;i++) interior[t++]=hb[B.coff+cidx(B,i,j,k)];
  FILE* fp=fopen(fn,"wb"); fwrite(interior.data(),4,interior.size(),fp); fclose(fp);
}

// ============================================================ gradient validation vs finite differences
// verify the assembled Jacobian: J*v (from stored blocks) vs FD (R(Q+eps v)-R(Q))/eps.
// This checks the Jacobian machinery independent of forward convergence.
static void jacobianCheck(Sim& s) {
  const Blk& B=s.blk[0]; DevMem& D=s.dev[0]; long o=(long)NV*B.coff;
  stashJac(s);
  std::vector<float> hq((long)NV*D.totC), R0((long)NV*D.totC), R1((long)NV*D.totC);
  CUCHK(cudaMemcpy(hq.data(), D.q, hq.size()*4, cudaMemcpyDeviceToHost));
  evalR(s); CUCHK(cudaMemcpy(R0.data(), D.r, R0.size()*4, cudaMemcpyDeviceToHost));
  // random interior direction v (compact), and its padded copy
  std::vector<double> v(gNi*NV); unsigned sd=12345;
  auto rnd=[&](){ sd=sd*1664525u+1013904223u; return ((sd>>9)/8388608.f-1.f); };
  std::vector<float> qpert=hq;
  float eps=1e-4f;
  for(int k=0;k<gnk;k++)for(int j=0;j<gnj;j++)for(int i=0;i<gni;i++){ long li=liIdx(i,j,k), cc=cidx(B,i,j,k);
    for(int vv=0;vv<NV;vv++){ double rv=rnd()*fmaxf(fabsf(hq[o+(long)vv*B.ncT+cc]),1e-3f);
      v[li*NV+vv]=rv; qpert[o+(long)vv*B.ncT+cc]=hq[o+(long)vv*B.ncT+cc]+eps*(float)rv; } }
  CUCHK(cudaMemcpy(D.q, qpert.data(), qpert.size()*4, cudaMemcpyHostToDevice));
  evalR(s); CUCHK(cudaMemcpy(R1.data(), D.r, R1.size()*4, cudaMemcpyDeviceToHost));
  std::vector<float> qm=hq;
  for(int k=0;k<gnk;k++)for(int j=0;j<gnj;j++)for(int i=0;i<gni;i++){ long li=liIdx(i,j,k),cc=cidx(B,i,j,k);
    for(int vv=0;vv<NV;vv++) qm[o+(long)vv*B.ncT+cc]=hq[o+(long)vv*B.ncT+cc]-eps*(float)v[li*NV+vv]; }
  CUCHK(cudaMemcpy(D.q, qm.data(), qm.size()*4, cudaMemcpyHostToDevice));
  std::vector<float> Rm2((long)NV*D.totC); evalR(s); CUCHK(cudaMemcpy(Rm2.data(), D.r, Rm2.size()*4, cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(D.q, hq.data(), hq.size()*4, cudaMemcpyHostToDevice)); syncState(s);
  // J*v from stored blocks: (Jv)_i = sum_o jac(i,o,r,v)*vpad[i+off]
  double num=0, den=0, dmax=0;
  for(int k=0;k<gnk;k++)for(int j=0;j<gnj;j++)for(int i=0;i<gni;i++){ long li=liIdx(i,j,k), cc=cidx(B,i,j,k);
    for(int r=0;r<NV;r++){
      double Jv=0;
      for(int oo=0;oo<gSt.n;oo++){ int ni2=i+gSt.off[oo][0],nj2=j+gSt.off[oo][1],nk2=k+gSt.off[oo][2];
        if(ni2<0||nj2<0||nk2<0||ni2>=gni||nj2>=gnj||nk2>=gnk) continue;
        long lm=liIdx(ni2,nj2,nk2); const float* blk=&gJac[li*jacStride()+(long)oo*NV*NV];
        for(int vv=0;vv<NV;vv++) Jv += blk[r*NV+vv]*v[lm*NV+vv]; }
      double fd=(R1[o+(long)r*B.ncT+cc]-Rm2[o+(long)r*B.ncT+cc])/(2.0*eps);
      num+=(Jv-fd)*(Jv-fd); den+=fd*fd; dmax=fmax(dmax,fabs(Jv-fd));
    } }
  printf("  Jacobian check  ||J*v - FD||/||FD|| = %.3e  (max abs diff %.2e)\n", sqrt(num/(den+1e-30)), dmax);
}

// ============================================================ hand-coded reverse-mode adjoint (SA source term)
// Exact matrix-free (dR_SA/dQ)^T x by manual reverse differentiation of saSourceKernel:
// this is what Tapenade/Enzyme would generate, done by hand. Two passes:
//  (1) saJTxWbarK: reverse the SA source into primitive adjoints W-bar, scattering to the
//      cell and its 6 face-neighbours with atomicAdd (the transpose of the Green-Gauss
//      gradient gather -- a scatter, hence atomics);
//  (2) cons2primTK: apply (dW/dQ)^T to turn W-bar into conservative Q-bar.
// Ghosts are frozen (the term is validated in isolation), so neighbour scatter into halo
// cells is simply dropped by cons2primTK (interior-only).

// (dW/dQ)^T for perfect gas: W=[rho,u,v,w,p,nut], Q=[rho,rho u,rho v,rho w,E,rho nut]
__global__ void cons2primTK(Blk B, const float* __restrict__ q, const float* __restrict__ wbar,
                            const char* __restrict__ ib, float* __restrict__ qbar) {
  long o=(long)NV*B.coff, ncT=B.ncT; long n=(long)B.ni*B.nj*B.nk;
  for(long t=blockIdx.x*(long)blockDim.x+threadIdx.x; t<n; t+=(long)gridDim.x*blockDim.x){
    int i=t%B.ni, j=(t/B.ni)%B.nj, k=t/((long)B.ni*B.nj); long c=cidx(B,i,j,k);
    if(ib[B.coff+c]!=IB_ACTIVE){ for(int v=0;v<NV;v++) qbar[o+v*ncT+c]=0.f; continue; }
    float rho=fmaxf(q[o+c],1e-8f), ri=1.f/rho;
    float u=q[o+ncT+c]*ri, v=q[o+2*ncT+c]*ri, ww=q[o+3*ncT+c]*ri, nut=q[o+5*ncT+c]*ri;
    float Wb0=wbar[o+c], Wb1=wbar[o+ncT+c], Wb2=wbar[o+2*ncT+c], Wb3=wbar[o+3*ncT+c],
          Wb4=wbar[o+4*ncT+c], Wb5=wbar[o+5*ncT+c];
    float ke=0.5f*(u*u+v*v+ww*ww);
    qbar[o+c]       = Wb0 - Wb1*u*ri - Wb2*v*ri - Wb3*ww*ri + Wb4*(GM1*ke) - Wb5*nut*ri;
    qbar[o+ncT+c]   = Wb1*ri - Wb4*GM1*u;
    qbar[o+2*ncT+c] = Wb2*ri - Wb4*GM1*v;
    qbar[o+3*ncT+c] = Wb3*ri - Wb4*GM1*ww;
    qbar[o+4*ncT+c] = Wb4*GM1;
    qbar[o+5*ncT+c] = Wb5*ri;
  }
}

__global__ void saJTxWbarK(Blk B, const float* __restrict__ w, const float* __restrict__ x,
    const float* __restrict__ xg, const float* __restrict__ yg, const float* __restrict__ zg,
    const float* __restrict__ vol, const float* __restrict__ wd, const char* __restrict__ ib,
    const float* __restrict__ beta, float muinf, float Sc, float* __restrict__ wbar) {
  long o=(long)NV*B.coff, ncT=B.ncT; long n=(long)B.ni*B.nj*B.nk;
  for(long t=blockIdx.x*(long)blockDim.x+threadIdx.x; t<n; t+=(long)gridDim.x*blockDim.x){
    int i=t%B.ni, j=(t/B.ni)%B.nj, k=t/((long)B.ni*B.nj); long c=cidx(B,i,j,k);
    if(ib[B.coff+c]!=IB_ACTIVE) continue;
    long si=1, sj=B.nit, sk=(long)B.nit*B.njt;
    float V=vol[B.coff+c], Vi=1.f/fmaxf(V,1e-30f);
    // ---- forward recompute (cache signed face areas + neighbour cell indices) ----
    float gu[3]={0,0,0},gv[3]={0,0,0},gw[3]={0,0,0},gn[3]={0,0,0};
    float Sf[6][3]; long nbc[6]; int nf=0;
    for(int d=0;d<3;d++){ long st=(d==0)?si:(d==1)?sj:sk;
      for(int pm=0;pm<2;pm++){ float S[3],C[3];
        if(d==0)faceI(B,xg,yg,zg,i+pm,j,k,S,C); else if(d==1)faceJ(B,xg,yg,zg,i,j+pm,k,S,C); else faceK(B,xg,yg,zg,i,j,k+pm,S,C);
        float sgn=pm?1.f:-1.f; long cn=c+(pm?st:-st);
        Sf[nf][0]=sgn*S[0]; Sf[nf][1]=sgn*S[1]; Sf[nf][2]=sgn*S[2]; nbc[nf]=cn;
        float fu=0.5f*(w[o+ncT+c]+w[o+ncT+cn]), fv=0.5f*(w[o+2*ncT+c]+w[o+2*ncT+cn]);
        float fw2=0.5f*(w[o+3*ncT+c]+w[o+3*ncT+cn]), fn=0.5f*(w[o+5*ncT+c]+w[o+5*ncT+cn]);
        for(int m=0;m<3;m++){ gu[m]+=fu*Sf[nf][m]; gv[m]+=fv*Sf[nf][m]; gw[m]+=fw2*Sf[nf][m]; gn[m]+=fn*Sf[nf][m]; }
        nf++;
      }
    }
    for(int m=0;m<3;m++){ gu[m]*=Vi; gv[m]*=Vi; gw[m]*=Vi; gn[m]*=Vi; }
    float wx=gw[1]-gv[2], wy=gu[2]-gw[0], wz=gv[0]-gu[1];
    float Om=sqrtf(wx*wx+wy*wy+wz*wz);
    float rho=w[o+c], p=w[o+4*ncT+c], nutw=w[o+5*ncT+c], nut=fmaxf(nutw,0.f);
    float dd=fmaxf(wd[B.coff+c],1e-10f);
    float T=GAM*p/rho, mul=sutherland(T,muinf,Sc);
    float chi=rho*nut/mul, c3=chi*chi*chi, cv13=SA_CV1*SA_CV1*SA_CV1;
    float fv1=c3/(c3+cv13), Dv=1.f+chi*fv1, fv2=1.f-chi/Dv;
    float kd2=SA_KAP*SA_KAP*dd*dd;
    float Stil0=Om + nut/kd2*fv2; int branchS=(Stil0>=0.3f*Om);
    float Stil=branchS?Stil0:0.3f*Om, StilKd=Stil*kd2;
    float rrraw=nut/fmaxf(StilKd,1e-30f); int clipR=(rrraw>=10.f);
    float rr=clipR?10.f:rrraw, rr3=rr*rr*rr, r6=rr3*rr3;
    float gg=rr+SA_CW2*(r6*rr-rr);
    float cw36=SA_CW3*SA_CW3*SA_CW3*SA_CW3*SA_CW3*SA_CW3;
    float gge=fmaxf(gg,1e-20f), tg=SA_CW3/gge, tg3=tg*tg*tg, t6=tg3*tg3, tg5=tg3*tg*tg;
    float fw=powf((1.f+cw36)/(1.f+t6),1.f/6.f);
    float bta=beta?beta[B.coff+c]:1.f, nutd=nut/dd, gn2=gn[0]*gn[0]+gn[1]*gn[1]+gn[2]*gn[2];
    // ---- reverse ----
    float pdd_bar=-V*x[o+5*ncT+c];
    float prod_bar=pdd_bar, dest_bar=-pdd_bar, dif2_bar=pdd_bar;
    float rho_bar=0,p_bar=0,nut_bar=0,Om_bar=0,gnbar[3];
    float Stil_bar=prod_bar*bta*SA_CB1*rho*nut;
    rho_bar+=prod_bar*bta*SA_CB1*Stil*nut;  nut_bar+=prod_bar*bta*SA_CB1*Stil*rho;
    float fw_bar=dest_bar*SA_CW1*rho*nutd*nutd;
    rho_bar+=dest_bar*SA_CW1*fw*nutd*nutd;   nut_bar+=dest_bar*SA_CW1*fw*rho*2.f*nut/(dd*dd);
    rho_bar+=dif2_bar*(SA_CB2/SA_SIG)*gn2;
    for(int m=0;m<3;m++) gnbar[m]=dif2_bar*(SA_CB2/SA_SIG)*rho*2.f*gn[m];
    // fw <- gg <- rr
    float dfw_dgg=fw*tg5*SA_CW3/((1.f+t6)*gge*gge);
    float gg_bar=fw_bar*dfw_dgg;
    float rr_bar=gg_bar*(1.f+SA_CW2*(7.f*r6-1.f));
    if(!clipR){ nut_bar+=rr_bar*(1.f/StilKd); Stil_bar+=rr_bar*(-nut/(Stil*StilKd)); }
    // Stil=max(Stil0,0.3 Om)
    float Stil0_bar=0;
    if(branchS) Stil0_bar=Stil_bar; else Om_bar+=Stil_bar*0.3f;
    Om_bar+=Stil0_bar; nut_bar+=Stil0_bar*(fv2/kd2);
    float fv2_bar=Stil0_bar*(nut/kd2);
    // fv2=1-chi/Dv, Dv=1+chi fv1, fv1=chi^3/(chi^3+cv13)
    float fv1p=3.f*chi*chi*cv13/((c3+cv13)*(c3+cv13));
    float chi_bar=fv2_bar*(-(1.f-chi*chi*fv1p)/(Dv*Dv));
    rho_bar+=chi_bar*(nut/mul); nut_bar+=chi_bar*(rho/mul);
    float mul_bar=chi_bar*(-rho*nut/(mul*mul));
    float T_bar=mul_bar*(mul*(1.5f/T-1.f/(T+Sc)));
    p_bar+=T_bar*(GAM/rho); rho_bar+=T_bar*(-GAM*p/(rho*rho));
    // Om=sqrt(wx^2+wy^2+wz^2)
    float gubar[3]={0,0,0},gvbar[3]={0,0,0},gwbar[3]={0,0,0};
    if(Om>1e-20f){ float wxb=Om_bar*wx/Om, wyb=Om_bar*wy/Om, wzb=Om_bar*wz/Om;
      gwbar[1]+=wxb; gvbar[2]-=wxb; gubar[2]+=wyb; gwbar[0]-=wyb; gvbar[0]+=wzb; gubar[1]-=wzb; }
    // ---- reverse Green-Gauss gradients into W (cell + neighbours) ----
    float Wc0=rho_bar, Wc4=p_bar, Wc1=0,Wc2=0,Wc3=0,Wc5=0;
    if(nutw>0.f) Wc5+=nut_bar;
    for(int f=0; f<6; f++){ float cu=0,cv=0,cw=0,cn=0;
      for(int m=0;m<3;m++){ float coef=Vi*0.5f*Sf[f][m];
        cu+=gubar[m]*coef; cv+=gvbar[m]*coef; cw+=gwbar[m]*coef; cn+=gnbar[m]*coef; }
      Wc1+=cu; Wc2+=cv; Wc3+=cw; Wc5+=cn;
      long nb=nbc[f];
      atomicAdd(&wbar[o+1*ncT+nb],cu); atomicAdd(&wbar[o+2*ncT+nb],cv);
      atomicAdd(&wbar[o+3*ncT+nb],cw); atomicAdd(&wbar[o+5*ncT+nb],cn);
    }
    atomicAdd(&wbar[o+0*ncT+c],Wc0); atomicAdd(&wbar[o+1*ncT+c],Wc1); atomicAdd(&wbar[o+2*ncT+c],Wc2);
    atomicAdd(&wbar[o+3*ncT+c],Wc3); atomicAdd(&wbar[o+4*ncT+c],Wc4); atomicAdd(&wbar[o+5*ncT+c],Wc5);
  }
}

// hand-coded matrix-free  qbar = (dR_SA/dQ)^T x   (x, qbar are padded [NV*totC], device)
static void saSourceJTx(Sim& s, const float* xdev, float* qbar, float* wbarScratch) {
  const Blk& B=s.blk[0]; DevMem& D=s.dev[0];
  float Sc=110.4f/s.cfg.tinf;
  cons2prim(s);                                       // W from base Q
  CUCHK(cudaMemset(wbarScratch,0,(long)NV*D.totC*4));
  long nn=(long)B.ni*B.nj*B.nk; int nb=(int)std::min((nn+255)/256,(long)65535);
  saJTxWbarK<<<nb,256>>>(B,D.w,xdev,D.x,D.y,D.z,D.vol,D.wd,D.ib,D.beta,s.muinf,Sc,wbarScratch);
  cons2primTK<<<nb,256>>>(B,D.q,wbarScratch,D.ib,qbar);
}

// transpose-consistency check: <Jv,w> vs <v,J^T w>, with J = dR_SA/dQ (SA source only,
// ghosts frozen). J v via central FD of the isolated SA residual; J^T w hand-coded reverse.
void validateSAadjoint(Sim& s) {
  printf("=== hand-coded reverse-mode adjoint check (SA source term) ===\n");
  runForward(s, s.cfg.niter, false);                  // converged base state
  const Blk& B=s.blk[0]; DevMem& D=s.dev[0];
  long ncell=(long)B.ni*B.nj*B.nk, np=(long)NV*D.totC, o=(long)NV*B.coff;
  std::vector<float> hq(np); CUCHK(cudaMemcpy(hq.data(),D.q,np*4,cudaMemcpyDeviceToHost));
  // random interior directions v, w (padded layout; ghosts zero)
  std::vector<float> hv(np,0.f), hw(np,0.f); unsigned sd=2025;
  auto rnd=[&](){ sd=sd*1664525u+1013904223u; return (float)((sd>>9)/8388608.0-1.0); };
  // seed only the smooth BL interior (skip 4-cell margins): near the wall SA hits its
  // fmin/fmax branches (Stil clip, rr clip, nut~0) where any finite-eps FD straddles a
  // kink -> those cells set a ~few-% FD floor that is NOT a reverse-mode error.
  int mg=4;
  for(int k=0;k<B.nk;k++)for(int j=0;j<B.nj;j++)for(int i=0;i<B.ni;i++){
    if(i<mg||i>=B.ni-mg||j<mg||j>=B.nj-mg) continue;
    long c=cidx(B,i,j,k);
    for(int v=0;v<NV;v++){ float sc=fmaxf(fabsf(hq[o+v*B.ncT+c]),1e-3f);
      hv[o+v*B.ncT+c]=rnd()*sc; hw[o+v*B.ncT+c]=rnd()*sc; } }
  float *dv,*dw,*dqbar,*dwbar; CUCHK(cudaMalloc(&dv,np*4)); CUCHK(cudaMalloc(&dw,np*4));
  CUCHK(cudaMalloc(&dqbar,np*4)); CUCHK(cudaMalloc(&dwbar,np*4));
  CUCHK(cudaMemcpy(dw,hw.data(),np*4,cudaMemcpyHostToDevice));
  // reverse (exact, hand-coded):  qbar = J^T w
  saSourceJTx(s, dw, dqbar, dwbar);
  std::vector<float> hqbar(np); CUCHK(cudaMemcpy(hqbar.data(),dqbar,np*4,cudaMemcpyDeviceToHost));
  double dvJTw=0;
  for(int k=0;k<B.nk;k++)for(int j=0;j<B.nj;j++)for(int i=0;i<B.ni;i++){ long c=cidx(B,i,j,k);
    for(int v=0;v<NV;v++){ long a=o+v*B.ncT+c; dvJTw+=(double)hv[a]*hqbar[a]; } }
  printf("  <v,J^T w> (hand reverse, exact) = %+.8e\n", dvJTw);
  // forward FD sweep over eps -> classic U-curve confirms the reverse (FD is the approximate side)
  std::vector<float> Rp(np),Rm(np); double best=1e30;
  const float epsL[6]={3e-2f,1e-2f,3e-3f,1e-3f,3e-4f,1e-4f};
  printf("  eps        <Jv,w> (central FD)     rel.err vs hand-reverse\n");
  for(int e=0;e<6;e++){ float eps=epsL[e];
    std::vector<float> qp=hq, qm=hq;
    for(long a=0;a<np;a++){ qp[a]=hq[a]+eps*hv[a]; qm[a]=hq[a]-eps*hv[a]; }
    CUCHK(cudaMemcpy(D.q,qp.data(),np*4,cudaMemcpyHostToDevice)); cons2prim(s); computeSAResidual(s);
    CUCHK(cudaMemcpy(Rp.data(),D.r,np*4,cudaMemcpyDeviceToHost));
    CUCHK(cudaMemcpy(D.q,qm.data(),np*4,cudaMemcpyHostToDevice)); cons2prim(s); computeSAResidual(s);
    CUCHK(cudaMemcpy(Rm.data(),D.r,np*4,cudaMemcpyDeviceToHost));
    double dJvw=0;
    for(int k=0;k<B.nk;k++)for(int j=0;j<B.nj;j++)for(int i=0;i<B.ni;i++){ long c=cidx(B,i,j,k);
      for(int v=0;v<NV;v++){ long a=o+v*B.ncT+c; dJvw+=(Rp[a]-Rm[a])/(2.0*eps)*hw[a]; } }
    double rel=fabs(dJvw-dvJTw)/(fabs(dvJTw)+1e-300); best=fmin(best,rel);
    printf("  %.0e    %+.8e      %.3e\n", eps, dJvw, rel);
  }
  CUCHK(cudaMemcpy(D.q,hq.data(),np*4,cudaMemcpyHostToDevice));   // restore base Q
  printf("  best rel.err over eps = %.3e  %s\n", best, best<3e-3?"[PASS]":"[check]");
  cudaFree(dv);cudaFree(dw);cudaFree(dqbar);cudaFree(dwbar);
}

// transpose-consistency check for a residual term: fwd = FD of the isolated residual,
// rev = hand-coded reverse (convFluxJTx / saJTxWbarK ... -> cons2primTK). saCheck: 2=conv.
void validateTermAdjoint(Sim& s, int which) {
  const char* nm = (which==2)?"convective (reconstruction + AUSMPW+)"
                 : (which==3)?"FULL residual (convective + viscous + SA source)"
                 : (which==4)?"FULL residual + BC transpose (usable exact adjoint operator)":"term";
  printf("=== hand-coded reverse-mode adjoint check: %s ===\n", nm);
  runForward(s, s.cfg.niter, false);
  const Blk& B=s.blk[0]; DevMem& D=s.dev[0];
  long np=(long)NV*D.totC, o=(long)NV*B.coff;
  std::vector<float> hq(np); CUCHK(cudaMemcpy(hq.data(),D.q,np*4,cudaMemcpyDeviceToHost));
  std::vector<float> hv(np,0.f), hw(np,0.f); unsigned sd=99;
  auto rnd=[&](){ sd=sd*1664525u+1013904223u; return (float)((sd>>9)/8388608.0-1.0); };
  // which<4: skip a 4-cell margin (BC-free interior). which==4: include the near-boundary
  // bands (j=1 wall, j=nj-2 farfield) but keep i away from the domain corners, so the check
  // exercises the FACE BC transpose without the (omitted) corner/edge coupling.
  for(int k=0;k<B.nk;k++)for(int j=0;j<B.nj;j++)for(int i=0;i<B.ni;i++){
    if(which<4){ if(i<4||i>=B.ni-4||j<4||j>=B.nj-4) continue; }
    else { if(i<6||i>=B.ni-6||j<1||j>=B.nj-1) continue; }
    long c=cidx(B,i,j,k);
    for(int v=0;v<NV;v++){ float scl=fmaxf(fabsf(hq[o+v*B.ncT+c]),1e-3f);
      hv[o+v*B.ncT+c]=rnd()*scl; hw[o+v*B.ncT+c]=rnd()*scl; } }
  float *dw,*dqbar,*dwbar; CUCHK(cudaMalloc(&dw,np*4)); CUCHK(cudaMalloc(&dqbar,np*4)); CUCHK(cudaMalloc(&dwbar,np*4));
  CUCHK(cudaMemcpy(dw,hw.data(),np*4,cudaMemcpyHostToDevice));
  // reverse (exact assembly): qbar = J^T w
  if(which>=4){ cons2prim(s); applyBC(s); } else cons2prim(s);   // BC-consistent ghosts
  CUCHK(cudaMemset(dwbar,0,np*4));
  long nn=(long)B.ni*B.nj*B.nk; int nb=(int)std::min((nn+255)/256,(long)65535);
  if(which==2){ convFluxJTx(s, dw, dwbar); }
  else {                                    // full residual: conv + visc + SA (+ BC for which==4)
    convFluxJTx(s, dw, dwbar);
    viscFluxJTx(s, dw, dwbar);
    saJTxWbarK<<<nb,256>>>(B,D.w,dw,D.x,D.y,D.z,D.vol,D.wd,D.ib,D.beta,s.muinf,110.4f/s.cfg.tinf,dwbar);
    if(which>=4) bcFluxJTx(s, dwbar);        // fold ghost W-bar into interior
  }
  cons2primTK<<<nb,256>>>(B,D.q,dwbar,D.ib,dqbar);
  std::vector<float> hqbar(np); CUCHK(cudaMemcpy(hqbar.data(),dqbar,np*4,cudaMemcpyDeviceToHost));
  double dvJTw=0; for(long a=0;a<np;a++) dvJTw+=(double)hv[a]*hqbar[a];
  printf("  <v,J^T w> (hand reverse) = %+.8e\n", dvJTw);
  std::vector<float> Rp(np),Rm(np); double best=1e30;
  const float epsL[6]={3e-2f,1e-2f,3e-3f,1e-3f,3e-4f,1e-4f};
  printf("  eps        <Jv,w> (central FD)     rel.err\n");
  for(int e=0;e<6;e++){ float eps=epsL[e]; std::vector<float> qp=hq,qm=hq;
    for(long a=0;a<np;a++){ qp[a]=hq[a]+eps*hv[a]; qm[a]=hq[a]-eps*hv[a]; }
    CUCHK(cudaMemcpy(D.q,qp.data(),np*4,cudaMemcpyHostToDevice));
    if(which>=4){ cons2prim(s); applyBC(s); computeRHS(s); } else { cons2prim(s); if(which==3) computeRHS(s); else computeConvResidual(s); }
    CUCHK(cudaMemcpy(Rp.data(),D.r,np*4,cudaMemcpyDeviceToHost));
    CUCHK(cudaMemcpy(D.q,qm.data(),np*4,cudaMemcpyHostToDevice));
    if(which>=4){ cons2prim(s); applyBC(s); computeRHS(s); } else { cons2prim(s); if(which==3) computeRHS(s); else computeConvResidual(s); }
    CUCHK(cudaMemcpy(Rm.data(),D.r,np*4,cudaMemcpyDeviceToHost));
    double dJvw=0; for(long a=0;a<np;a++) dJvw+=(Rp[a]-Rm[a])/(2.0*eps)*hw[a];
    double rel=fabs(dJvw-dvJTw)/(fabs(dvJTw)+1e-300); best=fmin(best,rel);
    printf("  %.0e    %+.8e      %.3e\n", eps, dJvw, rel); }
  CUCHK(cudaMemcpy(D.q,hq.data(),np*4,cudaMemcpyHostToDevice));
  printf("  best rel.err over eps = %.3e  %s\n", best, best<3e-3?"[PASS]":"[check]");
  cudaFree(dw);cudaFree(dqbar);cudaFree(dwbar);
}

void validateGradient(Sim& s) {
  if (s.cfg.saCheck==1) { validateSAadjoint(s); return; }
  if (s.cfg.saCheck>=2) { validateTermAdjoint(s, s.cfg.saCheck); return; }
  printf("=== adjoint gradient validation vs finite differences %s ===\n",
         s.cfg.mfAdjoint==2 ? "(exact matrix-free reverse-mode adjoint)"
         : s.cfg.mfAdjoint==1 ? "(matrix-free 1st-order adjoint)" : "(exact stored-Jacobian adjoint)");
  runForward(s, s.cfg.niter, true);
  if (!s.cfg.mfAdjoint) { buildJacobian(s); jacobianCheck(s); }   // exact-Jacobian diagnostics
  double J0 = objective(s);
  printf("  J0 = %.8e\n", J0);
  computeDJDQ(s);
  solveAdjoint(s);
  std::vector<float> g; gradient(s, g);
  const Blk& B=s.blk[0]; DevMem& D=s.dev[0];
  // ---- directional-derivative test (dot-product verification) ----
  // Single-cell FD bumps are useless here: with delta*beta=1e-2 the objective change
  // (~1e-10) sits BELOW the FP32 re-convergence noise of J (~1e-9), so per-cell FD
  // "references" are pure noise. Instead perturb beta with a SMOOTH FIELD spanning
  // thousands of BL cells (signal ~1e-7..1e-6 >> noise) and compare
  //   gpred = sum_i g_i*db_i   vs   central FD (J(b+a*db) - J(b-a*db)) / (2a),
  // central difference also cancelling any systematic convergence drift.
  std::vector<float> hb0(D.totC), db(D.totC, 0.f), hb(D.totC);
  CUCHK(cudaMemcpy(hb0.data(), D.beta, D.totC*4, cudaMemcpyDeviceToHost));
  double gpred = 0;
  { long t=0;
    for (int k=0;k<B.nk;k++) for (int j=0;j<B.nj;j++) for (int i=0;i<B.ni;i++,t++) {
      float di=(i-B.ni/2)/(0.25f*B.ni), dj=(j-B.nj/8)/(0.15f*B.nj);   // mid-plate, inside BL
      float w = expf(-(di*di+dj*dj));
      db[B.coff+cidx(B,i,j,k)] = w;
      gpred += (double)g[t]*w;
    } }
  const float a = s.cfg.fdAmp;
  for (long c=0;c<D.totC;c++) hb[c]=hb0[c]+a*db[c];
  CUCHK(cudaMemcpy(D.beta,hb.data(),D.totC*4,cudaMemcpyHostToDevice));
  runForward(s, s.cfg.niter, false);
  double Jp=objective(s);
  for (long c=0;c<D.totC;c++) hb[c]=hb0[c]-a*db[c];
  CUCHK(cudaMemcpy(D.beta,hb.data(),D.totC*4,cudaMemcpyHostToDevice));
  runForward(s, s.cfg.niter, false);
  double Jm=objective(s);
  CUCHK(cudaMemcpy(D.beta,hb0.data(),D.totC*4,cudaMemcpyHostToDevice));
  runForward(s, s.cfg.niter, false);              // restore base state
  double gFD=(Jp-Jm)/(2.0*a);
  double re=fabs(gpred-gFD)/(fabs(gFD)+1e-300);
  printf("  directional derivative:  adjoint %+.6e   FD %+.6e   rel.err %.2e  %s\n",
         gpred, gFD, re, re<0.05?"[PASS]":"[check]");
  printf("    (J+ %.8e  J- %.8e  J0 %.8e  fd_amp %.3g)\n", Jp, Jm, J0, a);
}

// ============================================================ FIML gradient-descent inversion
void fimlOptimize(Sim& s) {
  const Blk& B=s.blk[0]; DevMem& D=s.dev[0];
  printf("=== FIML inversion: %d steps, objective '%s', reg %.2g ===\n", s.cfg.fiml, s.cfg.objMode.c_str(), s.cfg.betaReg);
  runForward(s, s.cfg.niter, false);
  std::vector<float> hb(D.totC);
  for (int it=0; it<s.cfg.fiml; it++) {
    double J = objective(s);
    computeDJDQ(s);
    if (!s.cfg.mfAdjoint) buildJacobian(s);
    solveAdjoint(s);
    std::vector<float> g; gradient(s, g);
    double gn=0, gmax=0; for(float x:g){ gn+=(double)x*x; gmax=fmax(gmax,(double)fabsf(x)); } gn=sqrt(gn);
    // normalized gradient step: fiml_step = max |delta beta| per iteration
    // (raw dJ/dbeta is ~1e-8 in nondim units; an unscaled step would be useless)
    float step = (gmax > 0) ? (float)(s.cfg.fimlStep / gmax) : 0.f;
    CUCHK(cudaMemcpy(hb.data(),D.beta,D.totC*4,cudaMemcpyDeviceToHost));
    long t=0; for(int k=0;k<B.nk;k++)for(int j=0;j<B.nj;j++)for(int i=0;i<B.ni;i++,t++){
      long cc=B.coff+cidx(B,i,j,k);
      hb[cc] = fmaxf(0.05f, hb[cc] - step*g[t]);   // clip to keep beta positive
    }
    CUCHK(cudaMemcpy(D.beta,hb.data(),D.totC*4,cudaMemcpyHostToDevice));
    runForward(s, s.cfg.niter, false);
    printf("  fiml %3d  J=%.6e  |grad|=%.3e  max|db|=%.3g\n", it, J, gn, s.cfg.fimlStep);
    fflush(stdout);
  }
  writeBeta(s, (s.cfg.outPrefix + ".beta").c_str());
  printf("  final J=%.6e, beta written to %s.beta\n", objective(s), s.cfg.outPrefix.c_str());
}

// load reference wall pressures for cp objective (from a prior solution's .cp file)
void loadObjRef(Sim& s) {
  const std::string& m = s.cfg.objMode;
  if ((m != "cp" && m != "cf" && m != "qw") || s.cfg.objRef.empty()) return;
  FILE* fp=fopen(s.cfg.objRef.c_str(),"rb"); if(!fp) return;
  fseek(fp,0,SEEK_END); long n=ftell(fp)/4; fseek(fp,0,SEEK_SET);
  g_pref.resize(n); if(fread(g_pref.data(),4,n,fp)!=(size_t)n) g_pref.clear(); fclose(fp);
  const char* what = (m=="cf")?"skin-frictions":(m=="qw")?"heat fluxes":"pressures";
  printf("adjoint: loaded %zu reference wall %s from %s\n", g_pref.size(), what, s.cfg.objRef.c_str());
}
