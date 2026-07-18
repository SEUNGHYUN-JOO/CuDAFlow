// Exact dR/dQ via cuad forward-mode AD, for the naca_meshsens config
// (order=3, limiter=none, viscous=1, lowMach=0, no shock/KEP/LES). Mirrors flux.cu's
// fluxKernel<DIR> stencil/face-loop/viscous layout but threads a tangent (dot) through
// the cuad-generated per-face derivatives (flux_face3_d, viscFlux_face_d), giving the
// EXACT directional derivative dR = (dR/dQ) dQ with no finite-difference cancellation.
// buildJacobianAD() seeds colored unit dQ and reads dR columns into the same block layout
// as the FD buildJacobian, so the PETSc adjoint path is unchanged.
#include "common.h"
#include <cstdio>
#include "metrics.cuh"
#include "cuad_flux_src.cu"   // primal per-face flux (flux_face3, viscFlux_face, ausmpwp_pg)
#include "cuad_flux_d.cuh"    // cuad tangent (flux_face3_d, viscFlux_face_d)

// replicate flux.cu faceGeom (geometry only; constant w.r.t. Q so no tangent needed)
template<int DIR>
__device__ inline void jacFaceGeom(const Blk& B, const float* x, const float* y, const float* z,
                                   int f, int t1, int t2, float S[3], float xe[3], float xz[3]) {
  long a,b,c,d;
  if (DIR==0){ a=nidx(B,f,t1,t2); b=nidx(B,f,t1+1,t2); c=nidx(B,f,t1+1,t2+1); d=nidx(B,f,t1,t2+1); }
  else if (DIR==1){ a=nidx(B,t1,f,t2); b=nidx(B,t1,f,t2+1); c=nidx(B,t1+1,f,t2+1); d=nidx(B,t1+1,f,t2); }
  else { a=nidx(B,t1,t2,f); b=nidx(B,t1+1,t2,f); c=nidx(B,t1+1,t2+1,f); d=nidx(B,t1,t2+1,f); }
  a+=B.noff; b+=B.noff; c+=B.noff; d+=B.noff;
  float Ax=x[a],Ay=y[a],Az=z[a],Bx=x[b],By=y[b],Bz=z[b];
  float Cx=x[c],Cy=y[c],Cz=z[c],Dx=x[d],Dy=y[d],Dz=z[d];
  float d1x=Cx-Ax,d1y=Cy-Ay,d1z=Cz-Az,d2x=Dx-Bx,d2y=Dy-By,d2z=Dz-Bz;
  S[0]=0.5f*(d1y*d2z-d1z*d2y); S[1]=0.5f*(d1z*d2x-d1x*d2z); S[2]=0.5f*(d1x*d2y-d1y*d2x);
  xe[0]=0.5f*((Bx+Cx)-(Ax+Dx)); xe[1]=0.5f*((By+Cy)-(Ay+Dy)); xe[2]=0.5f*((Bz+Cz)-(Az+Dz));
  xz[0]=0.5f*((Cx+Dx)-(Ax+Bx)); xz[1]=0.5f*((Cy+Dy)-(Ay+By)); xz[2]=0.5f*((Cz+Dz)-(Az+Bz));
}

__device__ inline long jacCellFromFace(const Blk& B, int face, int m, int a, int b) {
  int dir=face/2;
  if (dir==0) return cidx(B,m,a,b);
  if (dir==1) return cidx(B,b,m,a);
  return cidx(B,a,b,m);
}
// freeze (zero) the ghost-cell tangent for a BC patch whose ghost map is NOT linear with
// zero constant (farfield Riemann, pressure-outlet, freestream inlets): the pointer-swap
// bcKernel(wd) trick is only exact for no-slip wall + symmetry. Freezing = the ghost does
// not respond to the interior perturbation (exact for freestream-fixed BCs; a good approx
// for the non-reflecting farfield, which is many cells from the airfoil).
__global__ void bcFreezeKernel(Blk B, Patch P, float* wd) {
  int na=P.a1-P.a0+1+2*NG, nb=P.b1-P.b0+1+2*NG;
  int ta=blockIdx.x*blockDim.x+threadIdx.x, tb=blockIdx.y*blockDim.y+threadIdx.y;
  if (ta>=na||tb>=nb) return;
  int a=P.a0-NG+ta, b=P.b0-NG+tb;
  int dir=P.face/2, side=P.face%2, nmDir=(dir==0)?B.ni:(dir==1)?B.nj:B.nk;
  long o=(long)NV*B.coff, ncT=B.ncT;
  for (int g=1; g<=NG; g++) {
    int mg = side ? (nmDir-1+g) : -g;
    long cg = jacCellFromFace(B, P.face, mg, a, b);
    for (int v=0;v<NV;v++) wd[o+v*ncT+cg]=0.f;
  }
}

__global__ void cuadAxpyKernel(long n, const float* a, const float* b, float e, float* out) {
  for (long i=blockIdx.x*(long)blockDim.x+threadIdx.x; i<n; i+=(long)gridDim.x*blockDim.x) out[i]=a[i]+e*b[i];
}
__global__ void cuadBcFdKernel(long n, const float* wp, const float* w, float e, float* wd) {
  for (long i=blockIdx.x*(long)blockDim.x+threadIdx.x; i<n; i+=(long)gridDim.x*blockDim.x) wd[i]=(wp[i]-w[i])/e;
}

// cons2prim tangent: given q,qdot -> wdot (perfect gas). w=(rho,u,v,w,p,nut).
__global__ void cons2primTanKernel(Blk B, const float* __restrict__ q, const float* __restrict__ qd,
                                   const float* __restrict__ w, float* __restrict__ wd) {
  long o=(long)NV*B.coff, ncT=B.ncT, n=(long)B.nit*B.njt*B.nkt;
  for (long c=blockIdx.x*(long)blockDim.x+threadIdx.x; c<n; c+=(long)gridDim.x*blockDim.x) {
    long a=o+c; float r=q[a], rd=qd[a];
    float u=w[o+1*ncT+c],v=w[o+2*ncT+c],ww=w[o+3*ncT+c],nut=w[o+5*ncT+c];
    float ru_d=qd[o+1*ncT+c], rv_d=qd[o+2*ncT+c], rw_d=qd[o+3*ncT+c], rE_d=qd[o+4*ncT+c], rn_d=qd[o+5*ncT+c];
    float ir=1.f/r;
    wd[o+0*ncT+c]=rd;
    wd[o+1*ncT+c]=(ru_d - u*rd)*ir;
    wd[o+2*ncT+c]=(rv_d - v*rd)*ir;
    wd[o+3*ncT+c]=(rw_d - ww*rd)*ir;
    // p = GM1*(rE - 0.5*rho*(u^2+v^2+w^2)); dp = GM1*(rE_d - 0.5*(u^2+v^2+w^2)*rd - rho*(u*u_d+...))
    float u_d=wd[o+1*ncT+c], v_d=wd[o+2*ncT+c], w_d=wd[o+3*ncT+c];
    float ke=0.5f*(u*u+v*v+ww*ww);
    wd[o+4*ncT+c]=GM1*(rE_d - ke*rd - r*(u*u_d+v*v_d+ww*w_d));
    wd[o+5*ncT+c]=(rn_d - nut*rd)*ir;
  }
}

// tangent flux kernel: mirrors fluxKernel<DIR> (order3/none/viscous) computing rdot += dF.
template<int DIR>
__global__ void fluxTanKernel(Blk B, const float* __restrict__ w, const float* __restrict__ wd,
                              float* __restrict__ rd, const float* __restrict__ x,
                              const float* __restrict__ y, const float* __restrict__ z,
                              float muinf, float Sc, int viscOn, float* __restrict__ rp) {
  int nm,n1,n2;
  if (DIR==0){ nm=B.ni; n1=B.nj; n2=B.nk; } else if (DIR==1){ nm=B.nj; n1=B.ni; n2=B.nk; } else { nm=B.nk; n1=B.ni; n2=B.nj; }
  int t1=blockIdx.x*blockDim.x+threadIdx.x, t2=blockIdx.y*blockDim.y+threadIdx.y;
  if (t1>=n1||t2>=n2) return;
  long o=(long)NV*B.coff, ncT=B.ncT;
  long si=1, sj=B.nit, sk=(long)B.nit*B.njt, sm,se,sz;
  if (DIR==0){ sm=si; se=sj; sz=sk; } else if (DIR==1){ sm=sj; se=sk; sz=si; } else { sm=sk; se=si; sz=sj; }
  long c0; if (DIR==0) c0=cidx(B,0,t1,t2); else if (DIR==1) c0=cidx(B,t1,0,t2); else c0=cidx(B,t1,t2,0);

  float win[36], wind[36];
  #pragma unroll
  for (int m=0;m<5;m++){ long c=c0+(m-3)*sm;
    for (int v=0;v<NV;v++){ win[m*NV+v]=w[o+v*ncT+c]; wind[m*NV+v]=wd[o+v*ncT+c]; } }
  float Fprev[NV], Fprevd[NV];
  for (int f=0; f<=nm; f++) {
    if (f>0){ for (int m=0;m<5;m++) for(int v=0;v<NV;v++){ win[m*NV+v]=win[(m+1)*NV+v]; wind[m*NV+v]=wind[(m+1)*NV+v]; } }
    { long c=c0+(f+2)*sm; for (int v=0;v<NV;v++){ win[5*NV+v]=w[o+v*ncT+c]; wind[5*NV+v]=wd[o+v*ncT+c]; } }

    float S[3],xe[3],xz[3]; jacFaceGeom<DIR>(B,x,y,z,f,t1,t2,S,xe,xz);
    float z3[3]={0,0,0};
    float F[NV], Fd[NV];
    flux_face3_d(win, wind, S, z3, 0.f, 0.f, F, Fd);   // inviscid F + dF (ugn=0, non-moving)

    if (viscOn) {
      // xxi from local node differences (flux.cu marching-vector, geometry-only)
      int mlo,mhi; float fac;
      if (f==0){ mlo=0; mhi=1; fac=0.25f; } else if (f==nm){ mlo=nm-1; mhi=nm; fac=0.25f; } else { mlo=f-1; mhi=f+1; fac=0.125f; }
      float ex=0,ey=0,ez=0;
      for (int p=0;p<2;p++) for(int qq=0;qq<2;qq++){ long nlo,nhi;
        if (DIR==0){ nlo=nidx(B,mlo,t1+p,t2+qq); nhi=nidx(B,mhi,t1+p,t2+qq); }
        else if (DIR==1){ nlo=nidx(B,t1+p,mlo,t2+qq); nhi=nidx(B,t1+p,mhi,t2+qq); }
        else { nlo=nidx(B,t1+p,t2+qq,mlo); nhi=nidx(B,t1+p,t2+qq,mhi); }
        nlo+=B.noff; nhi+=B.noff; ex+=x[nhi]-x[nlo]; ey+=y[nhi]-y[nlo]; ez+=z[nhi]-z[nlo]; }
      float xxi[3]={fac*ex,fac*ey,fac*ez};
      long cL=c0+(f-1)*sm, cR=c0+f*sm;
      // load transverse cells (full NV) + dots
      float cLp[NV],cLm[NV],cRp[NV],cRm[NV],dLp[NV],dLm[NV],dRp[NV],dRm[NV];
      float cLpd[NV],cLmd[NV],cRpd[NV],cRmd[NV],dLpd[NV],dLmd[NV],dRpd[NV],dRmd[NV];
      for (int v=0;v<NV;v++){
        cLp[v]=w[o+v*ncT+cL+se]; cLm[v]=w[o+v*ncT+cL-se]; cRp[v]=w[o+v*ncT+cR+se]; cRm[v]=w[o+v*ncT+cR-se];
        dLp[v]=w[o+v*ncT+cL+sz]; dLm[v]=w[o+v*ncT+cL-sz]; dRp[v]=w[o+v*ncT+cR+sz]; dRm[v]=w[o+v*ncT+cR-sz];
        cLpd[v]=wd[o+v*ncT+cL+se]; cLmd[v]=wd[o+v*ncT+cL-se]; cRpd[v]=wd[o+v*ncT+cR+se]; cRmd[v]=wd[o+v*ncT+cR-se];
        dLpd[v]=wd[o+v*ncT+cL+sz]; dLmd[v]=wd[o+v*ncT+cL-sz]; dRpd[v]=wd[o+v*ncT+cR+sz]; dRmd[v]=wd[o+v*ncT+cR-sz];
      }
      // wL,wR = win[2],win[3] (inline) with their dots
      const float* wL=&win[2*NV]; const float* wR=&win[3*NV];
      const float* wLd=&wind[2*NV]; const float* wRd=&wind[3*NV];
      viscFlux_face_d(wL,wLd,wR,wRd,cLp,cLpd,cLm,cLmd,cRp,cRpd,cRm,cRmd,
                      dLp,dLpd,dLm,dLmd,dRp,dRpd,dRm,dRmd, xe,z3,xz,z3,xxi,z3,S,z3, muinf,0.f,Sc,0.f, F,Fd);
    }
    if (f>0){ long cm=c0+(f-1)*sm; for (int v=0;v<NV;v++){ atomicAdd(&rd[o+v*ncT+cm], Fd[v]-Fprevd[v]);
                                                           if(rp) atomicAdd(&rp[o+v*ncT+cm], F[v]-Fprev[v]); } }
    for (int v=0;v<NV;v++){ Fprev[v]=F[v]; Fprevd[v]=Fd[v]; }
  }
}

// ---- driver: tangent residual  rd = (dR/dQ) qd  (flux + viscous; SA source added later)
void syncState(Sim& s);            // main.cu
void cons2prim(Sim& s);            // flux.cu
void computeRHS(Sim& s);           // flux.cu
void matchExchange(Sim& s);        // bc.cu  (1-to-1 periodic/block ghost copy; LINEAR)
void applyBC(Sim& s);              // bc.cu  (wall/symm LINEAR; farfield nonlinear -> approx)
void runForward(Sim& s, int nit, bool verbose);   // adjoint.cu/design.cu

__global__ void saTanKernel(Blk B, const float* w, const float* wd, float* rd, const float* x,
                            const float* y, const float* z, const float* vol, const float* wdist,
                            const char* ib, float muinf, float Sc, float* rp);  // fwd decl (defined below)

static void cuadTangentResidual(Sim& s, float* d_qd, float* d_wd, float* d_rd, float* d_rp) {
  Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  const Cfg& c = s.cfg; float Sc = 110.4f/c.tinf;
  long ncell = (long)B.nit*B.njt*B.nkt;
  cudaMemset(d_rd, 0, (long)NV*D.totC*4);
  if (d_rp) cudaMemset(d_rp, 0, (long)NV*D.totC*4);
  cons2primTanKernel<<<(ncell+127)/128,128>>>(B, D.q, d_qd, D.w, d_wd);
  // BC/match ghost tangent by BENIGN FD of applyBC: the ghost=f(interior) map is LOCAL and
  // O(1)-conditioned, so its FP32 FD is accurate (unlike the ill-conditioned dR/dQ whose FD
  // is what we replaced). Captures ALL BCs exactly (wall, farfield Riemann, symmetry, inlets).
  //   wpert = w + eps*wd; applyBC+match(wpert); wd := (wpert - w)/eps  (interior recovers wd,
  //   ghosts get the exact linearized BC response). eps small vs the O(1) BC map.
  { static float* d_wp=nullptr; static long capw=0; long NC=(long)NV*D.totC;
    if (capw<NC){ if(d_wp)cudaFree(d_wp); cudaMalloc(&d_wp,NC*4); capw=NC; }
    float epsb=1e-3f;
    cuadAxpyKernel<<<(NC+255)/256,256>>>(NC, D.w, d_wd, epsb, d_wp);   // wp = w + eps*wd
    float* wsave=s.dev[0].w; s.dev[0].w=d_wp; applyBC(s); matchExchange(s); s.dev[0].w=wsave;
    cuadBcFdKernel<<<(NC+255)/256,256>>>(NC, d_wp, D.w, epsb, d_wd);   // wd = (wp - w)/eps
    cudaDeviceSynchronize(); }
  dim3 tb(8,8);
  dim3 g0((B.nj+7)/8,(B.nk+7)/8), g1((B.ni+7)/8,(B.nk+7)/8), g2((B.ni+7)/8,(B.nj+7)/8);
  fluxTanKernel<0><<<g0,tb>>>(B,D.w,d_wd,d_rd,D.x,D.y,D.z,s.muinf,Sc,c.viscous,d_rp);
  fluxTanKernel<1><<<g1,tb>>>(B,D.w,d_wd,d_rd,D.x,D.y,D.z,s.muinf,Sc,c.viscous,d_rp);
  fluxTanKernel<2><<<g2,tb>>>(B,D.w,d_wd,d_rd,D.x,D.y,D.z,s.muinf,Sc,c.viscous,d_rp);
  long ncc=(long)B.ni*B.nj*B.nk;
  saTanKernel<<<(ncc+127)/128,128>>>(B,D.w,d_wd,d_rd,D.x,D.y,D.z,D.vol,D.wd,D.ib,s.muinf,Sc,d_rp);
  cudaDeviceSynchronize();
}

// exposed: exact tangent residual d_rd = (dR/dQ) d_qd (flux+viscous+BC+SA). Manages the
// wd scratch + BC ghost tangent internally. Used by buildJacobian's AD path (adjoint.cu).
void cuadTangentResidualDev(Sim& s, float* d_qd, float* d_rd) {
  static float* d_wd=nullptr; static long cap=0;
  long NC=(long)NV*s.dev[0].totC;
  if (cap<NC){ if(d_wd) cudaFree(d_wd); cudaMalloc(&d_wd,NC*4); cap=NC; }
  cuadTangentResidual(s, d_qd, d_wd, d_rd, nullptr);
}

// validate the AD tangent assembly against a central FD of the REAL computeRHS, on
// interior mean-flow rows (v=0..4, no SA source) of cells away from BC/seam (margin>=4).
template<int DIR> __global__ void fluxTanXKernel(Blk B, const float* __restrict__ w, float* __restrict__ rd,
  const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
  const float* __restrict__ dx, const float* __restrict__ dy, const float* __restrict__ dz,
  float muinf, float Sc, int viscOn, const float* __restrict__ wbc);   // fwd decl (geometry-mode tangent)
void cuadJacValidate(Sim& s) {
  Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  printf("=== cuad exact dR/dQ tangent-assembly validation (flux+viscous) ===\n");
  printf("  grid dims: ni=%d nj=%d nk=%d  (nit=%d njt=%d nkt=%d)\n", B.ni,B.nj,B.nk,B.nit,B.njt,B.nkt);
  runForward(s, s.cfg.niter, true);
  syncState(s);
  long NC = (long)NV*D.totC;
  float *d_qd,*d_wd,*d_rd,*d_rp; cudaMalloc(&d_qd,NC*4); cudaMalloc(&d_wd,NC*4); cudaMalloc(&d_rd,NC*4); cudaMalloc(&d_rp,NC*4);
  long o=(long)NV*B.coff, ncT=B.ncT;
  int mi=(B.ni>8)?4:0, mj=(B.nj>8)?4:0, mk=(B.nk>8)?4:0;
  // random interior qdot (zero on ghosts / margin<4 so FD-vs-AD is BC-free)
  std::vector<float> hqd(NC, 0.f);
  auto rnd=[&](long s2){ return sinf(1.7f*s2+0.3f); };
  for (int k=0;k<B.nk;k++) for(int j=0;j<B.nj;j++) for(int i=0;i<B.ni;i++){
    long cc=cidx(B,i,j,k);
    for (int v=0;v<NV;v++) hqd[o+v*ncT+cc]=0.02f*rnd((long)v+6*(i+7*j+11*k));
  }
  cudaMemcpy(d_qd,hqd.data(),NC*4,cudaMemcpyHostToDevice);
  // AD tangent residual (+ my primal flux residual for a consistency check vs computeRHS)
  cuadTangentResidual(s, d_qd, d_wd, d_rd, d_rp);
  std::vector<float> rAD(NC); cudaMemcpy(rAD.data(),d_rd,NC*4,cudaMemcpyDeviceToHost);
  std::vector<float> rPmine(NC); cudaMemcpy(rPmine.data(),d_rp,NC*4,cudaMemcpyDeviceToHost);
  // base real residual (computeRHS) for the primal consistency check
  computeRHS(s);
  std::vector<float> R0(NC); cudaMemcpy(R0.data(),D.r,NC*4,cudaMemcpyDeviceToHost);
  { double n=0,d=0; long cnt=0; double mx=0; int wv=-1;
    for (int k=mk;k<B.nk-mk;k++) for(int j=mj;j<B.nj-mj;j++) for(int i=mi;i<B.ni-mi;i++){
      long cc=cidx(B,i,j,k);
      for (int v=0;v<6;v++){ long a=o+v*ncT+cc; double e=rPmine[a]-R0[a]; n+=e*e; d+=(double)R0[a]*R0[a]; cnt++;
        double re=fabs(e)/(fabs(R0[a])+1e-9); if(re>mx&&fabs(R0[a])>1e-5){mx=re;wv=v;} } }
    printf("  PRIMAL consistency (my flux_face3 vs computeRHS, rows0-4): ||dR||/||R|| = %.3e (worst rel %.2e row %d)\n",
           sqrt(n/(d+1e-30)), mx, wv); }
  // FD of real computeRHS: R(q+eps qd) - R(q-eps qd)
  std::vector<float> q0(NC); cudaMemcpy(q0.data(),D.q,NC*4,cudaMemcpyDeviceToHost);
  float eps=5e-4f;
  std::vector<float> qp=q0, qm=q0;
  for (long i=0;i<NC;i++){ qp[i]=q0[i]+eps*hqd[i]; qm[i]=q0[i]-eps*hqd[i]; }
  cudaMemcpy(D.q,qp.data(),NC*4,cudaMemcpyHostToDevice); syncState(s); computeRHS(s);
  std::vector<float> Rp(NC); cudaMemcpy(Rp.data(),D.r,NC*4,cudaMemcpyDeviceToHost);
  cudaMemcpy(D.q,qm.data(),NC*4,cudaMemcpyHostToDevice); syncState(s); computeRHS(s);
  std::vector<float> Rm(NC); cudaMemcpy(Rm.data(),D.r,NC*4,cudaMemcpyDeviceToHost);
  cudaMemcpy(D.q,q0.data(),NC*4,cudaMemcpyHostToDevice); syncState(s);
  // SELF-CONSISTENCY: FD of MY primal flux with BC frozen (w +/- eps*wd, ghost wd=0),
  // isolating the flux tangent from the BC/syncState linearization. wd already in d_wd.
  {
    std::vector<float> w0(NC); cudaMemcpy(w0.data(),D.w,NC*4,cudaMemcpyDeviceToHost);
    std::vector<float> wdh(NC); cudaMemcpy(wdh.data(),d_wd,NC*4,cudaMemcpyDeviceToHost);
    float ep=2e-4f; const Cfg& c=s.cfg; float Sc=110.4f/c.tinf;
    dim3 tb(8,8); dim3 g0((B.nj+7)/8,(B.nk+7)/8),g1((B.ni+7)/8,(B.nk+7)/8),g2((B.ni+7)/8,(B.nj+7)/8);
    std::vector<float> wp(NC),wm(NC);
    for(long i=0;i<NC;i++){wp[i]=w0[i]+ep*wdh[i];wm[i]=w0[i]-ep*wdh[i];}
    float* d_z; cudaMalloc(&d_z,NC*4); cudaMemset(d_z,0,NC*4);   // zero wd for primal-only eval
    cudaMemcpy(D.w,wp.data(),NC*4,cudaMemcpyHostToDevice); cudaMemset(d_rp,0,NC*4);
    fluxTanKernel<0><<<g0,tb>>>(B,D.w,d_z,d_rd,D.x,D.y,D.z,s.muinf,Sc,c.viscous,d_rp);
    fluxTanKernel<1><<<g1,tb>>>(B,D.w,d_z,d_rd,D.x,D.y,D.z,s.muinf,Sc,c.viscous,d_rp);
    fluxTanKernel<2><<<g2,tb>>>(B,D.w,d_z,d_rd,D.x,D.y,D.z,s.muinf,Sc,c.viscous,d_rp);
    cudaDeviceSynchronize();
    std::vector<float> rpP(NC); cudaMemcpy(rpP.data(),d_rp,NC*4,cudaMemcpyDeviceToHost);
    cudaMemcpy(D.w,wm.data(),NC*4,cudaMemcpyHostToDevice); cudaMemset(d_rp,0,NC*4);
    fluxTanKernel<0><<<g0,tb>>>(B,D.w,d_z,d_rd,D.x,D.y,D.z,s.muinf,Sc,c.viscous,d_rp);
    fluxTanKernel<1><<<g1,tb>>>(B,D.w,d_z,d_rd,D.x,D.y,D.z,s.muinf,Sc,c.viscous,d_rp);
    fluxTanKernel<2><<<g2,tb>>>(B,D.w,d_z,d_rd,D.x,D.y,D.z,s.muinf,Sc,c.viscous,d_rp);
    cudaDeviceSynchronize();
    std::vector<float> rpM(NC); cudaMemcpy(rpM.data(),d_rp,NC*4,cudaMemcpyDeviceToHost);
    cudaMemcpy(D.w,w0.data(),NC*4,cudaMemcpyHostToDevice); cudaFree(d_z);
    double n=0,d=0; int wv=-1; double mx=0;
    for (int k=mk;k<B.nk-mk;k++) for(int j=mj;j<B.nj-mj;j++) for(int i=mi;i<B.ni-mi;i++){
      long cc=cidx(B,i,j,k);
      for (int v=0;v<5;v++){ long a=o+v*ncT+cc; double fd=(rpP[a]-rpM[a])/(2.0*ep); double e=rAD[a]-fd;
        n+=e*e; d+=fd*fd; double re=fabs(e)/(fabs(fd)+1e-12); if(re>mx&&fabs(fd)>1e-5){mx=re;wv=v;} } }
    printf("  SELF-CONSISTENCY (tangent vs FD-of-my-primal, BC frozen): ||AD-FD||/||FD|| = %.3e (worst rel %.2e row %d)\n",
           sqrt(n/(d+1e-30)), mx, wv);
  }
  // compare interior mean-flow rows, margin>=4
  double num=0,den=0,maxre=0; long nc=0; int wv=-1;
  for (int k=mk;k<B.nk-mk;k++) for(int j=mj;j<B.nj-mj;j++) for(int i=mi;i<B.ni-mi;i++){
    long cc=cidx(B,i,j,k);
    for (int v=0;v<6;v++){ long a=o+v*ncT+cc;
      double fd=(Rp[a]-Rm[a])/(2.0*eps), ad=rAD[a];
      num+=(ad-fd)*(ad-fd); den+=fd*fd; nc++;
      double re=fabs(ad-fd)/(fabs(fd)+1e-12); if(re>maxre&&fabs(fd)>1e-6){maxre=re;wv=v;} }
  }
  printf("  interior mean-flow rows: ||AD-FD||/||FD|| = %.3e  (%ld cells, worst rel %.2e row %d)\n",
         sqrt(num/(den+1e-30)), nc, maxre, wv);

  // ---- geometry-mode tangent (dR/dX) self-consistency vs computeRHS node-FD (rows 0-4 interior) ----
  { void recomputeGeom(Sim&); const Cfg& c=s.cfg; float Sc=110.4f/c.tinf;
    float *ddx,*ddy,*ddz; cudaMalloc(&ddx,D.totN*4); cudaMalloc(&ddy,D.totN*4); cudaMalloc(&ddz,D.totN*4);
    std::vector<float> hx(D.totN),hy(D.totN),hz(D.totN);
    cudaMemcpy(hx.data(),D.x,D.totN*4,cudaMemcpyDeviceToHost); cudaMemcpy(hy.data(),D.y,D.totN*4,cudaMemcpyDeviceToHost); cudaMemcpy(hz.data(),D.z,D.totN*4,cudaMemcpyDeviceToHost);
    // smooth interior node field (margin-safe): dx = f, dy = 0.7 f, dz = 0
    std::vector<float> fdx(D.totN,0.f),fdy(D.totN,0.f),fdz(D.totN,0.f);
    for (int k=0;k<B.nkN;k++) for(int j=0;j<B.njN;j++) for(int i=0;i<B.niN;i++){
      if (i<5||i>B.niN-6||k<5||k>B.nkN-6) continue;          // keep the stencil off the boundaries
      long n=B.noff+nidx(B,i,j,k); float f=sinf(0.3f*i)*cosf(0.25f*k);
      fdx[n]=f; fdy[n]=0.7f*f; }
    cudaMemcpy(ddx,fdx.data(),D.totN*4,cudaMemcpyHostToDevice); cudaMemcpy(ddy,fdy.data(),D.totN*4,cudaMemcpyHostToDevice); cudaMemcpy(ddz,fdz.data(),D.totN*4,cudaMemcpyHostToDevice);
    dim3 tb(8,8); dim3 g0((B.nj+7)/8,(B.nk+7)/8),g1((B.ni+7)/8,(B.nk+7)/8),g2((B.ni+7)/8,(B.nj+7)/8);
    cudaMemset(d_rd,0,NC*4);
    fluxTanXKernel<0><<<g0,tb>>>(B,D.w,d_rd,D.x,D.y,D.z,ddx,ddy,ddz,s.muinf,Sc,c.viscous,nullptr);
    fluxTanXKernel<1><<<g1,tb>>>(B,D.w,d_rd,D.x,D.y,D.z,ddx,ddy,ddz,s.muinf,Sc,c.viscous,nullptr);
    fluxTanXKernel<2><<<g2,tb>>>(B,D.w,d_rd,D.x,D.y,D.z,ddx,ddy,ddz,s.muinf,Sc,c.viscous,nullptr);
    cudaDeviceSynchronize();
    std::vector<float> rAX(NC); cudaMemcpy(rAX.data(),d_rd,NC*4,cudaMemcpyDeviceToHost);
    float epx=2e-4f; std::vector<float> xp(D.totN),yp(D.totN),zp(D.totN);
    for(long n=0;n<D.totN;n++){ xp[n]=hx[n]+epx*fdx[n]; yp[n]=hy[n]+epx*fdy[n]; zp[n]=hz[n]+epx*fdz[n]; }
    cudaMemcpy(D.x,xp.data(),D.totN*4,cudaMemcpyHostToDevice); cudaMemcpy(D.y,yp.data(),D.totN*4,cudaMemcpyHostToDevice); cudaMemcpy(D.z,zp.data(),D.totN*4,cudaMemcpyHostToDevice);
    recomputeGeom(s); syncState(s); computeRHS(s);
    std::vector<float> RXp(NC); cudaMemcpy(RXp.data(),D.r,NC*4,cudaMemcpyDeviceToHost);
    for(long n=0;n<D.totN;n++){ xp[n]=hx[n]-epx*fdx[n]; yp[n]=hy[n]-epx*fdy[n]; zp[n]=hz[n]-epx*fdz[n]; }
    cudaMemcpy(D.x,xp.data(),D.totN*4,cudaMemcpyHostToDevice); cudaMemcpy(D.y,yp.data(),D.totN*4,cudaMemcpyHostToDevice); cudaMemcpy(D.z,zp.data(),D.totN*4,cudaMemcpyHostToDevice);
    recomputeGeom(s); syncState(s); computeRHS(s);
    std::vector<float> RXm(NC); cudaMemcpy(RXm.data(),D.r,NC*4,cudaMemcpyDeviceToHost);
    cudaMemcpy(D.x,hx.data(),D.totN*4,cudaMemcpyHostToDevice); cudaMemcpy(D.y,hy.data(),D.totN*4,cudaMemcpyHostToDevice); cudaMemcpy(D.z,hz.data(),D.totN*4,cudaMemcpyHostToDevice);
    recomputeGeom(s); syncState(s);
    double gn=0,gd=0,gmx=0; long gc=0; int gwv=-1;
    for (int k=mk;k<B.nk-mk;k++) for(int j=mj;j<B.nj-mj;j++) for(int i=mi;i<B.ni-mi;i++){ long cc=cidx(B,i,j,k);
      for (int v=0;v<5;v++){ long a=o+v*ncT+cc; double fd=(RXp[a]-RXm[a])/(2.0*epx), ad=rAX[a];
        gn+=(ad-fd)*(ad-fd); gd+=fd*fd; gc++; double re=fabs(ad-fd)/(fabs(fd)+1e-9); if(re>gmx&&fabs(fd)>1e-4){gmx=re;gwv=v;} } }
    printf("  GEOMETRY dR/dX rows0-4: ||AD-FD||/||FD|| = %.3e (%ld cells, worst rel %.2e row %d)\n",
           sqrt(gn/(gd+1e-30)), gc, gmx, gwv);
    cudaFree(ddx);cudaFree(ddy);cudaFree(ddz);
  }
  cudaFree(d_qd); cudaFree(d_wd); cudaFree(d_rd);
}

// tangent SA source kernel: mirrors saSourceKernel (RANS, desMode=0, bcmRetc=0, beta=1)
// loading loc + 6 face neighbours + 6 face-S vectors (+ their dots), calling sa_source_d,
// accumulating rd[5] += dsource. Primal accumulated into rp[5] for the consistency check.
__global__ void saTanKernel(Blk B, const float* __restrict__ w, const float* __restrict__ wd,
                            float* __restrict__ rd, const float* __restrict__ x,
                            const float* __restrict__ y, const float* __restrict__ z,
                            const float* __restrict__ vol, const float* __restrict__ wdist,
                            const char* __restrict__ ib, float muinf, float Sc, float* __restrict__ rp) {
  long n=(long)B.ni*B.nj*B.nk, o=(long)NV*B.coff, ncT=B.ncT;
  long si=1, sj=B.nit, sk=(long)B.nit*B.njt;
  for (long t=blockIdx.x*(long)blockDim.x+threadIdx.x; t<n; t+=(long)gridDim.x*blockDim.x) {
    int i=t%B.ni, j=(t/B.ni)%B.nj, k=t/((long)B.ni*B.nj);
    long c=cidx(B,i,j,k);
    if (ib[B.coff+c]!=IB_ACTIVE) continue;
    float loc[NV],locd[NV]; for(int v=0;v<NV;v++){ loc[v]=w[o+v*ncT+c]; locd[v]=wd[o+v*ncT+c]; }
    long nc[6]={c-si,c+si,c-sj,c+sj,c-sk,c+sk};
    float nbr[36],nbrd[36];
    for(int g=0;g<6;g++) for(int v=0;v<NV;v++){ nbr[6*g+v]=w[o+v*ncT+nc[g]]; nbrd[6*g+v]=wd[o+v*ncT+nc[g]]; }
    float Sf[18], Cc[3];
    faceI(B,x,y,z,i,  j,k,&Sf[0], Cc); faceI(B,x,y,z,i+1,j,k,&Sf[3], Cc);
    faceJ(B,x,y,z,i,j,  k,&Sf[6], Cc); faceJ(B,x,y,z,i,j+1,k,&Sf[9], Cc);
    faceK(B,x,y,z,i,j,k,  &Sf[12],Cc); faceK(B,x,y,z,i,j,k+1,&Sf[15],Cc);
    float z18[18]={0}; float Vv=vol[B.coff+c], wdc=wdist[B.coff+c];
    float dsrc;
    float src = sa_source_d(loc,locd, nbr,nbrd, Sf,z18, wdc,0.f, Vv,0.f, muinf,0.f, Sc,0.f, dsrc);
    atomicAdd(&rd[o+5*ncT+c], dsrc);
    if (rp) atomicAdd(&rp[o+5*ncT+c], src);
  }
}

// exact dJ/dQ (adjoint RHS b) via cuad AD of the wall force. Per wall face: for each
// conservative var v, build the cons2prim tangent column w_dot = dW/dQ_v (analytic),
// call force_face_d, project onto the CD/CL direction. djq[c0][v] = chain * dObj/dCD * dCD/dQ.
// objRaw: chain=1; squared objective: chain=(CD-target). dir = (cos,sin) for cd, (-sin,cos) cl.
__global__ void djqADKernel(Blk B, Patch P, const float* __restrict__ q, const float* __restrict__ w,
                            const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                            float pinf, float muinf, float Sc, float dcx, float dcy, float qd, float chain,
                            float* __restrict__ djq) {
  int na=P.a1-P.a0+1, nb=P.b1-P.b0+1;
  int ta=blockIdx.x*blockDim.x+threadIdx.x, tb=blockIdx.y*blockDim.y+threadIdx.y;
  if (ta>=na||tb>=nb) return;
  int a=P.a0+ta, b=P.b0+tb;
  int dir=P.face/2, side=P.face%2, nmDir=(dir==0)?B.ni:(dir==1)?B.nj:B.nk;
  long o=(long)NV*B.coff, ncT=B.ncT;
  float S[3], C[3]; int fpl=side?nmDir:0;
  if (dir==0) faceI(B,x,y,z,fpl,a,b,S,C); else if (dir==1) faceJ(B,x,y,z,b,fpl,a,S,C); else faceK(B,x,y,z,a,b,fpl,S,C);
  float sg=side?1.f:-1.f; S[0]*=sg; S[1]*=sg; S[2]*=sg;
  float am=sqrtf(S[0]*S[0]+S[1]*S[1]+S[2]*S[2])+1e-30f;
  int m0=side?nmDir-1:0; long c0;
  if (dir==0) c0=cidx(B,m0,a,b); else if (dir==1) c0=cidx(B,b,m0,a); else c0=cidx(B,a,b,m0);
  // dn (wall-normal dist) from local node diffs, matching forceKernel
  float nx=S[0]/am, ny=S[1]/am, nz=S[2]/am;
  int pw=fpl, pin=side?(nmDir-1):1; float dnv[3]={0,0,0};
  for (int p=0;p<2;p++) for(int qk=0;qk<2;qk++){ long ni_,nw_;
    if (dir==0){ ni_=nidx(B,pin,a+p,b+qk); nw_=nidx(B,pw,a+p,b+qk); }
    else if (dir==1){ ni_=nidx(B,b+p,pin,a+qk); nw_=nidx(B,b+p,pw,a+qk); }
    else { ni_=nidx(B,a+p,b+qk,pin); nw_=nidx(B,a+p,b+qk,pw); }
    ni_+=B.noff; nw_+=B.noff; dnv[0]+=x[ni_]-x[nw_]; dnv[1]+=y[ni_]-y[nw_]; dnv[2]+=z[ni_]-z[nw_]; }
  float dn=fabsf(0.125f*(dnv[0]*nx+dnv[1]*ny+dnv[2]*nz))+1e-30f;
  float ug[3]={0,0,0}, ugd[3]={0,0,0}, z3[3]={0,0,0};
  float wl[NV]; for(int v=0;v<NV;v++) wl[v]=w[o+v*ncT+c0];
  float rho=q[o+c0], u=wl[1],vv=wl[2],ww=wl[3],nut=wl[5], ir=1.f/rho;
  float F[3];
  for (int vv2=0; vv2<NV; vv2++) {
    // cons2prim tangent column dW/dQ_vv2 (analytic)
    float wd[NV]={0,0,0,0,0,0};
    if (vv2==0){ wd[0]=1.f; wd[1]=-u*ir; wd[2]=-vv*ir; wd[3]=-ww*ir; wd[5]=-nut*ir;
                 wd[4]=GM1*0.5f*(u*u+vv*vv+ww*ww); }
    else if (vv2==1){ wd[1]=ir; wd[4]=GM1*(-u); }
    else if (vv2==2){ wd[2]=ir; wd[4]=GM1*(-vv); }
    else if (vv2==3){ wd[3]=ir; wd[4]=GM1*(-ww); }
    else if (vv2==4){ wd[4]=GM1; }
    else { wd[5]=ir; }
    float Fd[3];
    force_face_d(wl,wd, S,z3, dn,0.f, am,0.f, pinf,0.f, muinf,0.f, Sc,0.f, ug,ugd, F,Fd);
    float dCD=(Fd[0]*dcx + Fd[1]*dcy)/qd;
    atomicAdd(&djq[o+vv2*ncT+c0], chain*dCD);
  }
}

// exact adjoint RHS b = dJ/dQ for objMode cd/cl (raw or squared), replacing the FP32-FD
// computeDJDQ (whose error the ill-conditioned adjoint amplifies).
void forces(Sim& s, double F[3]);   // implicit.cu
void computeDJDQ_AD(Sim& s) {
  Blk& B=s.blk[0]; DevMem& D=s.dev[0]; const Cfg& c=s.cfg;
  cudaMemset(D.djq, 0, (long)NV*D.totC*4);
  float alr=c.aoa*(float)M_PI/180.f, qd=0.5f*c.mach*c.mach*c.aref, Sc=110.4f/c.tinf;
  float dcx, dcy;
  if (c.objMode=="cl"){ dcx=-sinf(alr); dcy=cosf(alr); } else { dcx=cosf(alr); dcy=sinf(alr); }
  float chain=1.f;
  if (!c.objRaw){ double Fo[3]; forces(s,Fo); double val=(Fo[0]*dcx+Fo[1]*dcy)/qd; chain=(float)(val-c.objTarget); }
  dim3 tb(16,16);
  for (auto& P : s.patch) { if (P.type!=BC_WALL) continue;
    dim3 g((P.a1-P.a0+16)/16, (P.b1-P.b0+16)/16);
    djqADKernel<<<g,tb>>>(B,P,D.q,D.w,D.x,D.y,D.z, s.pinf, s.muinf, Sc, dcx,dcy,qd,chain, D.djq);
  }
  cudaDeviceSynchronize();
}

// geometry-mode tangent: r_dot = (dR/dX) dX for a node-position perturbation (dx,dy,dz).
// Q frozen (wind=0); the face metrics S/xe/xz/xxi carry the tangent (computed analytically
// from the node dots — geometry is polynomial in nodes, well-conditioned, no FP32 cancel).
// The AD flux/visc derivatives dF/dmetric are EXACT (no residual differencing). flux+viscous
// (mean-flow rows dominate resSensX); SA-row geometry (Sf/vol) omitted here.
template<int DIR>
__global__ void fluxTanXKernel(Blk B, const float* __restrict__ w, float* __restrict__ rd,
                               const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                               const float* __restrict__ dx, const float* __restrict__ dy, const float* __restrict__ dz,
                               float muinf, float Sc, int viscOn, const float* __restrict__ wbc) {
  int nm,n1,n2;
  if (DIR==0){ nm=B.ni; n1=B.nj; n2=B.nk; } else if (DIR==1){ nm=B.nj; n1=B.ni; n2=B.nk; } else { nm=B.nk; n1=B.ni; n2=B.nj; }
  int t1=blockIdx.x*blockDim.x+threadIdx.x, t2=blockIdx.y*blockDim.y+threadIdx.y;
  if (t1>=n1||t2>=n2) return;
  long o=(long)NV*B.coff, ncT=B.ncT;
  long si=1, sj=B.nit, sk=(long)B.nit*B.njt, sm,se,sz;
  if (DIR==0){ sm=si; se=sj; sz=sk; } else if (DIR==1){ sm=sj; se=sk; sz=si; } else { sm=sk; se=si; sz=sj; }
  long c0; if (DIR==0) c0=cidx(B,0,t1,t2); else if (DIR==1) c0=cidx(B,t1,0,t2); else c0=cidx(B,t1,t2,0);
  float win[36], wind[36]; float Fprevd[NV];   // wind = BC ghost geometry response (0 in interior)
  #pragma unroll
  for (int m=0;m<5;m++){ long c=c0+(m-3)*sm; for (int v=0;v<NV;v++){ win[m*NV+v]=w[o+v*ncT+c]; wind[m*NV+v]=wbc?wbc[o+v*ncT+c]:0.f; } }
  for (int f=0; f<=nm; f++) {
    if (f>0) for (int m=0;m<5;m++) for(int v=0;v<NV;v++){ win[m*NV+v]=win[(m+1)*NV+v]; wind[m*NV+v]=wind[(m+1)*NV+v]; }
    { long c=c0+(f+2)*sm; for (int v=0;v<NV;v++){ win[5*NV+v]=w[o+v*ncT+c]; wind[5*NV+v]=wbc?wbc[o+v*ncT+c]:0.f; } }
    // face corner nodes (matches faceGeom) + their dots -> S, S_dot, xe, xe_dot, xz, xz_dot
    long na,nb,nc,nd;
    if (DIR==0){ na=nidx(B,f,t1,t2); nb=nidx(B,f,t1+1,t2); nc=nidx(B,f,t1+1,t2+1); nd=nidx(B,f,t1,t2+1); }
    else if (DIR==1){ na=nidx(B,t1,f,t2); nb=nidx(B,t1,f,t2+1); nc=nidx(B,t1+1,f,t2+1); nd=nidx(B,t1+1,f,t2); }
    else { na=nidx(B,t1,t2,f); nb=nidx(B,t1+1,t2,f); nc=nidx(B,t1+1,t2+1,f); nd=nidx(B,t1,t2+1,f); }
    na+=B.noff; nb+=B.noff; nc+=B.noff; nd+=B.noff;
    float Ax=x[na],Ay=y[na],Az=z[na],Bx=x[nb],By=y[nb],Bz=z[nb],Cx=x[nc],Cy=y[nc],Cz=z[nc],Dx=x[nd],Dy=y[nd],Dz=z[nd];
    float Axd=dx[na],Ayd=dy[na],Azd=dz[na],Bxd=dx[nb],Byd=dy[nb],Bzd=dz[nb],Cxd=dx[nc],Cyd=dy[nc],Czd=dz[nc],Dxd=dx[nd],Dyd=dy[nd],Dzd=dz[nd];
    float d1x=Cx-Ax,d1y=Cy-Ay,d1z=Cz-Az,d2x=Dx-Bx,d2y=Dy-By,d2z=Dz-Bz;
    float d1xd=Cxd-Axd,d1yd=Cyd-Ayd,d1zd=Czd-Azd,d2xd=Dxd-Bxd,d2yd=Dyd-Byd,d2zd=Dzd-Bzd;
    float S[3]={0.5f*(d1y*d2z-d1z*d2y),0.5f*(d1z*d2x-d1x*d2z),0.5f*(d1x*d2y-d1y*d2x)};
    float Sd[3]={0.5f*(d1yd*d2z+d1y*d2zd-d1zd*d2y-d1z*d2yd),
                 0.5f*(d1zd*d2x+d1z*d2xd-d1xd*d2z-d1x*d2zd),
                 0.5f*(d1xd*d2y+d1x*d2yd-d1yd*d2x-d1y*d2xd)};
    float xe[3]={0.5f*((Bx+Cx)-(Ax+Dx)),0.5f*((By+Cy)-(Ay+Dy)),0.5f*((Bz+Cz)-(Az+Dz))};
    float xed[3]={0.5f*((Bxd+Cxd)-(Axd+Dxd)),0.5f*((Byd+Cyd)-(Ayd+Dyd)),0.5f*((Bzd+Czd)-(Azd+Dzd))};
    float xz3[3]={0.5f*((Cx+Dx)-(Ax+Bx)),0.5f*((Cy+Dy)-(Ay+By)),0.5f*((Cz+Dz)-(Az+Bz))};
    float xzd[3]={0.5f*((Cxd+Dxd)-(Axd+Bxd)),0.5f*((Cyd+Dyd)-(Ayd+Byd)),0.5f*((Czd+Dzd)-(Azd+Bzd))};
    float F[NV],Fd[NV];
    flux_face3_d(win, wind, S, Sd, 0.f,0.f, F, Fd);
    if (viscOn) {
      int mlo,mhi; float fac;
      if (f==0){ mlo=0; mhi=1; fac=0.25f; } else if (f==nm){ mlo=nm-1; mhi=nm; fac=0.25f; } else { mlo=f-1; mhi=f+1; fac=0.125f; }
      float ex=0,ey=0,ez=0, exd=0,eyd=0,ezd=0;
      for (int p=0;p<2;p++) for(int qq=0;qq<2;qq++){ long nlo,nhi;
        if (DIR==0){ nlo=nidx(B,mlo,t1+p,t2+qq); nhi=nidx(B,mhi,t1+p,t2+qq); }
        else if (DIR==1){ nlo=nidx(B,t1+p,mlo,t2+qq); nhi=nidx(B,t1+p,mhi,t2+qq); }
        else { nlo=nidx(B,t1+p,t2+qq,mlo); nhi=nidx(B,t1+p,t2+qq,mhi); }
        nlo+=B.noff; nhi+=B.noff;
        ex+=x[nhi]-x[nlo]; ey+=y[nhi]-y[nlo]; ez+=z[nhi]-z[nlo];
        exd+=dx[nhi]-dx[nlo]; eyd+=dy[nhi]-dy[nlo]; ezd+=dz[nhi]-dz[nlo]; }
      float xxi[3]={fac*ex,fac*ey,fac*ez}, xxid[3]={fac*exd,fac*eyd,fac*ezd};
      long cL=c0+(f-1)*sm, cR=c0+f*sm;
      float cLp[NV],cLm[NV],cRp[NV],cRm[NV],dLp[NV],dLm[NV],dRp[NV],dRm[NV];
      float cLpd[NV],cLmd[NV],cRpd[NV],cRmd[NV],dLpd[NV],dLmd[NV],dRpd[NV],dRmd[NV];
      for (int v=0;v<NV;v++){ cLp[v]=w[o+v*ncT+cL+se]; cLm[v]=w[o+v*ncT+cL-se]; cRp[v]=w[o+v*ncT+cR+se]; cRm[v]=w[o+v*ncT+cR-se];
        dLp[v]=w[o+v*ncT+cL+sz]; dLm[v]=w[o+v*ncT+cL-sz]; dRp[v]=w[o+v*ncT+cR+sz]; dRm[v]=w[o+v*ncT+cR-sz];
        cLpd[v]=wbc?wbc[o+v*ncT+cL+se]:0.f; cLmd[v]=wbc?wbc[o+v*ncT+cL-se]:0.f; cRpd[v]=wbc?wbc[o+v*ncT+cR+se]:0.f; cRmd[v]=wbc?wbc[o+v*ncT+cR-se]:0.f;
        dLpd[v]=wbc?wbc[o+v*ncT+cL+sz]:0.f; dLmd[v]=wbc?wbc[o+v*ncT+cL-sz]:0.f; dRpd[v]=wbc?wbc[o+v*ncT+cR+sz]:0.f; dRmd[v]=wbc?wbc[o+v*ncT+cR-sz]:0.f; }
      const float* wL=&win[2*NV]; const float* wR=&win[3*NV]; const float* wLd=&wind[2*NV]; const float* wRd=&wind[3*NV];
      viscFlux_face_d(wL,wLd,wR,wRd,cLp,cLpd,cLm,cLmd,cRp,cRpd,cRm,cRmd,dLp,dLpd,dLm,dLmd,dRp,dRpd,dRm,dRmd, xe,xed,xz3,xzd,xxi,xxid,S,Sd, muinf,0.f,Sc,0.f, F,Fd);
    }
    if (f>0){ long cm=c0+(f-1)*sm; for (int v=0;v<NV;v++) atomicAdd(&rd[o+v*ncT+cm], Fd[v]-Fprevd[v]); }
    for (int v=0;v<NV;v++) Fprevd[v]=Fd[v];
  }
}

// exact resSensX (psi^T dR/dX, compact metric/volume part, wd frozen) via the geometry-mode
// AD tangent, replacing the FP32-cancellation node-FD. Same colored node->box attribution as
// the FD resSensX (design.cu). NOTE: flux+viscous only (mean-flow rows); the SA-row geometry
// term (Sf/vol of the source) is not yet AD -> falls back to whatever the caller had for row 5.
__global__ void saTanXKernel(Blk B, const float* w, float* rd, const float* x, const float* y, const float* z,
                             const float* dx, const float* dy, const float* dz, const float* vol,
                             const float* wdist, const char* ib, float muinf, float Sc);  // fwd decl
void cuadResSensX_AD(Sim& s, const std::vector<float>& psi, std::vector<double>& gR) {
  Blk& B=s.blk[0]; DevMem& D=s.dev[0]; const Cfg& c=s.cfg; float Sc=110.4f/c.tinf;
  long tot=(long)B.niN*B.njN*B.nkN, o=(long)NV*B.coff, NC=(long)NV*D.totC;
  gR.assign(3*tot, 0.0);
  int P=c.sensP, W=(P-1)/2;
  void applyBC(Sim&); void matchExchange(Sim&);
  float *ddx,*ddy,*ddz,*drd,*wbase,*wbc; cudaMalloc(&ddx,D.totN*4); cudaMalloc(&ddy,D.totN*4); cudaMalloc(&ddz,D.totN*4);
  cudaMalloc(&drd,NC*4); cudaMalloc(&wbase,NC*4); cudaMalloc(&wbc,NC*4);
  cudaMemcpy(wbase, D.w, NC*4, cudaMemcpyDeviceToDevice);   // frozen base primitives (interior + ghosts)
  float* darr[3]={ddx,ddy,ddz}; float* Darr[3]={D.x,D.y,D.z};
  const float epsg=1e-4f;
  std::vector<float> Rd(NC);
  dim3 tb(8,8); dim3 g0((B.nj+7)/8,(B.nk+7)/8),g1((B.ni+7)/8,(B.nk+7)/8),g2((B.ni+7)/8,(B.nj+7)/8);
  for (int d=0; d<3; d++) {
    for (int cx=0;cx<P;cx++) for(int cy=0;cy<P;cy++) for(int cz=0;cz<P;cz++) {
      std::vector<long> nodes;
      for (int k=0;k<B.nkN;k++) for(int j=0;j<B.njN;j++) for(int i=0;i<B.niN;i++)
        if (i%P==cx&&j%P==cy&&k%P==cz) nodes.push_back(nidx(B,i,j,k));
      if (nodes.empty()) continue;
      cudaMemset(ddx,0,D.totN*4); cudaMemset(ddy,0,D.totN*4); cudaMemset(ddz,0,D.totN*4);
      for (size_t m=0;m<nodes.size();m++){ float v=1.f; cudaMemcpy(darr[d]+B.noff+nodes[m],&v,4,cudaMemcpyHostToDevice); }
      // BC-face geometry response (optional, adj_bcgeom): perturb nodes eps*ddir, applyBC
      // (ghost from moved face normals + FROZEN interior W), wbc=(W-Wbase)/eps. NEGLIGIBLE for
      // shape (wall no-slip ghost = -interior_u is normal-independent) so OFF by default -> the
      // per-colour applyBC (the bottleneck) is skipped.
      const float* wbcp=nullptr;
      if (s.cfg.adjBCgeom) {
        cuadAxpyKernel<<<(D.totN+255)/256,256>>>(D.totN, Darr[d], darr[d], epsg, Darr[d]);
        applyBC(s); matchExchange(s);
        cuadBcFdKernel<<<(NC+255)/256,256>>>(NC, D.w, wbase, epsg, wbc);
        cuadAxpyKernel<<<(D.totN+255)/256,256>>>(D.totN, Darr[d], darr[d], -epsg, Darr[d]);
        cudaMemcpy(D.w, wbase, NC*4, cudaMemcpyDeviceToDevice); wbcp=wbc;
      }
      cudaMemset(drd,0,NC*4);
      fluxTanXKernel<0><<<g0,tb>>>(B,D.w,drd,D.x,D.y,D.z,ddx,ddy,ddz,s.muinf,Sc,c.viscous,wbcp);
      fluxTanXKernel<1><<<g1,tb>>>(B,D.w,drd,D.x,D.y,D.z,ddx,ddy,ddz,s.muinf,Sc,c.viscous,wbcp);
      fluxTanXKernel<2><<<g2,tb>>>(B,D.w,drd,D.x,D.y,D.z,ddx,ddy,ddz,s.muinf,Sc,c.viscous,wbcp);
      if (c.viscous) { long ncc=(long)B.ni*B.nj*B.nk;   // SA-source geometry (dR[5]/d(Sf,V))
        saTanXKernel<<<(ncc+127)/128,128>>>(B,D.w,drd,D.x,D.y,D.z,ddx,ddy,ddz,D.vol,D.wd,D.ib,s.muinf,Sc); }
      cudaDeviceSynchronize();
      cudaMemcpy(Rd.data(),drd,NC*4,cudaMemcpyDeviceToHost);
      for (size_t m=0;m<nodes.size();m++){ long ng=nodes[m];
        int ni=ng%B.niN, nj=(ng/B.niN)%B.njN, nk=ng/((long)B.niN*B.njN);
        int i0=std::max(0,ni-W),i1=std::min(B.ni-1,ni+W),j0=std::max(0,nj-W),j1=std::min(B.nj-1,nj+W),k0=std::max(0,nk-W),k1=std::min(B.nk-1,nk+W);
        double dot=0;
        for (int k=k0;k<=k1;k++) for(int j=j0;j<=j1;j++) for(int i=i0;i<=i1;i++){ long cc=cidx(B,i,j,k);
          for (int v=0;v<NV;v++) dot += (double)psi[o+(long)v*B.ncT+cc]*(double)Rd[o+(long)v*B.ncT+cc]; }
        gR[d*tot+ng] += dot;
      }
    }
  }
  cudaFree(ddx);cudaFree(ddy);cudaFree(ddz);cudaFree(drd);cudaFree(wbase);cudaFree(wbc);
}

// exact dR[5]/dwd (SA source wall-distance sensitivity) via sa_source_d (wd_dot=1), replacing
// the FP32 uniform-bump FD in wdSensX. Per-cell dRdwd[coff+c].
__global__ void saDwdKernel(Blk B, const float* __restrict__ w, const float* __restrict__ x,
                            const float* __restrict__ y, const float* __restrict__ z,
                            const float* __restrict__ vol, const float* __restrict__ wdist,
                            const char* __restrict__ ib, float muinf, float Sc, float* __restrict__ dRdwd) {
  long n=(long)B.ni*B.nj*B.nk, o=(long)NV*B.coff, ncT=B.ncT;
  long si=1, sj=B.nit, sk=(long)B.nit*B.njt;
  for (long t=blockIdx.x*(long)blockDim.x+threadIdx.x; t<n; t+=(long)gridDim.x*blockDim.x) {
    int i=t%B.ni, j=(t/B.ni)%B.nj, k=t/((long)B.ni*B.nj); long c=cidx(B,i,j,k);
    if (ib[B.coff+c]!=IB_ACTIVE){ dRdwd[B.coff+c]=0.f; continue; }
    float loc[NV],z6[NV]={0,0,0,0,0,0}; for(int v=0;v<NV;v++) loc[v]=w[o+v*ncT+c];
    long nc[6]={c-si,c+si,c-sj,c+sj,c-sk,c+sk}; float nbr[36],z36[36];
    for(int g=0;g<6;g++) for(int v=0;v<NV;v++){ nbr[6*g+v]=w[o+v*ncT+nc[g]]; z36[6*g+v]=0.f; }
    float Sf[18],Cc[3],z18[18]={0};
    faceI(B,x,y,z,i,j,k,&Sf[0],Cc); faceI(B,x,y,z,i+1,j,k,&Sf[3],Cc);
    faceJ(B,x,y,z,i,j,k,&Sf[6],Cc); faceJ(B,x,y,z,i,j+1,k,&Sf[9],Cc);
    faceK(B,x,y,z,i,j,k,&Sf[12],Cc); faceK(B,x,y,z,i,j,k+1,&Sf[15],Cc);
    float dsrc;
    sa_source_d(loc,z6, nbr,z36, Sf,z18, wdist[B.coff+c],1.f, vol[B.coff+c],0.f, muinf,0.f, Sc,0.f, dsrc);
    dRdwd[B.coff+c]=dsrc;   // wd_dot=1 -> dsrc = d(source)/d(wd)
  }
}
void cuadSaDwd(Sim& s, std::vector<float>& dRdwd) {
  Blk& B=s.blk[0]; DevMem& D=s.dev[0]; float Sc=110.4f/s.cfg.tinf;
  float* dd; cudaMalloc(&dd,D.totC*4); cudaMemset(dd,0,D.totC*4);
  long ncc=(long)B.ni*B.nj*B.nk;
  saDwdKernel<<<(ncc+127)/128,128>>>(B,D.w,D.x,D.y,D.z,D.vol,D.wd,D.ib,s.muinf,Sc,dd);
  cudaDeviceSynchronize();
  dRdwd.resize(D.totC); cudaMemcpy(dRdwd.data(),dd,D.totC*4,cudaMemcpyDeviceToHost); cudaFree(dd);
}

// face S & center + their node-position tangents (faceVec differentiated). n[4] = the 4
// corner node indices (already +noff); nd[i] via dx/dy/dz.
__device__ inline void faceVecD(const float* x,const float* y,const float* z,
                                const float* dx,const float* dy,const float* dz, const long n[4],
                                float S[3],float Sd[3],float C[3],float Cd[3]) {
  float ax=x[n[0]],ay=y[n[0]],az=z[n[0]],bx=x[n[1]],by=y[n[1]],bz=z[n[1]],cx=x[n[2]],cy=y[n[2]],cz=z[n[2]],ex=x[n[3]],ey=y[n[3]],ez=z[n[3]];
  float axd=dx[n[0]],ayd=dy[n[0]],azd=dz[n[0]],bxd=dx[n[1]],byd=dy[n[1]],bzd=dz[n[1]],cxd=dx[n[2]],cyd=dy[n[2]],czd=dz[n[2]],exd=dx[n[3]],eyd=dy[n[3]],ezd=dz[n[3]];
  float d1x=cx-ax,d1y=cy-ay,d1z=cz-az,d2x=ex-bx,d2y=ey-by,d2z=ez-bz;
  float d1xd=cxd-axd,d1yd=cyd-ayd,d1zd=czd-azd,d2xd=exd-bxd,d2yd=eyd-byd,d2zd=ezd-bzd;
  S[0]=0.5f*(d1y*d2z-d1z*d2y); S[1]=0.5f*(d1z*d2x-d1x*d2z); S[2]=0.5f*(d1x*d2y-d1y*d2x);
  Sd[0]=0.5f*(d1yd*d2z+d1y*d2zd-d1zd*d2y-d1z*d2yd);
  Sd[1]=0.5f*(d1zd*d2x+d1z*d2xd-d1xd*d2z-d1x*d2zd);
  Sd[2]=0.5f*(d1xd*d2y+d1x*d2yd-d1yd*d2x-d1y*d2xd);
  C[0]=0.25f*(ax+bx+cx+ex); C[1]=0.25f*(ay+by+cy+ey); C[2]=0.25f*(az+bz+cz+ez);
  Cd[0]=0.25f*(axd+bxd+cxd+exd); Cd[1]=0.25f*(ayd+byd+cyd+eyd); Cd[2]=0.25f*(azd+bzd+czd+ezd);
}
// SA-source geometry tangent: dR[5]/dX via sa_source_d seeded with the 6 face-area dots (Sf_dot)
// and the cell-volume dot (V_dot), Q frozen. Adds to rd[5]. (loc/nbr dots = 0.)
__global__ void saTanXKernel(Blk B, const float* __restrict__ w, float* __restrict__ rd,
                             const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                             const float* __restrict__ dx, const float* __restrict__ dy, const float* __restrict__ dz,
                             const float* __restrict__ vol, const float* __restrict__ wdist, const char* __restrict__ ib, float muinf, float Sc) {
  long n=(long)B.ni*B.nj*B.nk, o=(long)NV*B.coff, ncT=B.ncT, si=1,sj=B.nit,sk=(long)B.nit*B.njt;
  for (long t=blockIdx.x*(long)blockDim.x+threadIdx.x; t<n; t+=(long)gridDim.x*blockDim.x) {
    int i=t%B.ni, j=(t/B.ni)%B.nj, k=t/((long)B.ni*B.nj); long c=cidx(B,i,j,k);
    if (ib[B.coff+c]!=IB_ACTIVE) continue;
    float loc[NV],z6[NV]={0,0,0,0,0,0}; for(int v=0;v<NV;v++) loc[v]=w[o+v*ncT+c];
    long nc[6]={c-si,c+si,c-sj,c+sj,c-sk,c+sk}; float nbr[36],z36[36];
    for(int g=0;g<6;g++) for(int v=0;v<NV;v++){ nbr[6*g+v]=w[o+v*ncT+nc[g]]; z36[6*g+v]=0.f; }
    // 6 faces: their corner node indices (matching faceI/J/K in metrics.cuh)
    long fn[6][4];
    fn[0][0]=nidx(B,i,j,k);   fn[0][1]=nidx(B,i,j+1,k);   fn[0][2]=nidx(B,i,j+1,k+1); fn[0][3]=nidx(B,i,j,k+1);   // faceI(i)
    fn[1][0]=nidx(B,i+1,j,k); fn[1][1]=nidx(B,i+1,j+1,k); fn[1][2]=nidx(B,i+1,j+1,k+1); fn[1][3]=nidx(B,i+1,j,k+1);// faceI(i+1)
    fn[2][0]=nidx(B,i,j,k);   fn[2][1]=nidx(B,i,j,k+1);   fn[2][2]=nidx(B,i+1,j,k+1); fn[2][3]=nidx(B,i+1,j,k);   // faceJ(j)
    fn[3][0]=nidx(B,i,j+1,k); fn[3][1]=nidx(B,i,j+1,k+1); fn[3][2]=nidx(B,i+1,j+1,k+1); fn[3][3]=nidx(B,i+1,j+1,k);// faceJ(j+1)
    fn[4][0]=nidx(B,i,j,k);   fn[4][1]=nidx(B,i+1,j,k);   fn[4][2]=nidx(B,i+1,j+1,k); fn[4][3]=nidx(B,i,j+1,k);   // faceK(k)
    fn[5][0]=nidx(B,i,j,k+1); fn[5][1]=nidx(B,i+1,j,k+1); fn[5][2]=nidx(B,i+1,j+1,k+1); fn[5][3]=nidx(B,i,j+1,k+1);// faceK(k+1)
    float Sf[18],Sfd[18]; float Vd=0.f; const float sgn[6]={-1,1,-1,1,-1,1};
    for (int f=0;f<6;f++){ long nn[4]; for(int t2=0;t2<4;t2++) nn[t2]=B.noff+fn[f][t2];
      float S[3],Sd[3],C[3],Cd[3]; faceVecD(x,y,z,dx,dy,dz,nn,S,Sd,C,Cd);
      for(int m=0;m<3;m++){ Sf[3*f+m]=S[m]; Sfd[3*f+m]=Sd[m]; }
      Vd += sgn[f]*(Sd[0]*C[0]+Sd[1]*C[1]+Sd[2]*C[2] + S[0]*Cd[0]+S[1]*Cd[1]+S[2]*Cd[2]); }
    Vd *= (1.f/3.f);
    float dsrc;   // Sf (primal) from faceVecD matches faceI/J/K node order (verified)
    sa_source_d(loc,z6, nbr,z36, Sf,Sfd, wdist[B.coff+c],0.f, vol[B.coff+c], Vd, muinf,0.f, Sc,0.f, dsrc);
    atomicAdd(&rd[o+5*ncT+c], dsrc);
  }
}
