#include "common.h"
#include "metrics.cuh"
#include "thermo.cuh"

// =====================================================================
// Full diagonalized ADI (Pulliam–Chaussee) building blocks + self-validation.
//
// For a face with unit normal n=(nx,ny,nz), the conservative Euler flux Jacobian
// A_n = dF_n/dQ has eigenvalues (Un, Un, Un, Un+c, Un-c), Un = n.u, and diagonalizes
// as A_n = T Λ T^{-1}. DADI solves the approximate-factored implicit system by
// transforming the residual to characteristic variables (T^{-1}·r), doing SCALAR
// tridiagonal solves per characteristic field with those eigenvalues, coupling between
// directions with N = T_a^{-1} T_b, and transforming back (T·). Perfect gas (γ const).
//
// This file first provides matT / matTinv (full 5x5 for validation) and the analytic
// Jacobian; dadiValidate checks T·T^{-1}=I and T·Λ·T^{-1}·δq == (finite-diff A)·δq so
// the transforms are proven correct before the DADI sweep is built on them.
// =====================================================================

// primitive state at a cell (rho,u,v,w,p) + sound speed
struct PState { float rho, u, v, w, p, c, H, q2; };
__device__ inline PState pstate(const float W[5]) {
  PState s; s.rho=W[0]; s.u=W[1]; s.v=W[2]; s.w=W[3]; s.p=W[4];
  s.c = sqrtf(GAM*s.p/s.rho);
  s.q2 = s.u*s.u + s.v*s.v + s.w*s.w;
  s.H = s.c*s.c/GM1 + 0.5f*s.q2;          // total enthalpy (perfect gas)
  return s;
}

// Right eigenvectors T (columns for eigenvalues [Un, Un, Un, Un+c, Un-c]).
// Pulliam–Chaussee tangent-free form with unit metric n=(nx,ny,nz). T[row][col].
__device__ inline void matT(const PState& s, float nx, float ny, float nz, float T[5][5]) {
  float u=s.u,v=s.v,w=s.w,rho=s.rho,c=s.c,H=s.H,q2=s.q2;
  float th = nx*u + ny*v + nz*w;
  float a = rho/(1.4142135624f*c);        // α = ρ/(√2 c)
  // columns 0,1,2: shear/entropy (eigenvalue Un); columns 3,4: acoustic (Un±c)
  T[0][0]=nx;               T[0][1]=ny;               T[0][2]=nz;               T[0][3]=a;            T[0][4]=a;
  T[1][0]=nx*u;             T[1][1]=ny*u - nz*rho;    T[1][2]=nz*u + ny*rho;    T[1][3]=a*(u+nx*c);  T[1][4]=a*(u-nx*c);
  T[2][0]=nx*v + nz*rho;    T[2][1]=ny*v;             T[2][2]=nz*v - nx*rho;    T[2][3]=a*(v+ny*c);  T[2][4]=a*(v-ny*c);
  T[3][0]=nx*w - ny*rho;    T[3][1]=ny*w + nx*rho;    T[3][2]=nz*w;             T[3][3]=a*(w+nz*c);  T[3][4]=a*(w-nz*c);
  T[4][0]=nx*0.5f*q2 + rho*(nz*v - ny*w);
  T[4][1]=ny*0.5f*q2 + rho*(nx*w - nz*u);
  T[4][2]=nz*0.5f*q2 + rho*(ny*u - nx*v);
  T[4][3]=a*(H + c*th);
  T[4][4]=a*(H - c*th);
}

// Left eigenvectors T^{-1} (rows for eigenvalues [Un,Un,Un,Un+c,Un-c]).
__device__ inline void matTinv(const PState& s, float nx, float ny, float nz, float Ti[5][5]) {
  float u=s.u,v=s.v,w=s.w,rho=s.rho,c=s.c,q2=s.q2;
  float th = nx*u + ny*v + nz*w;
  float phi2 = 0.5f*GM1*q2;               // φ² = (γ-1)/2 q²
  float b = GM1/(c*c);                    // β = (γ-1)/c²
  float pc2 = phi2/(c*c);                 // φ²/c²  (entropy-row diagonal term)
  float s2 = 1.f/(1.4142135624f*rho*c);   // 1/(√2 ρ c)  (acoustic-row scale)
  // row0..2: entropy + 2 shear (eigenvalue Un)
  Ti[0][0]=nx*(1.f - pc2) - (nz*v - ny*w)/rho;
  Ti[0][1]=nx*b*u;
  Ti[0][2]=nx*b*v + nz/rho;
  Ti[0][3]=nx*b*w - ny/rho;
  Ti[0][4]=-nx*b;
  Ti[1][0]=ny*(1.f - pc2) - (nx*w - nz*u)/rho;
  Ti[1][1]=ny*b*u - nz/rho;
  Ti[1][2]=ny*b*v;
  Ti[1][3]=ny*b*w + nx/rho;
  Ti[1][4]=-ny*b;
  Ti[2][0]=nz*(1.f - pc2) - (ny*u - nx*v)/rho;
  Ti[2][1]=nz*b*u + ny/rho;
  Ti[2][2]=nz*b*v - nx/rho;
  Ti[2][3]=nz*b*w;
  Ti[2][4]=-nz*b;
  // row3,4: acoustic (Un±c)
  Ti[3][0]=s2*(phi2 - c*th);
  Ti[3][1]=s2*(nx*c - GM1*u);
  Ti[3][2]=s2*(ny*c - GM1*v);
  Ti[3][3]=s2*(nz*c - GM1*w);
  Ti[3][4]=s2*GM1;
  Ti[4][0]=s2*(phi2 + c*th);
  Ti[4][1]=s2*(-nx*c - GM1*u);
  Ti[4][2]=s2*(-ny*c - GM1*v);
  Ti[4][3]=s2*(-nz*c - GM1*w);
  Ti[4][4]=s2*GM1;
}

__device__ inline void mv5(const float M[5][5], const float x[5], float y[5]) {
  #pragma unroll
  for (int i=0;i<5;i++){ float s=0.f; for(int j=0;j<5;j++) s+=M[i][j]*x[j]; y[i]=s; }
}

// conservative Euler flux in direction n (unit) — for the finite-difference Jacobian check
__device__ inline void fluxN(const float Q[5], float nx, float ny, float nz, float F[5]) {
  float rho=fmaxf(Q[0],1e-8f), ri=1.f/rho, u=Q[1]*ri, v=Q[2]*ri, w=Q[3]*ri;
  float p=GM1*(Q[4]-0.5f*rho*(u*u+v*v+w*w));
  float Un=nx*u+ny*v+nz*w, m=rho*Un;
  F[0]=m; F[1]=m*u+p*nx; F[2]=m*v+p*ny; F[3]=m*w+p*nz; F[4]=(Q[4]+p)*Un;
}

// self-validation: for a few states/directions, err = || T Λ T^{-1} δq - A_fd δq || + || T T^{-1} - I ||
__global__ void dadiValidate(float* err) {
  float W[5] = {1.2f, 0.3f, -0.15f, 0.08f, 0.9f};       // rho,u,v,w,p
  float n3[3][3] = {{1,0,0},{0.5773503f,0.5773503f,0.5773503f},{0.f,0.8f,-0.6f}};
  float maxe = 0.f;
  PState s = pstate(W);
  float Q[5]={W[0], W[0]*W[1], W[0]*W[2], W[0]*W[3], W[4]/GM1 + 0.5f*W[0]*s.q2};
  for (int d=0; d<3; d++) {
    float nx=n3[d][0], ny=n3[d][1], nz=n3[d][2];
    float nrm=sqrtf(nx*nx+ny*ny+nz*nz); nx/=nrm; ny/=nrm; nz/=nrm;
    float T[5][5], Ti[5][5]; matT(s,nx,ny,nz,T); matTinv(s,nx,ny,nz,Ti);
    // T*Ti - I
    for (int i=0;i<5;i++) for (int j=0;j<5;j++){ float p=0; for(int k=0;k<5;k++) p+=T[i][k]*Ti[k][j];
      maxe=fmaxf(maxe, fabsf(p-(i==j?1.f:0.f))); }
    // T Λ Ti δq  vs  A_fd δq
    float th=nx*s.u+ny*s.v+nz*s.w, lam[5]={th,th,th,th+s.c,th-s.c};
    float dq[5]={0.01f,-0.02f,0.015f,0.005f,-0.03f};
    float t1[5]; mv5(Ti,dq,t1); for(int k=0;k<5;k++) t1[k]*=lam[k];
    float Adq[5]; mv5(T,t1,Adq);
    float eps=1e-3f, Fp[5],Fm[5],Qp[5],Qm[5];
    for(int k=0;k<5;k++){Qp[k]=Q[k]+eps*dq[k];Qm[k]=Q[k]-eps*dq[k];}
    fluxN(Qp,nx,ny,nz,Fp); fluxN(Qm,nx,ny,nz,Fm);
    for(int k=0;k<5;k++) maxe=fmaxf(maxe, fabsf(Adq[k]-(Fp[k]-Fm[k])/(2.f*eps)));
  }
  *err = maxe;
}

float dadiSelfTest() {
  float* d; CUCHK(cudaMalloc(&d,4)); dadiValidate<<<1,1>>>(d);
  float h; CUCHK(cudaMemcpy(&h,d,4,cudaMemcpyDeviceToHost)); cudaFree(d);
  return h;
}

// ============================================================ DADI sweep
// direction-d cell metric: unit normal n and face-area magnitude (avg of the two d-faces)
__device__ inline void dirMetric(const Blk& B, const float* x, const float* y, const float* z,
                                 int i, int j, int k, int d, float n[3], float& Smag) {
  float S0[3], S1[3], C[3];
  if (d==0){ faceI(B,x,y,z,i,j,k,S0,C); faceI(B,x,y,z,i+1,j,k,S1,C); }
  else if (d==1){ faceJ(B,x,y,z,i,j,k,S0,C); faceJ(B,x,y,z,i,j+1,k,S1,C); }
  else { faceK(B,x,y,z,i,j,k,S0,C); faceK(B,x,y,z,i,j,k+1,S1,C); }
  float Sx=0.5f*(S0[0]+S1[0]), Sy=0.5f*(S0[1]+S1[1]), Sz=0.5f*(S0[2]+S1[2]);
  Smag = sqrtf(Sx*Sx+Sy*Sy+Sz*Sz)+1e-30f;
  n[0]=Sx/Smag; n[1]=Sy/Smag; n[2]=Sz/Smag;
}
__device__ inline void loadW(const float* w, long o, long ncT, long c, float W[5]) {
  #pragma unroll
  for (int v=0;v<5;v++) W[v]=w[o+(long)v*ncT+c];
}
// X <- T_d^{-1} (-r/D_dadi)     (D_dadi = vol/dtl + dualJ*vol : time terms only)
__global__ void dadiTinvRHS(Blk B, int d, const float* w, const float* r, const float* diag,
                            const float* xx, const float* yy, const float* zz,
                            const char* ib, float* X) {
  long o=(long)NV*B.coff, n=(long)B.ni*B.nj*B.nk;
  for (long t=blockIdx.x*(long)blockDim.x+threadIdx.x; t<n; t+=(long)gridDim.x*blockDim.x){
    int i=t%B.ni, j=(t/B.ni)%B.nj, k=t/((long)B.ni*B.nj); long c=cidx(B,i,j,k), cc=B.coff+c;
    if (ib[cc]!=IB_ACTIVE){ for(int v=0;v<5;v++) X[o+(long)v*B.ncT+c]=0.f; continue; }
    float W[5]; loadW(w,o,B.ncT,c,W); PState s=pstate(W);
    float nrm[3],Sm; dirMetric(B,xx,yy,zz,i,j,k,d,nrm,Sm);
    float Ti[5][5]; matTinv(s,nrm[0],nrm[1],nrm[2],Ti);
    float iD=-1.f/diag[cc];
    float rhs[5]; for(int v=0;v<5;v++) rhs[v]=r[o+(long)v*B.ncT+c]*iD;
    float Xc[5]; mv5(Ti,rhs,Xc);
    for(int v=0;v<5;v++) X[o+(long)v*B.ncT+c]=Xc[v];
  }
}
// X <- T_b^{-1} T_a X   (couple characteristic vars from direction a to b)
__global__ void dadiCouple(Blk B, int a, int b, const float* w, const float* xx, const float* yy, const float* zz,
                           const char* ib, float* X) {
  long o=(long)NV*B.coff, n=(long)B.ni*B.nj*B.nk;
  for (long t=blockIdx.x*(long)blockDim.x+threadIdx.x; t<n; t+=(long)gridDim.x*blockDim.x){
    int i=t%B.ni, j=(t/B.ni)%B.nj, k=t/((long)B.ni*B.nj); long c=cidx(B,i,j,k), cc=B.coff+c;
    if (ib[cc]!=IB_ACTIVE) continue;
    float W[5]; loadW(w,o,B.ncT,c,W); PState s=pstate(W);
    float na[3],nb[3],Sa,Sb; dirMetric(B,xx,yy,zz,i,j,k,a,na,Sa); dirMetric(B,xx,yy,zz,i,j,k,b,nb,Sb);
    float Ta[5][5],Tib[5][5]; matT(s,na[0],na[1],na[2],Ta); matTinv(s,nb[0],nb[1],nb[2],Tib);
    float Xc[5]; for(int v=0;v<5;v++) Xc[v]=X[o+(long)v*B.ncT+c];
    float Y[5]; mv5(Ta,Xc,Y); float Z[5]; mv5(Tib,Y,Z);
    for(int v=0;v<5;v++) X[o+(long)v*B.ncT+c]=Z[v];
  }
}
// dq(mean flow) <- T_d X
__global__ void dadiTfinal(Blk B, int d, const float* w, const float* xx, const float* yy, const float* zz,
                           const char* ib, const float* X, float* dq) {
  long o=(long)NV*B.coff, n=(long)B.ni*B.nj*B.nk;
  for (long t=blockIdx.x*(long)blockDim.x+threadIdx.x; t<n; t+=(long)gridDim.x*blockDim.x){
    int i=t%B.ni, j=(t/B.ni)%B.nj, k=t/((long)B.ni*B.nj); long c=cidx(B,i,j,k), cc=B.coff+c;
    if (ib[cc]!=IB_ACTIVE){ for(int v=0;v<5;v++) dq[o+(long)v*B.ncT+c]=0.f; continue; }
    float W[5]; loadW(w,o,B.ncT,c,W); PState s=pstate(W);
    float nrm[3],Sm; dirMetric(B,xx,yy,zz,i,j,k,d,nrm,Sm);
    float T[5][5]; matT(s,nrm[0],nrm[1],nrm[2],T);
    float Xc[5]; for(int v=0;v<5;v++) Xc[v]=X[o+(long)v*B.ncT+c];
    float dqc[5]; mv5(T,Xc,dqc);
    for(int v=0;v<5;v++) dq[o+(long)v*B.ncT+c]=dqc[v];
  }
}
// per-cell coefficients of the DADI tridiagonal in direction DIR, all 5 characteristic fields.
// (I + D^{-1} Λ_d δ_d), 1st-order upwind eigenvalue split -> diagonally dominant.
//   λ̂_k = λ_k |S_d| / D_dadi,  λ_k in {Un,Un,Un,Un+c,Un-c},  diag=1+|λ̂|, sub=-λ̂+, sup=λ̂-.
__device__ inline void dadiCoef(const Blk& B, const float* w, const float* diag,
                                const float* xx, const float* yy, const float* zz,
                                int i, int j, int k, int DIR, long o, long c, long cc,
                                float lo[5], float di[5], float up[5], int precond, float mfloor) {
  float W[5]; loadW(w,o,B.ncT,c,W); PState s=pstate(W);
  float nrm[3],Sm; dirMetric(B,xx,yy,zz,i,j,k,DIR,nrm,Sm);
  float Un=nrm[0]*s.u+nrm[1]*s.v+nrm[2]*s.w;
  float iD=Sm/diag[cc];
  float ceff=s.c;
  float lam[5]={Un,Un,Un,Un+s.c,Un-s.c};
  // low-Mach preconditioning (LHS only): replace the stiff acoustic eigenvalues Un±c with the
  // Weiss-Smith/Choi-Merkle preconditioned pair λ±=½[(1+β)Un±√((1-β)²Un²+4βc²)] (convective Un
  // unchanged), β=min(1,max(M²,mfloor²)). At M→0 λ±→O(velocity) so the acoustic line no longer
  // gets a tiny effective step; diag[] carries the matching preconditioned dtl (dtKernel). RHS
  // residual is untouched so the converged solution is identical — only convergence accelerates.
  if (precond) {
    float M2=(s.u*s.u+s.v*s.v+s.w*s.w)/fmaxf(s.c*s.c,1e-20f);
    float beta=fminf(1.f,fmaxf(M2,mfloor*mfloor));
    float disc=sqrtf((1.f-beta)*(1.f-beta)*Un*Un + 4.f*beta*s.c*s.c);
    lam[3]=0.5f*((1.f+beta)*Un+disc); lam[4]=0.5f*((1.f+beta)*Un-disc);
    ceff=0.5f*disc;   // preconditioned sound speed c' scales the entropy-fix floor below
  }
  // KFLOW DADI entropy fix (deltaf=0.005): floor |λ| at δ(|Un|+c') so the implicit line
  // coupling never vanishes near stagnation (blade root) — without it the solve is
  // locally identity there and the correction is inaccurate exactly where flow is slow.
  float flr = 0.005f*(fabsf(Un)+ceff);
  #pragma unroll
  for(int v=0;v<5;v++){ float lv=lam[v];
    if (fabsf(lv) < flr) lv = (lv>=0.f) ? flr : -flr;
    float lh=lv*iD, lp=fmaxf(lh,0.f), lm=fminf(lh,0.f);
    lo[v]=-lp; di[v]=1.f+lp-lm; up[v]=lm; }
}
// Thomas along each DIR-line for all 5 fields. cp = scratch for c' [NV*totC]; X holds rhs (d') in/out.
template<int DIR>
__global__ void dadiTri(Blk B, const float* w, const float* diag,
                        const float* xx, const float* yy, const float* zz, const char* ib,
                        float* X, float* cp, int precond, float mfloor) {
  int nd=(DIR==0)?B.ni:(DIR==1)?B.nj:B.nk;
  int t1=(DIR==0)?B.nj:B.ni, t2=(DIR==0)?B.nk:(DIR==1)?B.nk:B.nj;
  long nl=(long)t1*t2, o=(long)NV*B.coff;
  for (long L=blockIdx.x*(long)blockDim.x+threadIdx.x; L<nl; L+=(long)gridDim.x*blockDim.x){
    int a=(int)(L%t1), b=(int)(L/t1);
    float cprev[5]={0,0,0,0,0}, dprev[5]={0,0,0,0,0};
    for (int m=0;m<nd;m++){                                       // forward: store c' in cp, d' in X
      int i=(DIR==0)?m:a, j=(DIR==1)?m:(DIR==0)?a:b, kk=(DIR==2)?m:b;
      long c=cidx(B,i,j,kk), cc=B.coff+c;
      float lo[5],di[5],up[5];
      if (ib[cc]!=IB_ACTIVE){ for(int v=0;v<5;v++){lo[v]=0.f;di[v]=1.f;up[v]=0.f;} }
      else dadiCoef(B,w,diag,xx,yy,zz,i,j,kk,DIR,o,c,cc,lo,di,up,precond,mfloor);
      #pragma unroll
      for(int v=0;v<5;v++){ long ri=o+(long)v*B.ncT+c; float rd=1.f/(di[v]-lo[v]*cprev[v]);
        float pc=up[v]*rd; cp[ri]=pc; float dv=(X[ri]-lo[v]*dprev[v])*rd; X[ri]=dv;
        cprev[v]=pc; dprev[v]=dv; }
    }
    float qn[5]={0,0,0,0,0};
    for (int m=nd-1;m>=0;m--){                                    // back: x = d' - c' x_next
      int i=(DIR==0)?m:a, j=(DIR==1)?m:(DIR==0)?a:b, kk=(DIR==2)?m:b;
      long c=cidx(B,i,j,kk);
      #pragma unroll
      for(int v=0;v<5;v++){ long ri=o+(long)v*B.ncT+c; float dv=X[ri]-cp[ri]*qn[v]; X[ri]=dv; qn[v]=dv; }
    }
  }
}

// turbulence (var 5) point-implicit, and copy mean-flow dq is done via dadiTfinal; here var5:
__global__ void dadiTurb(Blk B, const float* r, const float* diag, const float* dsa, const char* ib, float* dq) {
  long o=(long)NV*B.coff, n=(long)B.ni*B.nj*B.nk;
  for (long t=blockIdx.x*(long)blockDim.x+threadIdx.x; t<n; t+=(long)gridDim.x*blockDim.x){
    int i=t%B.ni, j=(t/B.ni)%B.nj, k=t/((long)B.ni*B.nj); long c=cidx(B,i,j,k), cc=B.coff+c;
    long ri=o+5L*B.ncT+c;
    dq[ri] = (ib[cc]==IB_ACTIVE) ? (-r[ri])/(diag[cc]+dsa[cc]) : 0.f;
  }
}

// one DADI factored solve: dq <- [T_ξ(I+..)N(I+..)N(I+..)T_ζ^{-1}]^{-1} (-r). X/cp are [NV*totC] scratch.
void dadiSolve(Sim& s) {
  for (int d=0; d<s.ndev; d++){ CUCHK(cudaSetDevice(d)); CUCHK(cudaMemset(s.dev[d].dq,0,(long)NV*s.dev[d].totC*4)); }
  int ns=s.staticBlks();
  for (int b=0;b<ns;b++){
    const Blk& B=s.blk[b]; CUCHK(cudaSetDevice(B.dev)); DevMem& D=s.dev[B.dev];
    long n=(long)B.ni*B.nj*B.nk; int nb=(int)std::min((n+255)/256,(long)65535);
    long nl0=(long)B.nj*B.nk, nl1=(long)B.ni*B.nk, nl2=(long)B.ni*B.nj;
    float* X=D.rhsS; float* cp=D.dadiCp;    // reuse ADI scratch rhsS as X, dadiCp for c'
    int pc=s.cfg.precond; float mf=s.cfg.precondMfloor;
    dadiTinvRHS<<<nb,256>>>(B,0,D.w,D.r,D.diag,D.x,D.y,D.z,D.ib,X);
    dadiTri<0><<<(int)std::min((nl0+255)/256,(long)65535),256>>>(B,D.w,D.diag,D.x,D.y,D.z,D.ib,X,cp,pc,mf);
    dadiCouple<<<nb,256>>>(B,0,1,D.w,D.x,D.y,D.z,D.ib,X);
    dadiTri<1><<<(int)std::min((nl1+255)/256,(long)65535),256>>>(B,D.w,D.diag,D.x,D.y,D.z,D.ib,X,cp,pc,mf);
    dadiCouple<<<nb,256>>>(B,1,2,D.w,D.x,D.y,D.z,D.ib,X);
    dadiTri<2><<<(int)std::min((nl2+255)/256,(long)65535),256>>>(B,D.w,D.diag,D.x,D.y,D.z,D.ib,X,cp,pc,mf);
    dadiTfinal<<<nb,256>>>(B,2,D.w,D.x,D.y,D.z,D.ib,X,D.dq);
    dadiTurb<<<nb,256>>>(B,D.r,D.diag,D.dsa,D.ib,D.dq);
  }
}
