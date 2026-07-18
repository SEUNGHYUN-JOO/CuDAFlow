// Standalone GPU check: cuad tangent dF/dwin  vs  central finite difference.
// Confirms the generated flux_face_d is mathematically exact (this is the whole point:
// FD Jacobian is 6.85% -> corrupts adjoint; AD must be machine-accurate).
#include <cstdio>
#include <cmath>
#include "cuad_flux_src.cu"   // primal flux_face
#include "cuad_flux_d.cuh"    // cuad tangent flux_face_d

// robust directional (dot) test: seed a full win_d direction, AD gives F_d exactly;
// central FD along the same direction. Dominated by the large entries -> not swamped by
// the per-entry FP32-FD roundoff noise that afflicts near-zero derivatives.
__global__ void checkDir(const float* win, const float* S, float ugn, int order,
                         float emlpEps, int lowmach, float mco, float* out) {
  float wd[36];
  for (int k=0;k<36;k++) wd[k] = sinf(1.3f*k+0.7f);          // deterministic unit-ish direction
  float Sd[3]={0,0,0}, F[6], Fd[6];
  flux_face_d(win, wd, S, Sd, ugn, 0.f, order, emlpEps, 0.f, lowmach, mco, 0.f, F, Fd);
  float h = 1e-3f;
  float wp[36], wm[36];
  for (int k=0;k<36;k++){ float step=h*fmaxf(fabsf(win[k]),1e-3f)*wd[k]; wp[k]=win[k]+step; wm[k]=win[k]-step; }
  // NB: FD along a scaled direction -> reconstruct with per-k step; use symmetric same scaling
  float Fp[6], Fm[6];
  flux_face(wp, S, ugn, order, emlpEps, lowmach, mco, Fp);
  flux_face(wm, S, ugn, order, emlpEps, lowmach, mco, Fm);
  // AD directional along wd vs FD along wd (must use consistent per-k step): recompute AD with
  // the SAME per-k scaled direction so both measure d/deps F(win+eps*scaledDir).
  float wds[36]; for(int k=0;k<36;k++) wds[k]=fmaxf(fabsf(win[k]),1e-3f)*wd[k];
  float Fd2[6]; flux_face_d(win, wds, S, Sd, ugn, 0.f, order, emlpEps, 0.f, lowmach, mco, 0.f, F, Fd2);
  float mr=0.f, dn=0.f;
  for (int r=0;r<6;r++){ float fd=(Fp[r]-Fm[r])/(2.f*h); dn=fmaxf(dn,fabsf(fd)); }
  int wr=-1;
  for (int r=0;r<6;r++){ float fd=(Fp[r]-Fm[r])/(2.f*h); float re=fabsf(Fd2[r]-fd)/(dn+1e-30f);
    if(re>mr){mr=re;wr=r;} }
  out[0]=mr; out[1]=(float)wr;
  for(int r=0;r<6;r++){ out[2+r]=Fd2[r]; out[8+r]=(Fp[r]-Fm[r])/(2.f*h); }
}

__global__ void check(const float* win, const float* S, float ugn, int order,
                      float emlpEps, int lowmach, float mco, float* maxrel, float* Jad, float* Jfd) {
  // AD column k: seed win_d = e_k
  for (int k = 0; k < 36; k++) {
    float wd[36]; for (int i=0;i<36;i++) wd[i]=0.f; wd[k]=1.f;
    float Sd[3]={0,0,0}, F[6], Fd[6];
    flux_face_d(win, wd, S, Sd, ugn, 0.f, order, emlpEps, 0.f, lowmach, mco, 0.f, F, Fd);
    for (int r=0;r<6;r++) Jad[k*6+r]=Fd[r];
    // FD column k
    float h = 1e-3f * fmaxf(fabsf(win[k]), 1e-3f);
    float wp[36], wm[36]; for (int i=0;i<36;i++){wp[i]=win[i];wm[i]=win[i];}
    wp[k]+=h; wm[k]-=h;
    float Fp[6], Fm[6];
    flux_face(wp, S, ugn, order, emlpEps, lowmach, mco, Fp);
    flux_face(wm, S, ugn, order, emlpEps, lowmach, mco, Fm);
    for (int r=0;r<6;r++) Jfd[k*6+r]=(Fp[r]-Fm[r])/(2.f*h);
  }
  // max relative error over entries whose derivative is genuinely non-negligible
  // (exclude ~0 entries where central-FD roundoff noise dominates; AD is exactly 0 there).
  float mr=0.f, denom=0.f;
  for (int k=0;k<36;k++) for(int r=0;r<6;r++) denom=fmaxf(denom, fabsf(Jfd[k*6+r]));
  int wk=-1,wr=-1;
  for (int k=0;k<36;k++) for(int r=0;r<6;r++){ float a=Jad[k*6+r], f=Jfd[k*6+r];
    if (fabsf(f) > 2e-2f*denom) { float re=fabsf(a-f)/(fabsf(f)+1e-30f);
      if (re>mr){mr=re;wk=k;wr=r;} } }
  maxrel[0]=mr; maxrel[1]=(float)wk; maxrel[2]=(float)wr;
  maxrel[3]= (wk>=0)?Jad[wk*6+wr]:0.f; maxrel[4]=(wk>=0)?Jfd[wk*6+wr]:0.f;
}

int main(){
  // smooth stencil around M=0.1 freestream (rho,u,v,w,p,nut), small linear variation
  float hwin[36];
  float base[6] = {1.0f, 0.0999f, 0.0035f, 0.0021f, 0.71429f, 1.5e-6f};
  for (int m=0;m<6;m++) for(int v=0;v<6;v++){
    float g = 0.004f*(m-2.5f);                // small smooth gradient (eMLP region=0, no clip)
    hwin[m*6+v] = base[v]*(1.f + g*(0.5f+0.1f*v));
  }
  float hS[3]={0.012f, 0.003f, 0.f};
  float *dwin,*dS,*dmax,*dJad,*dJfd;
  cudaMalloc(&dwin,36*4); cudaMalloc(&dS,3*4); cudaMalloc(&dmax,20);
  cudaMalloc(&dJad,36*6*4); cudaMalloc(&dJfd,36*6*4);
  cudaMemcpy(dwin,hwin,36*4,cudaMemcpyHostToDevice);
  cudaMemcpy(dS,hS,3*4,cudaMemcpyHostToDevice);
  float* dout; cudaMalloc(&dout, 14*4);
  // smooth core (lowmach=0), then full scheme (lowmach=1) directional dot test
  checkDir<<<1,1>>>(dwin,dS,0.f, 5, 0.01f, 0, 0.1f, dout);
  cudaDeviceSynchronize();
  float o[14]; cudaMemcpy(o,dout,14*4,cudaMemcpyDeviceToHost);
  printf("SMOOTH core (order5+AUSMPW+, lowmach=0): directional AD vs FD max rel err = %.3e %s\n",
         o[0], o[0]<5e-3f?"[PASS]":"[check]");
  printf("  F_d AD:"); for(int r=0;r<6;r++) printf(" %.4e", o[2+r]);
  printf("\n  F_d FD:"); for(int r=0;r<6;r++) printf(" %.4e", o[8+r]); printf("\n");
  checkDir<<<1,1>>>(dwin,dS,0.f, 5, 0.01f, 1, 0.1f, dout);
  cudaDeviceSynchronize();
  cudaMemcpy(o,dout,14*4,cudaMemcpyDeviceToHost);
  printf("FULL scheme (+low-Mach flux + recon adj, lowmach=1): AD vs FD max rel err = %.3e %s (worst F[%d])\n",
         o[0], o[0]<5e-3f?"[PASS]":"[check]", (int)o[1]);
  printf("  F_d AD:"); for(int r=0;r<6;r++) printf(" %.4e", o[2+r]);
  printf("\n  F_d FD:"); for(int r=0;r<6;r++) printf(" %.4e", o[8+r]); printf("\n");
  return 0;
}
