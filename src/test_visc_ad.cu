// viscous flux tangent (viscFlux_face_d) vs central FD, directional over all 10 stencil cells.
#include <cstdio>
#include <cmath>
#include "cuad_flux_src.cu"
#include "cuad_flux_d.cuh"

__global__ void vcheck(const float* cells, const float* xe, const float* xz,
                       const float* xxi, const float* S, float muinf, float Sc, float* out) {
  // cells: 10 x NV  (wL,wR,cLp,cLm,cRp,cRm,dLp,dLm,dRp,dRm)
  const float* C[10]; for(int i=0;i<10;i++) C[i]=cells+i*NV;
  float d[10][NV], z3[3]={0,0,0};
  for(int i=0;i<10;i++) for(int v=0;v<NV;v++) d[i][v]=0.3f*sinf(2.1f*(i*NV+v)+0.4f)*fmaxf(fabsf(C[i][v]),1e-3f);
  float F[NV]={0,0,0,0,0,0}, Fd[NV]={0,0,0,0,0,0};
  viscFlux_face_d(C[0],d[0],C[1],d[1],C[2],d[2],C[3],d[3],C[4],d[4],C[5],d[5],
                  C[6],d[6],C[7],d[7],C[8],d[8],C[9],d[9], xe,z3,xz,z3,xxi,z3,S,z3, muinf,0.f,Sc,0.f, F,Fd);
  // FD along d
  float h=1e-3f;
  float cp[10][NV], cm[10][NV];
  for(int i=0;i<10;i++) for(int v=0;v<NV;v++){ cp[i][v]=C[i][v]+h*d[i][v]; cm[i][v]=C[i][v]-h*d[i][v]; }
  float Fp[NV]={0,0,0,0,0,0}, Fm[NV]={0,0,0,0,0,0};
  viscFlux_face(cp[0],cp[1],cp[2],cp[3],cp[4],cp[5],cp[6],cp[7],cp[8],cp[9], xe,xz,xxi,S, muinf,Sc,Fp);
  viscFlux_face(cm[0],cm[1],cm[2],cm[3],cm[4],cm[5],cm[6],cm[7],cm[8],cm[9], xe,xz,xxi,S, muinf,Sc,Fm);
  float mr=0,dn=0; for(int r=0;r<NV;r++) dn=fmaxf(dn,fabsf((Fp[r]-Fm[r])/(2*h)));
  int wr=-1;
  for(int r=0;r<NV;r++){ float fd=(Fp[r]-Fm[r])/(2*h); float re=fabsf(Fd[r]-fd)/(dn+1e-30f); if(re>mr){mr=re;wr=r;} }
  out[0]=mr; out[1]=(float)wr; for(int r=0;r<NV;r++){out[2+r]=Fd[r]; out[8+r]=(Fp[r]-Fm[r])/(2*h);}
}

int main(){
  float base[6]={1.0f,0.0999f,0.0035f,0.0021f,0.71429f,3e-3f};
  float hc[10*6];
  for(int i=0;i<10;i++) for(int v=0;v<6;v++) hc[i*6+v]=base[v]*(1.f+0.01f*sinf(1.7f*i+0.3f*v));
  float xe[3]={0.9f,0.05f,0.f}, xz[3]={0.02f,0.f,0.85f}, xxi[3]={0.03f,0.88f,0.f}, S[3]={0.012f,0.003f,0.f};
  float *dc,*dxe,*dxz,*dxi,*dS,*dout;
  cudaMalloc(&dc,60*4);cudaMalloc(&dxe,12);cudaMalloc(&dxz,12);cudaMalloc(&dxi,12);cudaMalloc(&dS,12);cudaMalloc(&dout,14*4);
  cudaMemcpy(dc,hc,60*4,cudaMemcpyHostToDevice);cudaMemcpy(dxe,xe,12,cudaMemcpyHostToDevice);
  cudaMemcpy(dxz,xz,12,cudaMemcpyHostToDevice);cudaMemcpy(dxi,xxi,12,cudaMemcpyHostToDevice);cudaMemcpy(dS,S,12,cudaMemcpyHostToDevice);
  vcheck<<<1,1>>>(dc,dxe,dxz,dxi,dS,5e-7f,0.4f,dout);
  cudaDeviceSynchronize();
  float o[14]; cudaMemcpy(o,dout,14*4,cudaMemcpyDeviceToHost);
  printf("viscFlux_face tangent vs FD (10-cell directional): max rel err = %.3e %s (worst F[%d])\n",
         o[0], o[0]<5e-3f?"[PASS]":"[check]",(int)o[1]);
  printf("  F_d AD:"); for(int r=0;r<6;r++) printf(" %.4e",o[2+r]);
  printf("\n  F_d FD:"); for(int r=0;r<6;r++) printf(" %.4e",o[8+r]); printf("\n");
  return 0;
}
