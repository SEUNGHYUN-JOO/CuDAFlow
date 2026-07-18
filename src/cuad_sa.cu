// cuad-generated SA-source derivatives, compiled into cudaflow.
//
// The tangent (cuad_sa_d.cuh) and adjoint (cuad_sa_b.cuh) of the SA source
// (src/cuad_sa_src.cu) are produced by the cuad tool:
//     cuad/cuad    src/cuad_sa_src.cu > src/cuad_sa_d.cuh
//     cuad/cuad -r src/cuad_sa_src.cu > src/cuad_sa_b.cuh
// (see `make cuad-gen`). This file exposes them and a GPU self-test that checks
// the generated adjoint (dsrc/dbeta for FIML, dsrc/dnut for the flow adjoint)
// against a central finite difference of the primal, on device. Run with
// `cuad_check = 1` in the config.
#include <cstdio>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include "cuad_rt.h"
#include "cuad_sa_src.cu" // sa_res (primal, __device__)
#include "cuad_sa_d.cuh"  // sa_res_d (tangent)
#include "cuad_sa_b.cuh"  // sa_res_b (adjoint)

// per-sample: max relative error of cuad adjoint (dsrc/dbeta, dsrc/dnut) vs FD
__global__ void cuadSaTestKernel(const float *in, int n, float *errBeta,
                                 float *errNut) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float *p = in + (long)i * 11;
  float rho=p[0],nut=p[1],mul=p[2],Om=p[3],d=p[4],beta=p[5],gam=p[6];
  float gn0=p[7],gn1=p[8],gn2=p[9],V=p[10];

  // cuad adjoint: seed=1 -> input adjoints are dsrc/d(input)
  float rb=0,nb=0,mb=0,ob=0,db=0,bb=0,gab=0,g0b=0,g1b=0,g2b=0,vb=0;
  sa_res_b(rho,rb, nut,nb, mul,mb, Om,ob, d,db, beta,bb, gam,gab,
           gn0,g0b, gn1,g1b, gn2,g2b, V,vb, 1.0f);

  // central finite difference of the primal
  float eb = 3e-3f, en = 3e-4f;
  float fdb = (sa_res(rho,nut,mul,Om,d,beta+eb,gam,gn0,gn1,gn2,V)
             - sa_res(rho,nut,mul,Om,d,beta-eb,gam,gn0,gn1,gn2,V)) / (2*eb);
  float fdn = (sa_res(rho,nut+en,mul,Om,d,beta,gam,gn0,gn1,gn2,V)
             - sa_res(rho,nut-en,mul,Om,d,beta,gam,gn0,gn1,gn2,V)) / (2*en);
  errBeta[i] = fabsf(bb - fdb) / (1e-8f + fabsf(fdb));
  errNut[i]  = fabsf(nb - fdn) / (1e-8f + fabsf(fdn));
}

void cuadSaSelfTest() {
  const int n = 256;
  std::vector<float> in((long)n * 11);
  for (int i = 0; i < n; i++) {
    float s = (float)i / (n - 1);
    float *p = &in[(long)i * 11];
    p[0] = 1.0f;                          // rho
    p[1] = 0.01f + 0.09f * s;             // nut
    p[2] = 5e-7f + 5e-6f * s;             // mul (molecular)
    p[3] = 20.f + 480.f * (1 - s);        // Om (vorticity)
    p[4] = 0.02f + 0.5f * s;              // d (wall distance)
    p[5] = 0.6f + 0.8f * (0.5f + 0.5f * std::sin(7.f * s)); // beta
    p[6] = 1.0f;                          // gammaBC
    p[7] = 0.3f * std::sin(3.f * s);      // gn0
    p[8] = 0.2f * std::cos(2.f * s);      // gn1
    p[9] = 0.1f * s;                      // gn2
    p[10] = 1e-4f + 1e-3f * s;            // V
  }
  float *dIn, *dEb, *dEn;
  cudaMalloc(&dIn, in.size() * 4);
  cudaMalloc(&dEb, n * 4);
  cudaMalloc(&dEn, n * 4);
  cudaMemcpy(dIn, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
  cuadSaTestKernel<<<(n + 127) / 128, 128>>>(dIn, n, dEb, dEn);
  cudaDeviceSynchronize();
  std::vector<float> eb(n), en(n);
  cudaMemcpy(eb.data(), dEb, n * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(en.data(), dEn, n * 4, cudaMemcpyDeviceToHost);
  float mb = 0, mn = 0;
  for (int i = 0; i < n; i++) { mb = fmaxf(mb, eb[i]); mn = fmaxf(mn, en[i]); }
  printf("=== cuad-generated SA-source adjoint self-test (GPU, %d samples) ===\n", n);
  printf("  dsrc/dbeta (FIML)  max rel err vs FD = %.3e  [%s]\n", mb, mb < 5e-3f ? "PASS" : "FAIL");
  printf("  dsrc/dnut  (flow)  max rel err vs FD = %.3e  [%s]\n", mn, mn < 5e-3f ? "PASS" : "FAIL");
  cudaFree(dIn); cudaFree(dEb); cudaFree(dEn);
}
