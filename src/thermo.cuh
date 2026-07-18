// Thermodynamics: calorically-perfect (constant gamma) or thermally-perfect
// (vibrational excitation -> temperature-dependent cv, gamma). The ideal-gas
// EOS p = rho*R*T holds in both, so T = GAM*p/rho is unchanged; only the
// caloric relation e(T) and the sound speed differ.
//
// Nondim: rho_inf=1, a_inf=1, T_inf=1. R=1/GAM, cv_tr=(5/2)R so gamma0=1.4.
// e_vib(T) = R*thetaV/(exp(thetaV/T)-1),  thetaV = theta_vib[K]/T_inf[K].
#pragma once
#include "common.h"

__host__ __device__ inline float th_evib(float T, const Thermo& th) {
  float x = th.thetaV / fmaxf(T, 1e-4f);
  return th.R * th.thetaV / (expf(fminf(x, 60.f)) - 1.f);
}
// specific internal energy e(T)
__host__ __device__ inline float th_espec(float T, const Thermo& th) {
  return (th.mode == 0) ? th.cvtr * T : th.cvtr * T + th_evib(T, th);
}
// cv(T) = de/dT
__host__ __device__ inline float th_cv(float T, const Thermo& th) {
  if (th.mode == 0) return th.cvtr;
  float x = th.thetaV / fmaxf(T, 1e-4f);
  float ex = expf(fminf(x, 60.f));
  float d = ex - 1.f;
  return th.cvtr + th.R * x * x * ex / (d * d);
}
// invert e(T) for T (Newton; perfect gas is exact in one step)
__host__ __device__ inline float th_TfromE(float espec, const Thermo& th) {
  float T = espec / th.cvtr;               // perfect-gas guess
  if (th.mode == 0) return T;
  #pragma unroll
  for (int it = 0; it < 6; it++) {
    float f = th_espec(T, th) - espec;
    float dT = f / th_cv(T, th);
    T -= dT;
    T = fmaxf(T, 1e-4f);
    if (fabsf(dT) < 1e-6f * T) break;
  }
  return T;
}

// pressure from density and internal-energy DENSITY (ei = E - kinetic)
__host__ __device__ inline float th_p(float rho, float ei, const Thermo& th) {
  if (th.mode == 0) return GM1 * ei;
  float T = th_TfromE(ei / fmaxf(rho, 1e-8f), th);
  return rho * th.R * T;
}
// total energy DENSITY from density, pressure, kinetic-energy density
__host__ __device__ inline float th_E(float rho, float p, float ke, const Thermo& th) {
  if (th.mode == 0) return p / GM1 + ke;
  float T = GAM * p / fmaxf(rho, 1e-8f);           // = p/(rho R)
  return rho * th_espec(T, th) + ke;
}
// sound speed squared
__host__ __device__ inline float th_a2(float rho, float p, const Thermo& th) {
  if (th.mode == 0) return GAM * p / rho;
  float T = GAM * p / fmaxf(rho, 1e-8f);
  float gam = 1.f + th.R / th_cv(T, th);
  return gam * p / rho;
}
// specific total-static enthalpy h = e + p/rho = e + R T
__host__ __device__ inline float th_h(float rho, float p, const Thermo& th) {
  if (th.mode == 0) return GAM / GM1 * p / rho;
  float T = GAM * p / fmaxf(rho, 1e-8f);
  return th_espec(T, th) + th.R * T;
}
