// cuad runtime support (device build inside cudaflow). Reverse-mode tape macros +
// a host-only atomicAdd shim (unused on device, where atomicAdd is intrinsic).
#pragma once
#ifndef CUAD_TAPE_SIZE
#define CUAD_TAPE_SIZE 256
#endif
#define cuad_push(v) (_cuad_tape[_cuad_tp++] = (v))
#define cuad_pop(v) ((v) = _cuad_tape[--_cuad_tp])
#if !defined(__CUDACC__)
static inline double atomicAdd(double *a, double v) { double o=*a; *a+=v; return o; }
static inline float atomicAdd(float *a, float v) { float o=*a; *a+=v; return o; }
#endif
