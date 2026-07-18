#include "common.h"
#include "metrics.cuh"
#include "thermo.cuh"

// =============================================================== cons2prim
__global__ void c2pKernel(Blk B, const Blk* __restrict__ bb, const float* __restrict__ q, float* __restrict__ w, Thermo th) {
  if (bb) B = bb[blockIdx.y];
  long o = (long)NV * B.coff;
  for (long c = blockIdx.x * (long)blockDim.x + threadIdx.x; c < B.ncT; c += (long)gridDim.x * blockDim.x) {
    float rho = fmaxf(q[o + c], 1e-8f);
    float ri = 1.f / rho;
    float u = q[o + B.ncT + c] * ri, v = q[o + 2*B.ncT + c] * ri, ww = q[o + 3*B.ncT + c] * ri;
    float p = th_p(rho, q[o + 4*B.ncT + c] - 0.5f * rho * (u*u + v*v + ww*ww), th);
    w[o + c] = rho;
    w[o + B.ncT + c] = u; w[o + 2*B.ncT + c] = v; w[o + 3*B.ncT + c] = ww;
    w[o + 4*B.ncT + c] = fmaxf(p, 1e-8f);
    w[o + 5*B.ncT + c] = q[o + 5*B.ncT + c] * ri;   // nu-tilde
  }
}

void cons2prim(Sim& s) {
  int ns = s.staticBlks();
  for (int b = 0; b < ns; b++) {
    const Blk& B = s.blk[b];
    CUCHK(cudaSetDevice(B.dev));
    int nb = (int)std::min((B.ncT + 255) / 256, (long)65535);
    c2pKernel<<<nb, 256>>>(B, nullptr, s.dev[B.dev].q, s.dev[B.dev].w, s.thermo);
  }
  int nbr = s.brickBlks();
  if (nbr) {
    const Blk& B = s.blk[ns];
    dim3 g((unsigned)std::min((B.ncT + 255) / 256, (long)65535), nbr);
    c2pKernel<<<g, 256>>>(B, s.amr.dBricks, s.dev[0].q, s.dev[0].w, s.thermo);
  }
}

// =============================================================== Ducros shock sensor (per cell)
// phi = div^2 / (div^2 + curl^2 + eps): ~1 in compression (shocks), ~0 in vortical flow.
__global__ void ducrosKernel(Blk B, const Blk* __restrict__ bb, const float* __restrict__ w,
                             const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                             const float* __restrict__ vol, float* __restrict__ shk) {
  if (bb) B = bb[blockIdx.y];
  long o = (long)NV * B.coff;
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = cidx(B, i, j, k);
    long si = 1, sj = B.nit, sk = (long)B.nit * B.njt;
    float V = fmaxf(vol[B.coff + c], 1e-30f);
    float gu[3] = {0,0,0}, gv[3] = {0,0,0}, gw[3] = {0,0,0};
    float S[3], C[3];
    for (int d = 0; d < 3; d++) {
      long st = (d == 0) ? si : (d == 1) ? sj : sk;
      for (int pm = 0; pm < 2; pm++) {
        if (d == 0) faceI(B, x, y, z, i + pm, j, k, S, C);
        else if (d == 1) faceJ(B, x, y, z, i, j + pm, k, S, C);
        else faceK(B, x, y, z, i, j, k + pm, S, C);
        float sgn = pm ? 1.f : -1.f;
        long cn = c + (pm ? st : -st);
        float fu = 0.5f*(w[o + B.ncT + c] + w[o + B.ncT + cn]);
        float fv = 0.5f*(w[o + 2*B.ncT + c] + w[o + 2*B.ncT + cn]);
        float fw = 0.5f*(w[o + 3*B.ncT + c] + w[o + 3*B.ncT + cn]);
        for (int m = 0; m < 3; m++) { gu[m] += sgn*fu*S[m]; gv[m] += sgn*fv*S[m]; gw[m] += sgn*fw*S[m]; }
      }
    }
    float Vi = 1.f/V;
    float div = (gu[0]+gv[1]+gw[2])*Vi;
    float wx = (gw[1]-gv[2])*Vi, wy = (gu[2]-gw[0])*Vi, wz = (gv[0]-gu[1])*Vi;
    float d2 = div*div, o2 = wx*wx+wy*wy+wz*wz;
    float cs2 = GAM*w[o + 4*B.ncT + c]/w[o + c];          // (a/Delta)^2 reference scale
    float eps = 1e-4f*cs2/cbrtf(V*V);
    // Ducros magnitude * SMOOTH compression gate (0.5(1-div/|div|) via a softened sign,
    // so the sensor is differentiable across div=0 for the discrete adjoint).
    float comp = 0.5f*(1.f - div*rsqrtf(div*div + eps));  // ~1 for div<0 (compression), ~0 for div>0
    shk[B.coff + c] = comp * d2/(d2 + o2 + eps);
  }
}

void computeShockSensor(Sim& s) {
  if (s.cfg.shockSensor != 2 && s.cfg.shockSensor != 3) return;
  int ns = s.staticBlks();
  for (int b = 0; b < ns; b++) {
    const Blk& B = s.blk[b];
    CUCHK(cudaSetDevice(B.dev));
    DevMem& D = s.dev[B.dev];
    long n = (long)B.ni * B.nj * B.nk;
    int nb = (int)std::min((n + 255) / 256, (long)65535);
    ducrosKernel<<<nb, 256>>>(B, nullptr, D.w, D.x, D.y, D.z, D.vol, D.shk);
  }
  int nbr = s.brickBlks();
  if (nbr) {
    const Blk& B = s.blk[ns];
    DevMem& D = s.dev[0];
    long n = (long)B.ni * B.nj * B.nk;
    dim3 g((unsigned)std::min((n + 255) / 256, (long)65535), nbr);
    ducrosKernel<<<g, 256>>>(B, s.amr.dBricks, D.w, D.x, D.y, D.z, D.vol, D.shk);
  }
}

// =============================================================== reconstruction
// st[0..5] = cells f-3 .. f+2 around face f. order 1 (pure upwind, used for the
// first-order preconditioner Jacobian), 2 (van Albada MUSCL), 3, 5.
// s6 blends toward 6th-order central interpolation (s6=1: pure central).
__device__ inline void reconLR(const float st[6], int order, float s6, float& qL, float& qR) {
  if (order <= 1) { qL = st[2]; qR = st[3]; return; }
  if (order == 5) {
    qL = (2.f*st[0] - 13.f*st[1] + 47.f*st[2] + 27.f*st[3] - 3.f*st[4]) * (1.f/60.f);
    qR = (2.f*st[5] - 13.f*st[4] + 47.f*st[3] + 27.f*st[2] - 3.f*st[1]) * (1.f/60.f);
  } else if (order == 3) {
    qL = (-st[1] + 5.f*st[2] + 2.f*st[3]) * (1.f/6.f);
    qR = ( 2.f*st[2] + 5.f*st[3] - st[4]) * (1.f/6.f);
  } else {
    const float eps = 1e-12f;
    float dm = st[2]-st[1], dp = st[3]-st[2];
    float sl = (2.f*dm*dp + eps) / (dm*dm + dp*dp + eps);
    qL = st[2] + 0.25f * fmaxf(sl, 0.f) * (dm + dp);
    float dm2 = st[3]-st[2], dp2 = st[4]-st[3];
    float sr = (2.f*dm2*dp2 + eps) / (dm2*dm2 + dp2*dp2 + eps);
    qR = st[3] - 0.25f * fmaxf(sr, 0.f) * (dm2 + dp2);
  }
  if (s6 > 0.f) {
    float qc = (st[0] - 8.f*st[1] + 37.f*st[2] + 37.f*st[3] - 8.f*st[4] + st[5]) * (1.f/60.f);
    qL += s6 * (qc - qL);
    qR += s6 * (qc - qR);
  }
}

// =============================================================== eMLP-VC reconstruction
// enhanced Multi-dimensional Limiting Process for Vorticity Conservation
//   (Hong, Lee, Yee & Park, "Enhanced High-Order Scheme for High-Resolution
//    Rotorcraft Flowfield Analysis", AIAA J 60(1), 2022; DOI 10.2514/1.J060803).
// Two steps: (1) per-cell flow distinguishing, (2) region-adaptive interpolation.
//  (1) sensing = |Phi_i - Phi_approx|/|Phi_i| from a central-diff approx (Eq.1);
//      the VC modification uses ONLY (rho,p) -- NOT velocity -- so a vortex core's
//      steep-but-smooth velocity gradient is not mislabelled as a discontinuity.
//        d_p > eps         -> nonlinear discont. (shock)   -> MLP  (TVD inline + multidim hull clip in kernel)
//        else d_rho > eps  -> linear   discont. (contact)  -> TVD MUSCL limiting
//        else              -> continuous                    -> pure high-order (no limiting)  [vorticity preserved]
//  (2) high-order value from reconLR (beta-form == Table 2 continuous case); limited
//      regions cap it with a TVD/superbee(2r) bound written via the effective beta.
//  + low-Mach adjustment (Kim & Kim; Eq.3-4): move the L/R states toward each other,
//      bounded by a superbee reconstruction, scaled by a = 1-min(1,max|M_L|,|M_R|)^2
//      (a->1 subsonic: less upwind dissipation; a->0 supersonic: inert).  regL/regR
//      return the region so the kernel can hull-clip only the shock (nonlinear) cells.
// NB: 4th-order central sensing is used for both order 3 and 5 (fits the 6-cell
//     rolling window; the paper's 6th-order sensing for order 5 would need a wider
//     stencil). Non-differentiable (like MLP) -> not for the differentiable adjoint.
__device__ inline int emlpRegion(float r_m2,float r_m1,float r_i,float r_p1,float r_p2,
                                 float p_m2,float p_m1,float p_i,float p_p1,float p_p2,float eps) {
  float rap = (-r_m2 + 4.f*r_m1 + 4.f*r_p1 - r_p2) * (1.f/6.f);
  float pap = (-p_m2 + 4.f*p_m1 + 4.f*p_p1 - p_p2) * (1.f/6.f);
  float dr = fabsf(rap - r_i) / (fabsf(r_i) + 1e-20f);
  float dp = fabsf(pap - p_i) / (fabsf(p_i) + 1e-20f);
  if (dp > eps) return 2;   // nonlinear discontinuous (shock)  -> MLP
  if (dr > eps) return 1;   // linear discontinuous (contact)   -> TVD
  return 0;                 // continuous                        -> high-order
}

__device__ inline void reconEMLPVC(const float win[6][NV], int order, float eps, int lowmach,
                                   float qL[NV], float qR[NV], int& regL, int& regR) {
  // ---- (1) flow distinguishing on (rho=var0, p=var4) for cell i (win2) and i+1 (win3) ----
  regL = emlpRegion(win[0][0],win[1][0],win[2][0],win[3][0],win[4][0],
                    win[0][4],win[1][4],win[2][4],win[3][4],win[4][4], eps);
  regR = emlpRegion(win[1][0],win[2][0],win[3][0],win[4][0],win[5][0],
                    win[1][4],win[2][4],win[3][4],win[4][4],win[5][4], eps);
  // ---- (2) region-adaptive interpolation, per primitive variable ----
  #pragma unroll
  for (int v = 0; v < 5; v++) {
    float st[6] = { win[0][v], win[1][v], win[2][v], win[3][v], win[4][v], win[5][v] };
    float hoL, hoR;
    reconLR(st, order, 0.f, hoL, hoR);        // high-order upwind (continuous-region value)
    // L state from cell i (win2)
    float dmL = win[2][v] - win[1][v];        // Delta_{i-1/2}
    float dpL = win[3][v] - win[2][v];        // Delta_{i+1/2}
    float qLv = hoL;
    if (regL != 0) {
      float beL = (fabsf(dmL) > 1e-20f) ? (hoL - win[2][v]) / (0.5f*dmL) : 0.f;  // effective beta
      float rL  = (fabsf(dmL) > 1e-20f) ? dpL / dmL : 0.f;
      float phi = fmaxf(0.f, fminf(2.f*rL, beL));    // TVD/MLP inline cap of the high-order slope
      qLv = win[2][v] + 0.5f*phi*dmL;
    }
    // R state from cell i+1 (win3)
    float dmR = win[3][v] - win[2][v];        // Delta_{i+1/2}
    float dpR = win[4][v] - win[3][v];        // Delta_{i+3/2}
    float qRv = hoR;
    if (regR != 0) {
      float beR = (fabsf(dpR) > 1e-20f) ? (win[3][v] - hoR) / (0.5f*dpR) : 0.f;
      float rR  = (fabsf(dpR) > 1e-20f) ? dmR / dpR : 0.f;
      float phi = fmaxf(0.f, fminf(2.f*rR, beR));
      qRv = win[3][v] - 0.5f*phi*dpR;
    }
    qL[v] = qLv; qR[v] = qRv;
  }
  qL[5] = win[2][5]; qR[5] = win[3][5];       // turbulence var: 1st-order upwind
  // ---- low-Mach-number adjustment (reduce excessive upwind dissipation, subsonic) ----
  if (lowmach) {
    float cL = sqrtf(fmaxf(GAM*qL[4]/fmaxf(qL[0],1e-9f), 1e-12f));
    float cR = sqrtf(fmaxf(GAM*qR[4]/fmaxf(qR[0],1e-9f), 1e-12f));
    float ML = sqrtf(qL[1]*qL[1]+qL[2]*qL[2]+qL[3]*qL[3]) / cL;
    float MR = sqrtf(qR[1]*qR[1]+qR[2]*qR[2]+qR[3]*qR[3]) / cR;
    float mm = fminf(1.f, fmaxf(ML, MR));
    float a = 1.f - mm*mm;
    #pragma unroll
    for (int v = 0; v < 5; v++) {
      float dmL = win[2][v]-win[1][v], dpL = win[3][v]-win[2][v];
      float dpR = win[4][v]-win[3][v];
      float rL = (fabsf(dmL)>1e-20f) ? dpL/dmL : 0.f;
      float sbL = fmaxf(0.f, fmaxf(fminf(2.f*rL,1.f), fminf(rL,2.f)));   // superbee
      float LsupL = win[2][v] + 0.5f*sbL*dmL;
      float rR = (fabsf(dpR)>1e-20f) ? (win[3][v]-win[2][v])/dpR : 0.f;
      float sbR = fmaxf(0.f, fmaxf(fminf(2.f*rR,1.f), fminf(rR,2.f)));
      float RsupR = win[3][v] - 0.5f*sbR*dpR;
      float qLo = qL[v], qRo = qR[v];
      float dLR = qRo - qLo, dsL = LsupL - qLo;
      if (dLR*dsL > 0.f) qL[v] = qLo + (dLR>0.f?1.f:-1.f)*fminf(a*0.5f*fabsf(dLR), fabsf(dsL));
      float dRL = qLo - qRo, dsR = RsupR - qRo;
      if (dRL*dsR > 0.f) qR[v] = qRo + (dRL>0.f?1.f:-1.f)*fminf(a*0.5f*fabsf(dRL), fabsf(dsR));
    }
  }
  // Monotonicity safety net (final): clip every reconstructed face value to the 3-cell
  // neighborhood so a dispersive high-order overshoot cannot exceed the local data. Applied
  // AFTER the low-Mach adjustment so it is the last word. Inactive in smooth monotone flow
  // (the value already lies between neighbors); it only catches over/undershoots -- notably
  // the wide 5th-order stencil at wall/seam corners on fine grids (else -> blow up). Keeps
  // eMLP-VC's low dissipation while restoring robustness.
  #pragma unroll
  for (int v = 0; v < 5; v++) {
    float loL = fminf(win[1][v], fminf(win[2][v], win[3][v]));
    float hiL = fmaxf(win[1][v], fmaxf(win[2][v], win[3][v]));
    qL[v] = fmaxf(loL, fminf(hiL, qL[v]));
    float loR = fminf(win[2][v], fminf(win[3][v], win[4][v]));
    float hiR = fmaxf(win[2][v], fmaxf(win[3][v], win[4][v]));
    qR[v] = fmaxf(loR, fminf(hiR, qR[v]));
  }
}

// =============================================================== AUSMPW+  (Kim, Kim & Rho, JCP 2001; simplified f_L/R)
// ALE: ugn = grid normal velocity at the face; splitting uses relative velocity,
// energy flux gains ps*ugn (F_E = mdot*H + p*ugn for moving grids).
__device__ inline void ausmpwp(const float L[NV], const float R[NV], const float S[3], float ugn, Thermo th, float F[NV],
                               int lowMach = 0, float mco = 0.f) {
  float area = sqrtf(S[0]*S[0] + S[1]*S[1] + S[2]*S[2]) + 1e-30f;
  float nx = S[0]/area, ny = S[1]/area, nz = S[2]/area;
  float rl = L[0], ul = L[1], vl = L[2], wl = L[3], pl = L[4], nl = fmaxf(L[5], 0.f);
  float rr = R[0], ur = R[1], vr = R[2], wr = R[3], pr = R[4], nr = fmaxf(R[5], 0.f);
  float V2l = ul*ul + vl*vl + wl*wl, V2r = ur*ur + vr*vr + wr*wr;
  float Hl = th_h(rl, pl, th) + 0.5f*V2l, Hr = th_h(rr, pr, th) + 0.5f*V2r;
  float unl = (ul*nx + vl*ny + wl*nz) - ugn, unr = (ur*nx + vr*ny + wr*nz) - ugn;

  float c12;
  if (th.mode == 0) {   // perfect gas: AUSMPW+ critical sound speed from total enthalpy
    float Hn = 0.5f * ((Hl - 0.5f*(V2l - unl*unl)) + (Hr - 0.5f*(V2r - unr*unr)));
    float cs = sqrtf(fmaxf(2.f*GM1/(GAM + 1.f) * Hn, 1e-12f));
    c12 = (0.5f*(unl + unr) >= 0.f) ? cs*cs / fmaxf(fabsf(unl), cs)
                                    : cs*cs / fmaxf(fabsf(unr), cs);
  } else {              // thermally-perfect: mean physical sound speed
    c12 = 0.5f*(sqrtf(th_a2(rl, pl, th)) + sqrtf(th_a2(rr, pr, th)));
  }
  float ml = unl / c12, mr = unr / c12;

  const float alp = 3.f/16.f;
  float Mp, Pp, Mm, Pm;
  if (fabsf(ml) <= 1.f) {
    float a = ml + 1.f;
    Mp = 0.25f*a*a;
    Pp = 0.25f*a*a*(2.f - ml) + alp*ml*(ml*ml - 1.f)*(ml*ml - 1.f);
  } else { Mp = 0.5f*(ml + fabsf(ml)); Pp = (ml > 0.f) ? 1.f : 0.f; }
  if (fabsf(mr) <= 1.f) {
    float a = mr - 1.f;
    Mm = -0.25f*a*a;
    Pm = 0.25f*a*a*(2.f + mr) - alp*mr*(mr*mr - 1.f)*(mr*mr - 1.f);
  } else { Mm = 0.5f*(mr - fabsf(mr)); Pm = (mr < 0.f) ? 1.f : 0.f; }

  float ps = Pp*pl + Pm*pr;
  float t  = fminf(pl/pr, pr/pl);
  float ww2 = 1.f - t*t*t;
  float fL = (ps > 1e-30f) ? (pl/ps - 1.f) : 0.f;
  float fR = (ps > 1e-30f) ? (pr/ps - 1.f) : 0.f;

  float m12 = Mp + Mm, Mpb, Mmb;
  if (m12 >= 0.f) {
    Mpb = Mp + Mm*((1.f - ww2)*(1.f + fR) - fL);
    Mmb = Mm*ww2*(1.f + fR);
  } else {
    Mpb = Mp*ww2*(1.f + fL);
    Mmb = Mm + Mp*((1.f - ww2)*(1.f + fL) - fR);
  }
  float mfl = Mpb*c12*rl, mfr = Mmb*c12*rr;
  // ---- AUSM+-up low-Mach dissipation (Liou, JCP 214, 2006) ----
  // Restores pressure-velocity coupling as M->0 (fixes the near-wall odd-even /
  // checkerboard where AUSMPW+'s convective dissipation ~mdot~u vanishes). Both
  // terms vanish in freestream (dp=0, du=0) and at supersonic (Pp*Pm=0, 1-M^2<0),
  // so freestream preservation and transonic/hypersonic shocks are unaffected.
  if (lowMach) {
    float Mbar2 = 0.5f*(unl*unl + unr*unr)/(c12*c12);
    float Mo = fminf(1.f, sqrtf(fmaxf(Mbar2, mco*mco)));
    float fa = Mo*(2.f - Mo) + 1e-20f;                 // scaling, ->1 at high M
    const float Kp = 0.25f;
    float glm = fmaxf(1.f - Mbar2, 0.f);               // standard AUSM+-up gate (sigma=1)
    float mdotp = -(Kp/fa) * glm * (pr - pl) / c12;    // pressure diffusion (mass flux) -- this
    if (mdotp >= 0.f) mfl += mdotp; else mfr += mdotp; //   term restores p-u coupling (fixes checkerboard)
    // (the AUSM+-up velocity-diffusion pressure term `pu` is omitted: it is active in the
    //  transonic outer flow via Pp*Pm and destabilizes the implicit convergence; the mass-
    //  flux pressure-diffusion above is what cures the near-wall odd-even mode.)
  }
  F[0] = (mfl + mfr) * area;
  F[1] = (mfl*ul + mfr*ur + ps*nx) * area;
  F[2] = (mfl*vl + mfr*vr + ps*ny) * area;
  F[3] = (mfl*wl + mfr*wr + ps*nz) * area;
  F[4] = (mfl*Hl + mfr*Hr + ps*ugn) * area;
  F[5] = (mfl*nl + mfr*nr) * area;
}

// =============================================================== KEP (kinetic-energy-preserving) split flux
// Two-point KGP flux (Kennedy-Gruber / Pirozzoli): products of averages.
__device__ inline void kepPair(const float* a, const float* b, const float n[3],
                               float area, float ugn, Thermo th, float F[NV]) {
  float rb2 = 0.5f*(a[0] + b[0]);
  float ub = 0.5f*(a[1] + b[1]), vb = 0.5f*(a[2] + b[2]), wb = 0.5f*(a[3] + b[3]);
  float pb = 0.5f*(a[4] + b[4]);
  float ha = th_h(a[0], a[4], th), hb = th_h(b[0], b[4], th);
  float kt = 0.5f*(a[1]*b[1] + a[2]*b[2] + a[3]*b[3]);
  float m = rb2 * (ub*n[0] + vb*n[1] + wb*n[2] - ugn) * area;
  F[0] = m;
  F[1] = m*ub + pb*n[0]*area;
  F[2] = m*vb + pb*n[1]*area;
  F[3] = m*wb + pb*n[2]*area;
  F[4] = m*(0.5f*(ha + hb) + kt) + pb*ugn*area;
  F[5] = m*0.5f*(a[5] + b[5]);
}

// 6th-order split-form KEP flux (Pirozzoli 2010 telescoping over the 6-cell window):
// F = sum_l 2*a_l * sum_{m=0}^{l-1} Ftilde(cell i-m, cell i-m+l), a = (45,-9,1)/60.
// win[0..5] = cells f-3..f+2; face between win[2] and win[3].
__device__ inline void kep6(const float win[6][NV], const float S[3], float ugn, Thermo th, float F[NV]) {
  float area = sqrtf(S[0]*S[0] + S[1]*S[1] + S[2]*S[2]) + 1e-30f;
  float n[3] = {S[0]/area, S[1]/area, S[2]/area};
  const float a1 = 2.f*45.f/60.f, a2 = 2.f*(-9.f)/60.f, a3 = 2.f*1.f/60.f;
  const int pl[6][2] = {{2,3}, {1,3}, {2,4}, {0,3}, {1,4}, {2,5}};
  const float cf[6] = {a1, a2, a2, a3, a3, a3};
  float Fp[NV];
  #pragma unroll
  for (int v = 0; v < NV; v++) F[v] = 0.f;
  #pragma unroll
  for (int p = 0; p < 6; p++) {
    kepPair(win[pl[p][0]], win[pl[p][1]], n, area, ugn, th, Fp);
    #pragma unroll
    for (int v = 0; v < NV; v++) F[v] += cf[p] * Fp[v];
  }
}

// =============================================================== face geometry (per direction)
struct FaceGeom { float S[3], C[3], xe[3], xz[3]; };

template<int DIR>
__device__ inline void faceGeom(const Blk& B, const float* x, const float* y, const float* z,
                                int f, int t1, int t2, FaceGeom& g) {
  long a, b, c, d;
  if (DIR == 0) {        // i-face: eta=j(t1), zeta=k(t2)
    a = nidx(B, f, t1, t2); b = nidx(B, f, t1+1, t2); c = nidx(B, f, t1+1, t2+1); d = nidx(B, f, t1, t2+1);
  } else if (DIR == 1) { // j-face: eta=k(t2), zeta=i(t1)
    a = nidx(B, t1, f, t2); b = nidx(B, t1, f, t2+1); c = nidx(B, t1+1, f, t2+1); d = nidx(B, t1+1, f, t2);
  } else {               // k-face: eta=i(t1), zeta=j(t2)
    a = nidx(B, t1, t2, f); b = nidx(B, t1+1, t2, f); c = nidx(B, t1+1, t2+1, f); d = nidx(B, t1, t2+1, f);
  }
  a += B.noff; b += B.noff; c += B.noff; d += B.noff;
  float Ax = x[a], Ay = y[a], Az = z[a], Bx = x[b], By = y[b], Bz = z[b];
  float Cx = x[c], Cy = y[c], Cz = z[c], Dx = x[d], Dy = y[d], Dz = z[d];
  float d1x = Cx-Ax, d1y = Cy-Ay, d1z = Cz-Az, d2x = Dx-Bx, d2y = Dy-By, d2z = Dz-Bz;
  g.S[0] = 0.5f*(d1y*d2z - d1z*d2y);
  g.S[1] = 0.5f*(d1z*d2x - d1x*d2z);
  g.S[2] = 0.5f*(d1x*d2y - d1y*d2x);
  g.C[0] = 0.25f*(Ax+Bx+Cx+Dx); g.C[1] = 0.25f*(Ay+By+Cy+Dy); g.C[2] = 0.25f*(Az+Bz+Cz+Dz);
  g.xe[0] = 0.5f*((Bx+Cx) - (Ax+Dx)); g.xe[1] = 0.5f*((By+Cy) - (Ay+Dy)); g.xe[2] = 0.5f*((Bz+Cz) - (Az+Dz));
  g.xz[0] = 0.5f*((Cx+Dx) - (Ax+Bx)); g.xz[1] = 0.5f*((Cy+Dy) - (Ay+By)); g.xz[2] = 0.5f*((Cz+Dz) - (Az+Bz));
}

// =============================================================== viscous face flux (full metric gradient)
__device__ inline void viscFlux(const float wl[NV], const float wr[NV],
                                const float* __restrict__ w, long o, long ncT,
                                long cL, long cR, long se, long sz,
                                const FaceGeom& g, const float xxi[3],
                                float muinf, float Sc, int turb, float F[NV]) {
  float gxi[5], geta[5], gzeta[5];
  float Tl = GAM*wl[4]/wl[0], Tr = GAM*wr[4]/wr[0];
  gxi[0] = wr[1]-wl[1]; gxi[1] = wr[2]-wl[2]; gxi[2] = wr[3]-wl[3];
  gxi[3] = Tr - Tl; gxi[4] = wr[5]-wl[5];
  #pragma unroll
  for (int v = 0; v < 5; v++) {
    long v1 = (v < 3) ? (v+1)*ncT : ((v == 4) ? 5*ncT : 0);
    float ap, am;
    if (v == 3) {
      ap = GAM*(w[o + 4*ncT + cL+se] / w[o + cL+se] + w[o + 4*ncT + cR+se] / w[o + cR+se]);
      am = GAM*(w[o + 4*ncT + cL-se] / w[o + cL-se] + w[o + 4*ncT + cR-se] / w[o + cR-se]);
    } else {
      ap = w[o + v1 + cL+se] + w[o + v1 + cR+se];
      am = w[o + v1 + cL-se] + w[o + v1 + cR-se];
    }
    geta[v] = 0.25f*(ap - am);
    if (v == 3) {
      ap = GAM*(w[o + 4*ncT + cL+sz] / w[o + cL+sz] + w[o + 4*ncT + cR+sz] / w[o + cR+sz]);
      am = GAM*(w[o + 4*ncT + cL-sz] / w[o + cL-sz] + w[o + 4*ncT + cR-sz] / w[o + cR-sz]);
    } else {
      ap = w[o + v1 + cL+sz] + w[o + v1 + cR+sz];
      am = w[o + v1 + cL-sz] + w[o + v1 + cR-sz];
    }
    gzeta[v] = 0.25f*(ap - am);
  }
  float bxc[3] = { g.xe[1]*g.xz[2]-g.xe[2]*g.xz[1], g.xe[2]*g.xz[0]-g.xe[0]*g.xz[2], g.xe[0]*g.xz[1]-g.xe[1]*g.xz[0] };
  float cxa[3] = { g.xz[1]*xxi[2]-g.xz[2]*xxi[1],   g.xz[2]*xxi[0]-g.xz[0]*xxi[2],   g.xz[0]*xxi[1]-g.xz[1]*xxi[0] };
  float axb[3] = { xxi[1]*g.xe[2]-xxi[2]*g.xe[1],   xxi[2]*g.xe[0]-xxi[0]*g.xe[2],   xxi[0]*g.xe[1]-xxi[1]*g.xe[0] };
  float det = xxi[0]*bxc[0] + xxi[1]*bxc[1] + xxi[2]*bxc[2];
  float di = 1.f / (fabsf(det) > 1e-30f ? det : 1e-30f);
  float gr[5][3];
  #pragma unroll
  for (int v = 0; v < 5; v++) {
    gr[v][0] = (gxi[v]*bxc[0] + geta[v]*cxa[0] + gzeta[v]*axb[0]) * di;
    gr[v][1] = (gxi[v]*bxc[1] + geta[v]*cxa[1] + gzeta[v]*axb[1]) * di;
    gr[v][2] = (gxi[v]*bxc[2] + geta[v]*cxa[2] + gzeta[v]*axb[2]) * di;
  }
  float Tf = 0.5f*(Tl + Tr), rhof = 0.5f*(wl[0] + wr[0]);
  float nutf = fmaxf(0.f, 0.5f*(wl[5] + wr[5]));
  float mul = sutherland(Tf, muinf, Sc), mut = 0.f;
  if (isSAfam(turb)) {
    float chi = rhof*nutf/mul, c3 = chi*chi*chi;
    mut = rhof*nutf * c3 / (c3 + SA_CV1*SA_CV1*SA_CV1);
  } else if (turb == TURB_VREMAN) {
    // Vreman SGS from the face velocity gradient; Delta^2 = |detJ|^(2/3)
    float a2 = 0.f;
    #pragma unroll
    for (int i2 = 0; i2 < 3; i2++)
      #pragma unroll
      for (int m = 0; m < 3; m++) a2 += gr[i2][m]*gr[i2][m];
    if (a2 > 1e-20f) {
      float d2 = cbrtf(det*det);
      float b11 = 0, b22 = 0, b33 = 0, b12 = 0, b13 = 0, b23 = 0;
      #pragma unroll
      for (int m = 0; m < 3; m++) {
        b11 += gr[0][m]*gr[0][m]; b22 += gr[1][m]*gr[1][m]; b33 += gr[2][m]*gr[2][m];
        b12 += gr[0][m]*gr[1][m]; b13 += gr[0][m]*gr[2][m]; b23 += gr[1][m]*gr[2][m];
      }
      float Bb = fmaxf(b11*b22 - b12*b12 + b11*b33 - b13*b13 + b22*b33 - b23*b23, 0.f);
      mut = rhof * VREMAN_C * d2 * sqrtf(Bb / a2);
    }
  }
  float mu = mul + mut;
  float dvg = (2.f/3.f)*(gr[0][0] + gr[1][1] + gr[2][2]);
  float txx = mu*(2.f*gr[0][0] - dvg), tyy = mu*(2.f*gr[1][1] - dvg), tzz = mu*(2.f*gr[2][2] - dvg);
  float txy = mu*(gr[0][1] + gr[1][0]), txz = mu*(gr[0][2] + gr[2][0]), tyz = mu*(gr[1][2] + gr[2][1]);
  float kq = (mul/PRL + mut/PRT) / GM1;
  float uf = 0.5f*(wl[1]+wr[1]), vf = 0.5f*(wl[2]+wr[2]), wf = 0.5f*(wl[3]+wr[3]);
  F[1] -= txx*g.S[0] + txy*g.S[1] + txz*g.S[2];
  F[2] -= txy*g.S[0] + tyy*g.S[1] + tyz*g.S[2];
  F[3] -= txz*g.S[0] + tyz*g.S[1] + tzz*g.S[2];
  F[4] -= (txx*uf + txy*vf + txz*wf + kq*gr[3][0]) * g.S[0]
        + (txy*uf + tyy*vf + tyz*wf + kq*gr[3][1]) * g.S[1]
        + (txz*uf + tyz*vf + tzz*wf + kq*gr[3][2]) * g.S[2];
  if (isSAfam(turb))
    F[5] -= (mul + rhof*nutf) / SA_SIG *
            (gr[4][0]*g.S[0] + gr[4][1]*g.S[1] + gr[4][2]*g.S[2]);
}

// primitive (rho,u,v,w,p,nut) -> conserved (rho, rho u,v,w, rho E, rho nut) for JST dissipation
__device__ inline void prim2consLocal(const float wv[NV], float Q[NV]) {
  Q[0] = wv[0];
  Q[1] = wv[0]*wv[1]; Q[2] = wv[0]*wv[2]; Q[3] = wv[0]*wv[3];
  Q[4] = wv[4]/GM1 + 0.5f*wv[0]*(wv[1]*wv[1] + wv[2]*wv[2] + wv[3]*wv[3]);
  Q[5] = wv[0]*wv[5];
}

// =============================================================== directional flux kernel (line marching)
template<int DIR>
__global__ void __launch_bounds__(128)
fluxKernel(Blk B, const Blk* __restrict__ bb, const float* __restrict__ w, float* __restrict__ r,
           const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
           const float* __restrict__ shk, int order, int lim, float s6, int kep,
           int shockSensor, float shockThr, int viscOn, int turb, float muinf, float Sc, Thermo th,
           float emlpEps, int emlpLM, int lowMachFlux, float mco, float lesD4, int kep2) {
  if (bb) B = bb[blockIdx.z];
  int nm, n1, n2;
  if (DIR == 0) { nm = B.ni; n1 = B.nj; n2 = B.nk; }
  else if (DIR == 1) { nm = B.nj; n1 = B.ni; n2 = B.nk; }
  else { nm = B.nk; n1 = B.ni; n2 = B.nj; }
  int t1 = blockIdx.x * blockDim.x + threadIdx.x;
  int t2 = blockIdx.y * blockDim.y + threadIdx.y;
  if (t1 >= n1 || t2 >= n2) return;

  long o = (long)NV * B.coff, ncT = B.ncT;
  long si = 1, sj = B.nit, sk = (long)B.nit * B.njt;
  long sm, se, sz;
  if (DIR == 0) { sm = si; se = sj; sz = sk; }
  else if (DIR == 1) { sm = sj; se = sk; sz = si; }
  else { sm = sk; se = si; sz = sj; }

  long c0;
  if (DIR == 0) c0 = cidx(B, 0, t1, t2);
  else if (DIR == 1) c0 = cidx(B, t1, 0, t2);
  else c0 = cidx(B, t1, t2, 0);

  float win[6][NV];
  #pragma unroll
  for (int m = 0; m < 5; m++) {
    long c = c0 + (m - 3) * sm;
    #pragma unroll
    for (int v = 0; v < NV; v++) win[m][v] = w[o + v*ncT + c];
  }
  float Fprev[NV];

  for (int f = 0; f <= nm; f++) {
    if (f > 0) {
      #pragma unroll
      for (int m = 0; m < 5; m++)
        #pragma unroll
        for (int v = 0; v < NV; v++) win[m][v] = win[m+1][v];
    }
    {
      long c = c0 + (f + 2) * sm;
      #pragma unroll
      for (int v = 0; v < NV; v++) win[5][v] = w[o + v*ncT + c];
    }

    float qL[NV], qR[NV];
    int emlpRegL = 0, emlpRegR = 0;
    if (lim == 2 && order > 2) {
      // eMLP-VC: self-contained distinguishing + region reconstruction + low-Mach
      reconEMLPVC(win, order, emlpEps, emlpLM, qL, qR, emlpRegL, emlpRegR);
    } else {
    float s6state = kep ? 0.f : s6;   // kep: sigma blends fluxes, not states
    #pragma unroll
    for (int v = 0; v < 5; v++) {
      float st[6] = { win[0][v], win[1][v], win[2][v], win[3][v], win[4][v], win[5][v] };
      reconLR(st, order, s6state, qL[v], qR[v]);
    }
    // turbulence variable: 1st-order upwind (robust across wake/fringe edges)
    qL[5] = win[2][5]; qR[5] = win[3][5];

    // shock sensor: near strong pressure jumps (bow shocks) blend the high-order
    // face states toward 1st order to kill oscillations / negative states.
    // mode 2 gates the pressure jump by the Ducros sensor so vortical/turbulent
    // regions (high curl, low dilatation) keep full high-order accuracy.
    if (shockSensor) {
      float pmn = fminf(fminf(win[1][4], win[2][4]), fminf(win[3][4], win[4][4])) + 1e-20f;
      float dp = fmaxf(fabsf(win[2][4]-win[1][4]),
                       fmaxf(fabsf(win[3][4]-win[2][4]), fabsf(win[4][4]-win[3][4])));
      if (shockSensor == 3 && shk) {
        // fully DIFFERENTIABLE Ducros-gated blend (for a reliable discrete adjoint):
        // smooth tanh threshold + smooth max of the smooth Ducros sensor, no clamp/branch.
        long cL = c0 + (f-1)*sm, cR = c0 + f*sm;
        float jump = 0.5f*(1.f + tanhf(12.f*(dp/pmn - shockThr)));   // smooth 0..1 threshold
        float dl = shk[B.coff + cL], dr = shk[B.coff + cR];
        float duc = 0.5f*(dl + dr + sqrtf((dl-dr)*(dl-dr) + 1e-10f));  // smooth max
        float phi = jump * duc;
        #pragma unroll
        for (int v = 0; v < 5; v++) { qL[v] += phi*(win[2][v]-qL[v]); qR[v] += phi*(win[3][v]-qR[v]); }
      } else {
        float phi = fminf(1.f, fmaxf(0.f, (dp/pmn - shockThr) / fmaxf(1.f - shockThr, 1e-6f)));
        if (shockSensor == 2 && shk) {
          long cL = c0 + (f-1)*sm, cR = c0 + f*sm;
          phi *= fmaxf(shk[B.coff + cL], shk[B.coff + cR]);   // Ducros gate
        }
        if (phi > 0.f) {
          #pragma unroll
          for (int v = 0; v < 5; v++) { qL[v] += phi*(win[2][v]-qL[v]); qR[v] += phi*(win[3][v]-qR[v]); }
        }
      }
    }
    }  // end non-eMLP-VC reconstruction path

    // MLP-type multidimensional limiting: clip face states into the local solution
    // hull (in-line +/-1 and the 4 transverse neighbors of the donor cell).
    // lim==1 (MLP): clip every face.  lim==2 (eMLP-VC): clip ONLY the shock
    // (nonlinear) cells flagged by the distinguishing step; continuous/contact
    // cells keep their high-order/TVD value (vorticity preserved).
    if ((lim == 1 || lim == 2) && order > 2) {
      bool clipL = (lim == 1) || (emlpRegL == 2);
      bool clipR = (lim == 1) || (emlpRegR == 2);
      if (clipL || clipR) {
      long cL = c0 + (f-1)*sm, cR = c0 + f*sm;
      #pragma unroll
      for (int v = 0; v < 5; v++) {
        long ov = o + v*ncT;
        if (clipL) {
        float mn = fminf(win[1][v], fminf(win[2][v], win[3][v]));
        float mx = fmaxf(win[1][v], fmaxf(win[2][v], win[3][v]));
        float e1 = w[ov + cL + se], e2 = w[ov + cL - se];
        float e3 = w[ov + cL + sz], e4 = w[ov + cL - sz];
        mn = fminf(mn, fminf(fminf(e1, e2), fminf(e3, e4)));
        mx = fmaxf(mx, fmaxf(fmaxf(e1, e2), fmaxf(e3, e4)));
        qL[v] = fminf(fmaxf(qL[v], mn), mx);
        }
        if (clipR) {
        float mn = fminf(win[2][v], fminf(win[3][v], win[4][v]));
        float mx = fmaxf(win[2][v], fmaxf(win[3][v], win[4][v]));
        float e1 = w[ov + cR + se], e2 = w[ov + cR - se];
        float e3 = w[ov + cR + sz], e4 = w[ov + cR - sz];
        mn = fminf(mn, fminf(fminf(e1, e2), fminf(e3, e4)));
        mx = fmaxf(mx, fmaxf(fmaxf(e1, e2), fmaxf(e3, e4)));
        qR[v] = fminf(fmaxf(qR[v], mn), mx);
        }
      }
      }
    }
    if (qL[0] <= 0.f || qL[4] <= 0.f) { for (int v = 0; v < NV; v++) qL[v] = win[2][v]; }
    if (qR[0] <= 0.f || qR[4] <= 0.f) { for (int v = 0; v < NV; v++) qR[v] = win[3][v]; }

    FaceGeom g;
    faceGeom<DIR>(B, x, y, z, f, t1, t2, g);

    float ugn = 0.f;
    if (B.moving) {
      float ug[3];
      gridVel(B, g.C, ug);
      float area = sqrtf(g.S[0]*g.S[0] + g.S[1]*g.S[1] + g.S[2]*g.S[2]) + 1e-30f;
      ugn = (ug[0]*g.S[0] + ug[1]*g.S[1] + ug[2]*g.S[2]) / area;
    }

    float F[NV];
    ausmpwp(qL, qR, g.S, ugn, th, F, lowMachFlux, mco);
    if (kep && s6 > 0.f) {
      float Fk[NV];
      if (kep2) {   // 2nd-order two-point KEP (single face metric -> KE-preserving on curvilinear grids)
        float area = sqrtf(g.S[0]*g.S[0] + g.S[1]*g.S[1] + g.S[2]*g.S[2]) + 1e-30f;
        float n[3] = { g.S[0]/area, g.S[1]/area, g.S[2]/area };
        kepPair(win[2], win[3], n, area, ugn, th, Fk);
      } else kep6(win, g.S, ugn, th, Fk);
      #pragma unroll
      for (int v = 0; v < NV; v++) F[v] += s6 * (Fk[v] - F[v]);
    }
    if (lesD4 > 0.f) {
      // JST 4th-difference scalar dissipation on conserved variables: scale-selective
      // (transfer function ~ (kΔ)^4 -> damps the 2Δ grid mode, negligible on resolved
      // scales). Makes the KE-preserving central flux stable for LES without smearing
      // the turbulence. d = +eps4*λ*(Q_{f+1}-3Q_f+3Q_{f-1}-Q_{f-2}); dQ/dt gets -eps4 λ Δ⁴Q.
      float area = sqrtf(g.S[0]*g.S[0] + g.S[1]*g.S[1] + g.S[2]*g.S[2]) + 1e-30f;
      float rf = 0.5f*(win[2][0]+win[3][0]), pf = 0.5f*(win[2][4]+win[3][4]);
      float uns = 0.5f*((win[2][1]+win[3][1])*g.S[0] + (win[2][2]+win[3][2])*g.S[1]
                      + (win[2][3]+win[3][3])*g.S[2]) - ugn*area;
      float lam = fabsf(uns) + sqrtf(GAM*pf/fmaxf(rf,1e-8f))*area;      // spectral radius
      float Q1[NV],Q2[NV],Q3[NV],Q4[NV];
      prim2consLocal(win[1],Q1); prim2consLocal(win[2],Q2);
      prim2consLocal(win[3],Q3); prim2consLocal(win[4],Q4);
      #pragma unroll
      for (int v = 0; v < NV; v++) F[v] += lesD4 * lam * (Q4[v] - 3.f*Q3[v] + 3.f*Q2[v] - Q1[v]);
    }

    if (viscOn) {
      // Marching-direction cell-to-cell vector xxi (the wall-normal Jacobian column).
      // Compute it from LOCAL node differences, NOT as a difference of absolute cell
      // centers (cc - ccPrev). At thin/degenerate cells (e.g. O-O tip folds) the cell
      // half-thickness (~1e-7) is far below the FP32 resolution of the absolute
      // coordinate magnitude (~1), so cc-g.C catastrophically cancels -> xxi collapses,
      // det = xxi.(xe x xz) -> 0, di = 1/det blows up and the viscous stress explodes.
      // node(mhi)-node(mlo) subtracts NEARBY coordinates, so no cancellation. This is
      // mathematically identical to cc-ccPrev on well-shaped cells (bit-clean regression).
      int mlo, mhi; float fac;
      if (f == 0)       { mlo = 0;      mhi = 1;     fac = 0.25f;  }
      else if (f == nm) { mlo = nm - 1; mhi = nm;    fac = 0.25f;  }
      else              { mlo = f - 1;  mhi = f + 1; fac = 0.125f; }
      float ex = 0.f, ey = 0.f, ez = 0.f;
      #pragma unroll
      for (int p = 0; p < 2; p++)
        #pragma unroll
        for (int q = 0; q < 2; q++) {
          long nlo, nhi;
          if (DIR == 0)      { nlo = nidx(B, mlo, t1+p, t2+q); nhi = nidx(B, mhi, t1+p, t2+q); }
          else if (DIR == 1) { nlo = nidx(B, t1+p, mlo, t2+q); nhi = nidx(B, t1+p, mhi, t2+q); }
          else               { nlo = nidx(B, t1+p, t2+q, mlo); nhi = nidx(B, t1+p, t2+q, mhi); }
          nlo += B.noff; nhi += B.noff;
          ex += x[nhi]-x[nlo]; ey += y[nhi]-y[nlo]; ez += z[nhi]-z[nlo];
        }
      float xxi[3] = { fac*ex, fac*ey, fac*ez };
      long cL = c0 + (f-1)*sm, cR = c0 + f*sm;
      viscFlux(win[2], win[3], w, o, ncT, cL, cR, se, sz, g, xxi, muinf, Sc, turb, F);
    }

    if (f > 0) {
      long cm = c0 + (f-1) * sm;
      #pragma unroll
      for (int v = 0; v < NV; v++) r[o + v*ncT + cm] += F[v] - Fprev[v];
    }
    #pragma unroll
    for (int v = 0; v < NV; v++) Fprev[v] = F[v];
  }
}

// =============================================================== SA-noft2 / DDES source (Green-Gauss cell gradients)
__global__ void saSourceKernel(Blk B, const Blk* __restrict__ bb, const float* __restrict__ w, float* __restrict__ r,
                               const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                               const float* __restrict__ vol, const float* __restrict__ wd,
                               float* __restrict__ dsa, const char* __restrict__ ib,
                               const float* __restrict__ beta,
                               float muinf, float Sc, int desMode, float cdes, float bcmRetc) {
  if (bb) B = bb[blockIdx.y];
  long o = (long)NV * B.coff;
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = cidx(B, i, j, k);
    if (ib[B.coff + c] != IB_ACTIVE) { dsa[B.coff + c] = 0.f; continue; }
    long si = 1, sj = B.nit, sk = (long)B.nit * B.njt;
    float V = vol[B.coff + c];
    float gu[3] = {0,0,0}, gv[3] = {0,0,0}, gw[3] = {0,0,0}, gn[3] = {0,0,0};
    float S[3], C[3], Cm[3];
    float hmax = 0.f, hmin = 1e30f;   // max / min cell edge (min ~ wall-normal step near walls, for IDDES)
    for (int d = 0; d < 3; d++) {
      long st = (d == 0) ? si : (d == 1) ? sj : sk;
      for (int pm = 0; pm < 2; pm++) {
        if (d == 0) faceI(B, x, y, z, i + pm, j, k, S, C);
        else if (d == 1) faceJ(B, x, y, z, i, j + pm, k, S, C);
        else faceK(B, x, y, z, i, j, k + pm, S, C);
        if (pm == 0) { Cm[0] = C[0]; Cm[1] = C[1]; Cm[2] = C[2]; }
        else {
          float hx2 = C[0]-Cm[0], hy2 = C[1]-Cm[1], hz2 = C[2]-Cm[2];
          float hlen = sqrtf(hx2*hx2 + hy2*hy2 + hz2*hz2);
          hmax = fmaxf(hmax, hlen); hmin = fminf(hmin, hlen);
        }
        float sgn = pm ? 1.f : -1.f;
        long cn = c + (pm ? st : -st);
        float fu = 0.5f*(w[o + B.ncT + c] + w[o + B.ncT + cn]);
        float fv = 0.5f*(w[o + 2*B.ncT + c] + w[o + 2*B.ncT + cn]);
        float fw2 = 0.5f*(w[o + 3*B.ncT + c] + w[o + 3*B.ncT + cn]);
        float fn = 0.5f*(w[o + 5*B.ncT + c] + w[o + 5*B.ncT + cn]);
        for (int m = 0; m < 3; m++) {
          gu[m] += sgn * fu * S[m]; gv[m] += sgn * fv * S[m];
          gw[m] += sgn * fw2 * S[m]; gn[m] += sgn * fn * S[m];
        }
      }
    }
    float Vi = 1.f / fmaxf(V, 1e-30f);
    for (int m = 0; m < 3; m++) { gu[m] *= Vi; gv[m] *= Vi; gw[m] *= Vi; gn[m] *= Vi; }

    float wx = gw[1] - gv[2], wy = gu[2] - gw[0], wz = gv[0] - gu[1];
    float Om = sqrtf(wx*wx + wy*wy + wz*wz);

    float rho = w[o + c], p = w[o + 4*B.ncT + c];
    float nut = fmaxf(w[o + 5*B.ncT + c], 0.f);
    float d = fmaxf(wd[B.coff + c], 1e-10f);
    float T = GAM * p / rho;
    float mul = sutherland(T, muinf, Sc);
    float chi = rho * nut / mul, c3 = chi*chi*chi;
    float fv1 = c3 / (c3 + SA_CV1*SA_CV1*SA_CV1);
    float fv2 = 1.f - chi / (1.f + chi*fv1);

    // ---- DES branch: replace the wall distance d by a hybrid RANS/LES length scale ----
    if (desMode) {
      float g2 = gu[0]*gu[0]+gu[1]*gu[1]+gu[2]*gu[2] + gv[0]*gv[0]+gv[1]*gv[1]+gv[2]*gv[2]
               + gw[0]*gw[0]+gw[1]*gw[1]+gw[2]*gw[2];       // |grad U|^2 = U_{i,j} U_{i,j}
      float gm = fmaxf(sqrtf(g2), 1e-10f);
      float dw = d, kd2w = SA_KAP*SA_KAP*dw*dw;
      if (desMode == 1) {   // DDES (Spalart 2006): d~ = d - fd*max(0, d - Cdes*Delta)
        float rd = (mul/rho + nut*fv1) / (gm * kd2w);
        float td = 8.f * fminf(rd, 10.f);
        float fd = 1.f - tanhf(td*td*td);
        d = fmaxf(dw - fd * fmaxf(0.f, dw - cdes * hmax), 1e-10f);
      } else {              // IDDES (Shur, Spalart, Strelets & Travin 2008): DDES + WMLES branch
        // subgrid length scale Delta = min( max(Cw*dw, Cw*hmax, hwn), hmax ), hwn ~ hmin
        float Del = fminf(fmaxf(fmaxf(IDDES_CW*dw, IDDES_CW*hmax), hmin), hmax);
        float alpha = 0.25f - dw / hmax;
        float ea = expf(-9.f*alpha*alpha);
        float rdt = nut*fv1 / (gm * kd2w);            // turbulent shielding (eddy viscosity only)
        float rdl = (mul/rho) / (gm * kd2w);          // molecular (viscous sublayer sensor)
        float tdt = 8.f * fminf(rdt, 10.f);
        float fdt = 1.f - tanhf(tdt*tdt*tdt);
        float fB  = fminf(2.f*ea, 1.f);
        float fdtil = fmaxf(1.f - fdt, fB);           // f~d: blends DDES shield with near-wall fB
        // elevating function fe restores RANS log-layer stresses in the WMLES branch
        float fe1 = (alpha >= 0.f) ? 2.f*expf(-11.09f*alpha*alpha) : 2.f*ea;
        float ct2r = IDDES_CT*IDDES_CT*rdt, cl2r = IDDES_CL*IDDES_CL*rdl;
        float ft = tanhf(ct2r*ct2r*ct2r);
        float fl = tanhf(powf(cl2r, 10.f));
        float fe2 = 1.f - fmaxf(ft, fl);
        float fe  = fmaxf(fe1 - 1.f, 0.f) * fe2;
        // low-Reynolds Psi correction (noft2 -> ft2 = 0): Psi^2 = [1 - cb1/(cw1 kap^2 fw*) fv2]/fv1
        float psi2 = (1.f - SA_CB1/(SA_CW1*SA_KAP*SA_KAP*IDDES_FWSTAR)*fv2) / fmaxf(fv1, 1e-10f);
        float psi  = sqrtf(fminf(fmaxf(psi2, 0.f), 100.f));
        float lLES = cdes * psi * Del;
        d = fmaxf(fdtil*(1.f + fe)*dw + (1.f - fdtil)*lLES, 1e-10f);
      }
    }

    float kd2 = SA_KAP*SA_KAP*d*d;
    float Stil = Om + nut / kd2 * fv2;
    Stil = fmaxf(Stil, 0.3f * Om);
    float rr = fminf(nut / fmaxf(Stil * kd2, 1e-30f), 10.f);
    float r6 = rr*rr*rr; r6 *= r6;
    float gg = rr + SA_CW2 * (r6*rr - rr);
    // overflow-safe fw (g^6 exceeds FP32 max when r is clipped at 10)
    const float cw36 = SA_CW3*SA_CW3*SA_CW3*SA_CW3*SA_CW3*SA_CW3;
    float tg = SA_CW3 / fmaxf(gg, 1e-20f);
    float t6 = tg*tg*tg; t6 *= t6;
    float fw = powf((1.f + cw36) / (1.f + t6), 1.f/6.f);

    // SA-BCM (Cakmakcioglu-Bas-Kaynak) algebraic transition intermittency: gates the
    // production so the BL stays laminar until Re_theta exceeds the critical value, then
    // transitions to turbulent.  gamma_BC = 1 - exp(-sqrt(t1) - sqrt(t2)).
    float gammaBC = 1.f;
    if (bcmRetc > 0.f) {
      float Rev  = rho * d * d * Om / fmaxf(mul, 1e-30f);   // vorticity Reynolds number
      float Reth = Rev / 2.193f;
      float mutmu = chi * fv1;                              // mu_t / mu
      // DIFFERENTIABLE form of the BCM intermittency: the raw model uses
      // sqrt(max(Re_theta-Re_theta_c,0)) and sqrt(mu_t/mu), both of which have an
      // INFINITE slope at their zero (transition onset, and the wall where mu_t->0) --
      // that non-differentiability corrupts the discrete adjoint. Replace max(.,0) by a
      // smooth max and sqrt(.) by sqrt(.+eps^2) so gamma_BC is C-infinity.
      float dR   = Reth - bcmRetc;
      float smR  = 0.5f*(dR + sqrtf(dR*dR + 1.f));          // smooth max(dR,0), delta=1 Re-unit
      float t1 = smR / (0.002f * bcmRetc);                 // chi1 = 0.002
      float t2 = 50.0f * mutmu;                            // SU2: term2^2 = chi2*(nu_t/nu), chi2=50
      const float eps2 = 1e-6f;                            // bounds d(sqrt)/dt, floor ~2e-3
      gammaBC = 1.f - expf(-sqrtf(t1 + eps2) - sqrtf(t2 + eps2));
    }
    // field-inversion correction: beta(x) multiplies the (intermittency-gated) SA production
    float bta = beta ? beta[B.coff + c] : 1.f;
    float prod = gammaBC * bta * SA_CB1 * Stil * rho * nut;
    float dest = SA_CW1 * fw * rho * (nut/d) * (nut/d);
    float dif2 = SA_CB2 / SA_SIG * rho * (gn[0]*gn[0] + gn[1]*gn[1] + gn[2]*gn[2]);
    r[o + 5*B.ncT + c] -= (prod - dest + dif2) * V;
    dsa[B.coff + c] = V * 2.f * SA_CW1 * fw * nut / (d*d);
  }
}

// =============================================================== cell mu_t field (for time step / implicit spectral radii)
__global__ void mutKernel(Blk B, const Blk* __restrict__ bb, const float* __restrict__ w, float* __restrict__ mut,
                          const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                          const float* __restrict__ vol, const char* __restrict__ ib,
                          int turb, float muinf, float Sc) {
  if (bb) B = bb[blockIdx.y];
  long o = (long)NV * B.coff;
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = cidx(B, i, j, k);
    if (ib[B.coff + c] != IB_ACTIVE) { mut[B.coff + c] = 0.f; continue; }
    float rho = w[o + c], p = w[o + 4*B.ncT + c];
    float m = 0.f;
    if (isSAfam(turb)) {
      float nut = fmaxf(w[o + 5*B.ncT + c], 0.f);
      float mul = sutherland(GAM*p/rho, muinf, Sc);
      float chi = rho*nut/mul, c3 = chi*chi*chi;
      m = rho*nut*c3/(c3 + SA_CV1*SA_CV1*SA_CV1);
    } else if (turb == TURB_VREMAN) {
      long si = 1, sj = B.nit, sk = (long)B.nit * B.njt;
      float V = fmaxf(vol[B.coff + c], 1e-30f);
      float g3[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
      float S[3], C[3];
      for (int d = 0; d < 3; d++) {
        long st = (d == 0) ? si : (d == 1) ? sj : sk;
        for (int pm = 0; pm < 2; pm++) {
          if (d == 0) faceI(B, x, y, z, i + pm, j, k, S, C);
          else if (d == 1) faceJ(B, x, y, z, i, j + pm, k, S, C);
          else faceK(B, x, y, z, i, j, k + pm, S, C);
          float sgn = pm ? 1.f : -1.f;
          long cn = c + (pm ? st : -st);
          for (int v = 0; v < 3; v++) {
            float fq = 0.5f*(w[o + (v+1)*B.ncT + c] + w[o + (v+1)*B.ncT + cn]);
            for (int mm = 0; mm < 3; mm++) g3[v][mm] += sgn * fq * S[mm];
          }
        }
      }
      float a2 = 0.f;
      for (int v = 0; v < 3; v++) for (int mm = 0; mm < 3; mm++) { g3[v][mm] /= V; a2 += g3[v][mm]*g3[v][mm]; }
      if (a2 > 1e-20f) {
        float d2 = cbrtf(V*V);
        float b11 = 0, b22 = 0, b33 = 0, b12 = 0, b13 = 0, b23 = 0;
        for (int mm = 0; mm < 3; mm++) {
          b11 += g3[0][mm]*g3[0][mm]; b22 += g3[1][mm]*g3[1][mm]; b33 += g3[2][mm]*g3[2][mm];
          b12 += g3[0][mm]*g3[1][mm]; b13 += g3[0][mm]*g3[2][mm]; b23 += g3[1][mm]*g3[2][mm];
        }
        float Bb = fmaxf(b11*b22 - b12*b12 + b11*b33 - b13*b13 + b22*b33 - b23*b23, 0.f);
        m = rho * VREMAN_C * d2 * sqrtf(Bb / a2);
      }
    }
    mut[B.coff + c] = m;
  }
}

void computeMut(Sim& s) {
  if (!s.cfg.viscous) return;
  float Sc = 110.4f / s.cfg.tinf;
  int ns = s.staticBlks();
  for (int b = 0; b < ns; b++) {
    const Blk& B = s.blk[b];
    CUCHK(cudaSetDevice(B.dev));
    DevMem& D = s.dev[B.dev];
    long n = (long)B.ni * B.nj * B.nk;
    int nb = (int)std::min((n + 255) / 256, (long)65535);
    mutKernel<<<nb, 256>>>(B, nullptr, D.w, D.mut, D.x, D.y, D.z, D.vol, D.ib, s.cfg.turb, s.muinf, Sc);
  }
  int nbr = s.brickBlks();
  if (nbr) {
    const Blk& B = s.blk[ns];
    DevMem& D = s.dev[0];
    long n = (long)B.ni * B.nj * B.nk;
    dim3 g((unsigned)std::min((n + 255) / 256, (long)65535), nbr);
    mutKernel<<<g, 256>>>(B, s.amr.dBricks, D.w, D.mut, D.x, D.y, D.z, D.vol, D.ib, s.cfg.turb, s.muinf, Sc);
  }
}

// =============================================================== constant streamwise body force
// Drives periodic channel flow (constant mean pressure gradient f_x = tau_w/delta).
// Adds f_x to x-momentum and f_x*u to energy (residual sign: r -= source*V, as in saSource).
__global__ void bodyForceKernel(Blk B, const Blk* __restrict__ bb, const float* __restrict__ w,
                                float* __restrict__ r, const float* __restrict__ vol,
                                const char* __restrict__ ib, float fx) {
  if (bb) B = bb[blockIdx.y];
  long o = (long)NV * B.coff;
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = cidx(B, i, j, k);
    if (ib[B.coff + c] != IB_ACTIVE) continue;
    float V = vol[B.coff + c];
    float u = w[o + B.ncT + c];
    r[o + B.ncT + c] -= fx * V;        // x-momentum
    r[o + 4*B.ncT + c] -= fx * u * V;  // energy (work by the body force)
  }
}

// =============================================================== RHS driver
void computeShockSensor(Sim& s);

void computeRHS(Sim& s) {
  const Cfg& c = s.cfg;
  float Sc = 110.4f / c.tinf;
  // SA-BCM critical momentum-thickness Reynolds number from the freestream turbulence intensity
  float bcmRetc = c.saBCM ? 803.73f * powf(c.tuInf + 0.6067f, -1.027f) : -1.f;
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    CUCHK(cudaMemset(s.dev[d].r, 0, (long)NV * s.dev[d].totC * 4));
  }
  computeShockSensor(s);
  dim3 tb(32, 4);
  int ns = s.staticBlks();
  for (int b = 0; b < ns; b++) {
    const Blk& B = s.blk[b];
    CUCHK(cudaSetDevice(B.dev));
    DevMem& D = s.dev[B.dev];
    dim3 g0((B.nj + 31)/32, (B.nk + 3)/4);
    dim3 g1((B.ni + 31)/32, (B.nk + 3)/4);
    dim3 g2((B.ni + 31)/32, (B.nj + 3)/4);
    fluxKernel<0><<<g0, tb>>>(B, nullptr, D.w, D.r, D.x, D.y, D.z, D.shk, c.order, c.limiter, c.central6, c.kep, c.shockSensor, c.shockThr, c.viscous, c.turb, s.muinf, Sc, s.thermo, c.emlpvcEps, c.emlpvcLM, c.lowMachFlux, c.mach, c.lesD4, c.kep2);
    fluxKernel<1><<<g1, tb>>>(B, nullptr, D.w, D.r, D.x, D.y, D.z, D.shk, c.order, c.limiter, c.central6, c.kep, c.shockSensor, c.shockThr, c.viscous, c.turb, s.muinf, Sc, s.thermo, c.emlpvcEps, c.emlpvcLM, c.lowMachFlux, c.mach, c.lesD4, c.kep2);
    fluxKernel<2><<<g2, tb>>>(B, nullptr, D.w, D.r, D.x, D.y, D.z, D.shk, c.order, c.limiter, c.central6, c.kep, c.shockSensor, c.shockThr, c.viscous, c.turb, s.muinf, Sc, s.thermo, c.emlpvcEps, c.emlpvcLM, c.lowMachFlux, c.mach, c.lesD4, c.kep2);
    if (c.viscous && (isSAfam(c.turb))) {
      long n = (long)B.ni * B.nj * B.nk;
      int nb = (int)std::min((n + 255) / 256, (long)65535);
      saSourceKernel<<<nb, 256>>>(B, nullptr, D.w, D.r, D.x, D.y, D.z, D.vol, D.wd, D.dsa, D.ib, D.beta,
                                  s.muinf, Sc, DES_MODE(c.turb), c.cdes, bcmRetc);
    }
    if (c.bodyForce != 0.f) {
      long n = (long)B.ni * B.nj * B.nk;
      int nb = (int)std::min((n + 255) / 256, (long)65535);
      bodyForceKernel<<<nb, 256>>>(B, nullptr, D.w, D.r, D.vol, D.ib, c.bodyForce);
    }
  }
  int nbr = s.brickBlks();
  if (nbr) {
    const Blk& B = s.blk[ns];
    DevMem& D = s.dev[0];
    dim3 gb((B.nj + 31)/32, (B.nk + 3)/4, nbr);
    fluxKernel<0><<<gb, tb>>>(B, s.amr.dBricks, D.w, D.r, D.x, D.y, D.z, D.shk, c.order, c.limiter, c.central6, c.kep, c.shockSensor, c.shockThr, c.viscous, c.turb, s.muinf, Sc, s.thermo, c.emlpvcEps, c.emlpvcLM, c.lowMachFlux, c.mach, c.lesD4, c.kep2);
    fluxKernel<1><<<gb, tb>>>(B, s.amr.dBricks, D.w, D.r, D.x, D.y, D.z, D.shk, c.order, c.limiter, c.central6, c.kep, c.shockSensor, c.shockThr, c.viscous, c.turb, s.muinf, Sc, s.thermo, c.emlpvcEps, c.emlpvcLM, c.lowMachFlux, c.mach, c.lesD4, c.kep2);
    fluxKernel<2><<<gb, tb>>>(B, s.amr.dBricks, D.w, D.r, D.x, D.y, D.z, D.shk, c.order, c.limiter, c.central6, c.kep, c.shockSensor, c.shockThr, c.viscous, c.turb, s.muinf, Sc, s.thermo, c.emlpvcEps, c.emlpvcLM, c.lowMachFlux, c.mach, c.lesD4, c.kep2);
    if (c.viscous && (isSAfam(c.turb))) {
      long n = (long)B.ni * B.nj * B.nk;
      dim3 g((unsigned)std::min((n + 255) / 256, (long)65535), nbr);
      saSourceKernel<<<g, 256>>>(B, s.amr.dBricks, D.w, D.r, D.x, D.y, D.z, D.vol, D.wd, D.dsa, D.ib, D.beta,
                                 s.muinf, Sc, DES_MODE(c.turb), c.cdes, bcmRetc);
    }
    if (c.bodyForce != 0.f) {
      long n = (long)B.ni * B.nj * B.nk;
      dim3 g((unsigned)std::min((n + 255) / 256, (long)65535), nbr);
      bodyForceKernel<<<g, 256>>>(B, s.amr.dBricks, D.w, D.r, D.vol, D.ib, c.bodyForce);
    }
  }
  if (s.part.src) addPartSource(s);   // two-way particle reaction force/heat -> gas RHS
}

// =============================================================== vorticity + Q-criterion (post/output)
// Green-Gauss cell velocity gradients (same stencil as saSourceKernel), then
//   vorticity magnitude |omega| and Q = 1/2(|Omega|^2 - |S|^2) (2nd velocity-gradient invariant).
__global__ void vortQKernel(Blk B, const float* __restrict__ w,
                            const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                            const float* __restrict__ vol, float* __restrict__ vort, float* __restrict__ qc) {
  long o = (long)NV * B.coff;
  long n = (long)B.ni * B.nj * B.nk;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    int i = t % B.ni, j = (t / B.ni) % B.nj, k = t / ((long)B.ni * B.nj);
    long c = cidx(B, i, j, k);
    long si = 1, sj = B.nit, sk = (long)B.nit * B.njt;
    float V = vol[B.coff + c];
    float gu[3] = {0,0,0}, gv[3] = {0,0,0}, gw[3] = {0,0,0};
    float S[3], C[3];
    for (int d = 0; d < 3; d++) {
      long st = (d == 0) ? si : (d == 1) ? sj : sk;
      for (int pm = 0; pm < 2; pm++) {
        if (d == 0) faceI(B, x, y, z, i + pm, j, k, S, C);
        else if (d == 1) faceJ(B, x, y, z, i, j + pm, k, S, C);
        else faceK(B, x, y, z, i, j, k + pm, S, C);
        float sgn = pm ? 1.f : -1.f;
        long cn = c + (pm ? st : -st);
        float fu = 0.5f*(w[o + B.ncT + c]   + w[o + B.ncT + cn]);
        float fv = 0.5f*(w[o + 2*B.ncT + c] + w[o + 2*B.ncT + cn]);
        float fw = 0.5f*(w[o + 3*B.ncT + c] + w[o + 3*B.ncT + cn]);
        for (int m = 0; m < 3; m++) { gu[m] += sgn*fu*S[m]; gv[m] += sgn*fv*S[m]; gw[m] += sgn*fw*S[m]; }
      }
    }
    float Vi = 1.f / fmaxf(V, 1e-30f);
    for (int m = 0; m < 3; m++) { gu[m] *= Vi; gv[m] *= Vi; gw[m] *= Vi; }
    float wx = gw[1] - gv[2], wy = gu[2] - gw[0], wz = gv[0] - gu[1];
    vort[B.coff + c] = sqrtf(wx*wx + wy*wy + wz*wz);
    float J[3][3] = {{gu[0],gu[1],gu[2]}, {gv[0],gv[1],gv[2]}, {gw[0],gw[1],gw[2]}};
    float Sn = 0.f, On = 0.f;
    for (int a = 0; a < 3; a++) for (int bcol = 0; bcol < 3; bcol++) {
      float sy = 0.5f*(J[a][bcol] + J[bcol][a]);
      float om = 0.5f*(J[a][bcol] - J[bcol][a]);
      Sn += sy*sy; On += om*om;
    }
    qc[B.coff + c] = 0.5f*(On - Sn);
  }
}

// host driver: fills host arrays (layout matches wd/iblank: devCellBase[d] + B.coff + cell)
void computeVortQ(Sim& s, std::vector<float>& vort, std::vector<float>& qcrit) {
  vort.assign(s.totC, 0.f); qcrit.assign(s.totC, 0.f);
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    DevMem& D = s.dev[d];
    float *dv, *dq;
    CUCHK(cudaMalloc(&dv, D.totC * 4)); CUCHK(cudaMalloc(&dq, D.totC * 4));
    CUCHK(cudaMemset(dv, 0, D.totC * 4)); CUCHK(cudaMemset(dq, 0, D.totC * 4));
    for (auto& B : s.blk) {
      if (B.dev != d) continue;
      long n = (long)B.ni * B.nj * B.nk;
      int nb = (int)std::min((n + 255) / 256, (long)65535);
      vortQKernel<<<nb, 256>>>(B, D.w, D.x, D.y, D.z, D.vol, dv, dq);
    }
    CUCHK(cudaMemcpy(vort.data() + s.devCellBase[d], dv, D.totC * 4, cudaMemcpyDeviceToHost));
    CUCHK(cudaMemcpy(qcrit.data() + s.devCellBase[d], dq, D.totC * 4, cudaMemcpyDeviceToHost));
    CUCHK(cudaFree(dv)); CUCHK(cudaFree(dq));
  }
}

// isolated SA source residual: r = -(SA source) on eq 5, zero elsewhere. Single block.
// Used to finite-difference the SA-source term alone for the hand-coded reverse-mode check.
void computeSAResidual(Sim& s) {
  float Sc = 110.4f / s.cfg.tinf;
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    CUCHK(cudaMemset(s.dev[d].r, 0, (long)NV * s.dev[d].totC * 4));
  }
  int ns = s.staticBlks();
  for (int b = 0; b < ns; b++) {
    const Blk& B = s.blk[b];
    CUCHK(cudaSetDevice(B.dev));
    DevMem& D = s.dev[B.dev];
    long n = (long)B.ni * B.nj * B.nk;
    int nb = (int)std::min((n + 255) / 256, (long)65535);
    float bcmRetc = s.cfg.saBCM ? 803.73f * powf(s.cfg.tuInf + 0.6067f, -1.027f) : -1.f;
    saSourceKernel<<<nb, 256>>>(B, nullptr, D.w, D.r, D.x, D.y, D.z, D.vol, D.wd, D.dsa, D.ib, D.beta,
                                s.muinf, Sc, 0, s.cfg.cdes, bcmRetc);
  }
}

// =============================================================== convective residual (inviscid, no SA)
// isolated for finite-differencing the convective term in the hand-coded reverse-mode check.
void computeConvResidual(Sim& s) {
  const Cfg& c = s.cfg;
  for (int d = 0; d < s.ndev; d++) { CUCHK(cudaSetDevice(d));
    CUCHK(cudaMemset(s.dev[d].r, 0, (long)NV * s.dev[d].totC * 4)); }
  dim3 tb(32, 4);
  int ns = s.staticBlks();
  for (int b = 0; b < ns; b++) {
    const Blk& B = s.blk[b]; CUCHK(cudaSetDevice(B.dev)); DevMem& D = s.dev[B.dev];
    dim3 g0((B.nj+31)/32,(B.nk+3)/4), g1((B.ni+31)/32,(B.nk+3)/4), g2((B.ni+31)/32,(B.nj+3)/4);
    fluxKernel<0><<<g0,tb>>>(B,nullptr,D.w,D.r,D.x,D.y,D.z,D.shk,c.order,0,0.f,0,0,c.shockThr,0,0,s.muinf,110.4f/c.tinf,s.thermo,0.01f,0,0,0.f,0.f,0);
    fluxKernel<1><<<g1,tb>>>(B,nullptr,D.w,D.r,D.x,D.y,D.z,D.shk,c.order,0,0.f,0,0,c.shockThr,0,0,s.muinf,110.4f/c.tinf,s.thermo,0.01f,0,0,0.f,0.f,0);
    fluxKernel<2><<<g2,tb>>>(B,nullptr,D.w,D.r,D.x,D.y,D.z,D.shk,c.order,0,0.f,0,0,c.shockThr,0,0,s.muinf,110.4f/c.tinf,s.thermo,0.01f,0,0,0.f,0.f,0);
  }
}

// =============================================================== convective flux reverse-mode adjoint
// (dR_conv/dQ)^T x  contribution into W-bar.  Structure is exact hand-coded reverse:
//   * flux-difference accumulation transpose: face flux F_f feeds cell(f-1) with +1 and
//     cell(f) with -1, so the face-flux adjoint seed is  Fbar = x[cell f-1] - x[cell f];
//   * AUSMPW+ elementary Jacobian by local central FD over the 12 face inputs (qL,qR)
//     -- pure-analytic differentiation of AUSMPW+'s branches is huge/brittle; a local
//     numerical linearization of the well-scaled O(1) flux function is exact to ~1e-6;
//   * MUSCL/upwind reconstruction transpose (linear, analytic weights) scatters qL/qR-bar
//     back onto the stencil cells' W-bar (atomicAdd across the 3 sweep directions).
template<int DIR>
__global__ void convJTxK(Blk B, const float* __restrict__ w, const float* __restrict__ x,
    const float* __restrict__ xg, const float* __restrict__ yg, const float* __restrict__ zg,
    int order, Thermo th, float* __restrict__ wbar) {
  int nm,n1,n2;
  if(DIR==0){nm=B.ni;n1=B.nj;n2=B.nk;} else if(DIR==1){nm=B.nj;n1=B.ni;n2=B.nk;} else {nm=B.nk;n1=B.ni;n2=B.nj;}
  int t1=blockIdx.x*blockDim.x+threadIdx.x, t2=blockIdx.y*blockDim.y+threadIdx.y;
  if(t1>=n1||t2>=n2) return;
  long o=(long)NV*B.coff, ncT=B.ncT;
  long si=1,sj=B.nit,sk=(long)B.nit*B.njt, sm=(DIR==0)?si:(DIR==1)?sj:sk;
  long c0; if(DIR==0)c0=cidx(B,0,t1,t2); else if(DIR==1)c0=cidx(B,t1,0,t2); else c0=cidx(B,t1,t2,0);
  // reconstruction transpose weights per window index (0..5), for qL and qR
  float cLw[6]={0,0,0,0,0,0}, cRw[6]={0,0,0,0,0,0};
  if(order>=5){ cLw[0]=2.f/60;cLw[1]=-13.f/60;cLw[2]=47.f/60;cLw[3]=27.f/60;cLw[4]=-3.f/60;
                cRw[1]=-3.f/60;cRw[2]=27.f/60;cRw[3]=47.f/60;cRw[4]=-13.f/60;cRw[5]=2.f/60; }
  else { cLw[1]=-1.f/6;cLw[2]=5.f/6;cLw[3]=2.f/6;  cRw[2]=2.f/6;cRw[3]=5.f/6;cRw[4]=-1.f/6; }
  float win[6][NV];
  for(int m=0;m<5;m++){ long c=c0+(m-3)*sm; for(int v=0;v<NV;v++) win[m][v]=w[o+v*ncT+c]; }
  for(int f=0;f<=nm;f++){
    if(f>0) for(int m=0;m<5;m++) for(int v=0;v<NV;v++) win[m][v]=win[m+1][v];
    { long c=c0+(f+2)*sm; for(int v=0;v<NV;v++) win[5][v]=w[o+v*ncT+c]; }
    float qL[NV],qR[NV];
    for(int v=0;v<5;v++){ float st[6]={win[0][v],win[1][v],win[2][v],win[3][v],win[4][v],win[5][v]};
      reconLR(st,order,0.f,qL[v],qR[v]); }
    qL[5]=win[2][5]; qR[5]=win[3][5];
    FaceGeom g; faceGeom<DIR>(B,xg,yg,zg,f,t1,t2,g); float ugn=0.f;
    long cl=c0+(f-1)*sm, cr=c0+f*sm;
    float Fbar[NV]; for(int v=0;v<NV;v++) Fbar[v]=x[o+v*ncT+cl]-x[o+v*ncT+cr];
    float qLbar[NV],qRbar[NV],Fp[NV],Fm[NV];
    for(int kk=0;kk<NV;kk++){ float e=1e-3f*fmaxf(fabsf(qL[kk]),1e-3f), sv=qL[kk];
      qL[kk]=sv+e; ausmpwp(qL,qR,g.S,ugn,th,Fp); qL[kk]=sv-e; ausmpwp(qL,qR,g.S,ugn,th,Fm); qL[kk]=sv;
      float a=0; for(int m=0;m<NV;m++) a+=(Fp[m]-Fm[m])*Fbar[m]; qLbar[kk]=a/(2.f*e); }
    for(int kk=0;kk<NV;kk++){ float e=1e-3f*fmaxf(fabsf(qR[kk]),1e-3f), sv=qR[kk];
      qR[kk]=sv+e; ausmpwp(qL,qR,g.S,ugn,th,Fp); qR[kk]=sv-e; ausmpwp(qL,qR,g.S,ugn,th,Fm); qR[kk]=sv;
      float a=0; for(int m=0;m<NV;m++) a+=(Fp[m]-Fm[m])*Fbar[m]; qRbar[kk]=a/(2.f*e); }
    for(int m=0;m<6;m++){ long cw=c0+(f+m-3)*sm;
      for(int v=0;v<5;v++) atomicAdd(&wbar[o+v*ncT+cw], qLbar[v]*cLw[m]+qRbar[v]*cRw[m]); }
    atomicAdd(&wbar[o+5*ncT+(c0+(f-1)*sm)], qLbar[5]);   // nutilde: 1st-order upwind
    atomicAdd(&wbar[o+5*ncT+(c0+f*sm)],     qRbar[5]);
  }
}

void convFluxJTx(Sim& s, const float* xdev, float* wbar) {
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0]; dim3 tb(32,4);
  dim3 g0((B.nj+31)/32,(B.nk+3)/4), g1((B.ni+31)/32,(B.nk+3)/4), g2((B.ni+31)/32,(B.nj+3)/4);
  convJTxK<0><<<g0,tb>>>(B,D.w,xdev,D.x,D.y,D.z,s.cfg.order,s.thermo,wbar);
  convJTxK<1><<<g1,tb>>>(B,D.w,xdev,D.x,D.y,D.z,s.cfg.order,s.thermo,wbar);
  convJTxK<2><<<g2,tb>>>(B,D.w,xdev,D.x,D.y,D.z,s.cfg.order,s.thermo,wbar);
}

// =============================================================== viscous flux, explicit-stencil form
// same math as viscFlux but reads the 8 transverse cells from an explicit array (wte),
// so its face-Jacobian can be taken by local FD in the reverse-mode adjoint.
// wte order: [cL+se,cR+se,cL-se,cR-se, cL+sz,cR+sz,cL-sz,cR-sz]
__device__ inline void viscFluxPure(const float wl[NV], const float wr[NV], const float wte[8][NV],
                                    const FaceGeom& g, const float xxi[3],
                                    float muinf, float Sc, int turb, float F[NV]) {
  for (int v=0;v<NV;v++) F[v]=0.f;
  float gxi[5], geta[5], gzeta[5];
  float Tl=GAM*wl[4]/wl[0], Tr=GAM*wr[4]/wr[0];
  gxi[0]=wr[1]-wl[1]; gxi[1]=wr[2]-wl[2]; gxi[2]=wr[3]-wl[3]; gxi[3]=Tr-Tl; gxi[4]=wr[5]-wl[5];
  for (int v=0;v<5;v++){ int comp=(v<3)?(v+1):((v==4)?5:0); float ap,am;
    if(v==3){ ap=GAM*(wte[0][4]/wte[0][0]+wte[1][4]/wte[1][0]); am=GAM*(wte[2][4]/wte[2][0]+wte[3][4]/wte[3][0]); }
    else    { ap=wte[0][comp]+wte[1][comp]; am=wte[2][comp]+wte[3][comp]; }
    geta[v]=0.25f*(ap-am);
    if(v==3){ ap=GAM*(wte[4][4]/wte[4][0]+wte[5][4]/wte[5][0]); am=GAM*(wte[6][4]/wte[6][0]+wte[7][4]/wte[7][0]); }
    else    { ap=wte[4][comp]+wte[5][comp]; am=wte[6][comp]+wte[7][comp]; }
    gzeta[v]=0.25f*(ap-am);
  }
  float bxc[3]={ g.xe[1]*g.xz[2]-g.xe[2]*g.xz[1], g.xe[2]*g.xz[0]-g.xe[0]*g.xz[2], g.xe[0]*g.xz[1]-g.xe[1]*g.xz[0] };
  float cxa[3]={ g.xz[1]*xxi[2]-g.xz[2]*xxi[1], g.xz[2]*xxi[0]-g.xz[0]*xxi[2], g.xz[0]*xxi[1]-g.xz[1]*xxi[0] };
  float axb[3]={ xxi[1]*g.xe[2]-xxi[2]*g.xe[1], xxi[2]*g.xe[0]-xxi[0]*g.xe[2], xxi[0]*g.xe[1]-xxi[1]*g.xe[0] };
  float det=xxi[0]*bxc[0]+xxi[1]*bxc[1]+xxi[2]*bxc[2];
  float di=1.f/(fabsf(det)>1e-30f?det:1e-30f);
  float gr[5][3];
  for(int v=0;v<5;v++){ gr[v][0]=(gxi[v]*bxc[0]+geta[v]*cxa[0]+gzeta[v]*axb[0])*di;
    gr[v][1]=(gxi[v]*bxc[1]+geta[v]*cxa[1]+gzeta[v]*axb[1])*di;
    gr[v][2]=(gxi[v]*bxc[2]+geta[v]*cxa[2]+gzeta[v]*axb[2])*di; }
  float Tf=0.5f*(Tl+Tr), rhof=0.5f*(wl[0]+wr[0]), nutf=fmaxf(0.f,0.5f*(wl[5]+wr[5]));
  float mul=sutherland(Tf,muinf,Sc), mut=0.f;
  if(isSAfam(turb)){ float chi=rhof*nutf/mul,c3=chi*chi*chi; mut=rhof*nutf*c3/(c3+SA_CV1*SA_CV1*SA_CV1); }
  float mu=mul+mut, dvg=(2.f/3.f)*(gr[0][0]+gr[1][1]+gr[2][2]);
  float txx=mu*(2.f*gr[0][0]-dvg),tyy=mu*(2.f*gr[1][1]-dvg),tzz=mu*(2.f*gr[2][2]-dvg);
  float txy=mu*(gr[0][1]+gr[1][0]),txz=mu*(gr[0][2]+gr[2][0]),tyz=mu*(gr[1][2]+gr[2][1]);
  float kq=(mul/PRL+mut/PRT)/GM1;
  float uf=0.5f*(wl[1]+wr[1]),vf=0.5f*(wl[2]+wr[2]),wf=0.5f*(wl[3]+wr[3]);
  F[1]-=txx*g.S[0]+txy*g.S[1]+txz*g.S[2];
  F[2]-=txy*g.S[0]+tyy*g.S[1]+tyz*g.S[2];
  F[3]-=txz*g.S[0]+tyz*g.S[1]+tzz*g.S[2];
  F[4]-=(txx*uf+txy*vf+txz*wf+kq*gr[3][0])*g.S[0]+(txy*uf+tyy*vf+tyz*wf+kq*gr[3][1])*g.S[1]+(txz*uf+tyz*vf+tzz*wf+kq*gr[3][2])*g.S[2];
  if(isSAfam(turb)) F[5]-=(mul+rhof*nutf)/SA_SIG*(gr[4][0]*g.S[0]+gr[4][1]*g.S[1]+gr[4][2]*g.S[2]);
}

// viscous reverse: (dR_visc/dQ)^T x into W-bar. Local FD over the 10-cell face stencil
// (wl,wr + 8 transverse), exact hand-coded flux-difference-accumulation transpose + scatter.
template<int DIR>
__global__ void viscJTxK(Blk B, const float* __restrict__ w, const float* __restrict__ x,
    const float* __restrict__ xg, const float* __restrict__ yg, const float* __restrict__ zg,
    float muinf, float Sc, int turb, float* __restrict__ wbar) {
  int nm,n1,n2;
  if(DIR==0){nm=B.ni;n1=B.nj;n2=B.nk;} else if(DIR==1){nm=B.nj;n1=B.ni;n2=B.nk;} else {nm=B.nk;n1=B.ni;n2=B.nj;}
  int t1=blockIdx.x*blockDim.x+threadIdx.x, t2=blockIdx.y*blockDim.y+threadIdx.y;
  if(t1>=n1||t2>=n2) return;
  long o=(long)NV*B.coff, ncT=B.ncT;
  long si=1,sj=B.nit,sk=(long)B.nit*B.njt, sm,se,sz;
  if(DIR==0){sm=si;se=sj;sz=sk;} else if(DIR==1){sm=sj;se=sk;sz=si;} else {sm=sk;se=si;sz=sj;}
  long c0; if(DIR==0)c0=cidx(B,0,t1,t2); else if(DIR==1)c0=cidx(B,t1,0,t2); else c0=cidx(B,t1,t2,0);
  float ccPrev[3];
  for(int f=0;f<=nm;f++){
    FaceGeom g; faceGeom<DIR>(B,xg,yg,zg,f,t1,t2,g);
    float cc[3];
    if(f<nm){ if(DIR==0)cellCenter(B,xg,yg,zg,f,t1,t2,cc); else if(DIR==1)cellCenter(B,xg,yg,zg,t1,f,t2,cc); else cellCenter(B,xg,yg,zg,t1,t2,f,cc); }
    float xxi[3];
    if(f==0){ xxi[0]=2.f*(cc[0]-g.C[0]); xxi[1]=2.f*(cc[1]-g.C[1]); xxi[2]=2.f*(cc[2]-g.C[2]); }
    else if(f==nm){ xxi[0]=2.f*(g.C[0]-ccPrev[0]); xxi[1]=2.f*(g.C[1]-ccPrev[1]); xxi[2]=2.f*(g.C[2]-ccPrev[2]); }
    else { xxi[0]=cc[0]-ccPrev[0]; xxi[1]=cc[1]-ccPrev[1]; xxi[2]=cc[2]-ccPrev[2]; }
    long cL=c0+(f-1)*sm, cR=c0+f*sm;
    // gather stencil
    long cid[10]={cL,cR, cL+se,cR+se,cL-se,cR-se, cL+sz,cR+sz,cL-sz,cR-sz};
    float ws[10][NV];
    for(int q=0;q<10;q++) for(int v=0;v<NV;v++) ws[q][v]=w[o+v*ncT+cid[q]];
    float Fbar[NV]; for(int v=0;v<NV;v++) Fbar[v]=x[o+v*ncT+cL]-x[o+v*ncT+cR];
    // wl=ws[0], wr=ws[1], wte=ws[2..9]
    float Fp[NV],Fm[NV];
    for(int q=0;q<10;q++) for(int kk=0;kk<NV;kk++){
      float e=1e-3f*fmaxf(fabsf(ws[q][kk]),1e-3f), sv=ws[q][kk];
      ws[q][kk]=sv+e; viscFluxPure(ws[0],ws[1],(const float(*)[NV])(ws+2),g,xxi,muinf,Sc,turb,Fp);
      ws[q][kk]=sv-e; viscFluxPure(ws[0],ws[1],(const float(*)[NV])(ws+2),g,xxi,muinf,Sc,turb,Fm);
      ws[q][kk]=sv;
      float a=0; for(int m=0;m<NV;m++) a+=(Fp[m]-Fm[m])*Fbar[m];
      atomicAdd(&wbar[o+kk*ncT+cid[q]], a/(2.f*e));
    }
    if(f<nm){ ccPrev[0]=cc[0]; ccPrev[1]=cc[1]; ccPrev[2]=cc[2]; }
  }
}

void viscFluxJTx(Sim& s, const float* xdev, float* wbar) {
  const Blk& B=s.blk[0]; DevMem& D=s.dev[0]; dim3 tb(32,4);
  float Sc=110.4f/s.cfg.tinf; int turb=s.cfg.turb;
  dim3 g0((B.nj+31)/32,(B.nk+3)/4), g1((B.ni+31)/32,(B.nk+3)/4), g2((B.ni+31)/32,(B.nj+3)/4);
  viscJTxK<0><<<g0,tb>>>(B,D.w,xdev,D.x,D.y,D.z,s.muinf,Sc,turb,wbar);
  viscJTxK<1><<<g1,tb>>>(B,D.w,xdev,D.x,D.y,D.z,s.muinf,Sc,turb,wbar);
  viscJTxK<2><<<g2,tb>>>(B,D.w,xdev,D.x,D.y,D.z,s.muinf,Sc,turb,wbar);
}
