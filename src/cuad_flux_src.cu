// cuad input: faithful per-face INVISCID flux (matches flux.cu reconEMLPVC + reconLR
// + emlpRegion + ausmpwp for a perfect gas, th.mode==0). cuad differentiates this to
// produce the exact tangent dF/dwin (cuad_flux_d.cuh) and adjoint (cuad_flux_b.cuh)
// used to assemble the EXACT dR/dQ Jacobian (replaces the 6.85%-accurate FP32-FD
// Jacobian that corrupts the shape adjoint). win is the 6-point 1D stencil, flattened
// win[m*NV+v] (m=0..5 along DIR, v=0..5 primitive: rho,u,v,w,p,nut). S = face area
// vector (geometry, held constant for dR/dQ). Output F[NV] = inviscid face flux.
#define NV 6
#define GAM 1.4f
#define GM1 0.4f

// perfect-gas specific total enthalpy h = GAM/GM1 * p/rho
__device__ float th_h_pg(float rho, float p) { return GAM / GM1 * p / rho; }

// ---- 5th/3rd/MUSCL upwind reconstruction (matches flux.cu reconLR, s6=0 path) ----
// outputs via a 2-array (cuad differentiates array/pointer outputs, but NOT scalar
// reference outputs `float&` -- those silently get no tangent partner). out[0]=qL, out[1]=qR.
__device__ void reconLR6(const float st0, const float st1, const float st2,
                         const float st3, const float st4, const float st5,
                         int order, float out[2]) {
  if (order == 5) {
    out[0] = (2.f*st0 - 13.f*st1 + 47.f*st2 + 27.f*st3 - 3.f*st4) * (1.f/60.f);
    out[1] = (2.f*st5 - 13.f*st4 + 47.f*st3 + 27.f*st2 - 3.f*st1) * (1.f/60.f);
  } else if (order == 3) {
    out[0] = (-st1 + 5.f*st2 + 2.f*st3) * (1.f/6.f);
    out[1] = ( 2.f*st2 + 5.f*st3 - st4) * (1.f/6.f);
  } else {
    out[0] = st2; out[1] = st3;
  }
}

// ---- emlp distinguishing region (returns 0/1/2), matches flux.cu emlpRegion ----
__device__ int emlpRegion6(float r_m2,float r_m1,float r_i,float r_p1,float r_p2,
                           float p_m2,float p_m1,float p_i,float p_p1,float p_p2,float eps) {
  float rap = (-r_m2 + 4.f*r_m1 + 4.f*r_p1 - r_p2) * (1.f/6.f);
  float pap = (-p_m2 + 4.f*p_m1 + 4.f*p_p1 - p_p2) * (1.f/6.f);
  float dr = fabsf(rap - r_i) / (fabsf(r_i) + 1e-20f);
  float dp = fabsf(pap - p_i) / (fabsf(p_i) + 1e-20f);
  if (dp > eps) return 2;
  if (dr > eps) return 1;
  return 0;
}

// ---- AUSMPW+ inviscid flux (perfect-gas branch of flux.cu ausmpwp, lowMach optional) ----
__device__ void ausmpwp_pg(const float L[NV], const float R[NV], const float S[3],
                           float ugn, float F[NV], int lowMach, float mco) {
  float area = sqrtf(S[0]*S[0] + S[1]*S[1] + S[2]*S[2]) + 1e-30f;
  float nx = S[0]/area, ny = S[1]/area, nz = S[2]/area;
  float rl = L[0], ul = L[1], vl = L[2], wl = L[3], pl = L[4], nl = fmaxf(L[5], 0.f);
  float rr = R[0], ur = R[1], vr = R[2], wr = R[3], pr = R[4], nr = fmaxf(R[5], 0.f);
  float V2l = ul*ul + vl*vl + wl*wl, V2r = ur*ur + vr*vr + wr*wr;
  float Hl = (GAM/GM1*pl/rl) + 0.5f*V2l, Hr = (GAM/GM1*pr/rr) + 0.5f*V2r;  // th_h inlined (perfect gas)
  float unl = (ul*nx + vl*ny + wl*nz) - ugn, unr = (ur*nx + vr*ny + wr*nz) - ugn;

  float Hn = 0.5f * ((Hl - 0.5f*(V2l - unl*unl)) + (Hr - 0.5f*(V2r - unr*unr)));
  float cs = sqrtf(fmaxf(2.f*GM1/(GAM + 1.f) * Hn, 1e-12f));
  float c12 = (0.5f*(unl + unr) >= 0.f) ? cs*cs / fmaxf(fabsf(unl), cs)
                                        : cs*cs / fmaxf(fabsf(unr), cs);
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
  if (lowMach) {
    float Mbar2 = 0.5f*(unl*unl + unr*unr)/(c12*c12);
    float Mo = fminf(1.f, sqrtf(fmaxf(Mbar2, mco*mco)));
    float fa = Mo*(2.f - Mo) + 1e-20f;
    const float Kp = 0.25f;
    float glm = fmaxf(1.f - Mbar2, 0.f);
    float mdotp = -(Kp/fa) * glm * (pr - pl) / c12;
    if (mdotp >= 0.f) mfl += mdotp; else mfr += mdotp;
  }
  F[0] = (mfl + mfr) * area;
  F[1] = (mfl*ul + mfr*ur + ps*nx) * area;
  F[2] = (mfl*vl + mfr*vr + ps*ny) * area;
  F[3] = (mfl*wl + mfr*wr + ps*nz) * area;
  F[4] = (mfl*Hl + mfr*Hr + ps*ugn) * area;
  F[5] = (mfl*nl + mfr*nr) * area;
}

// ---- top level: reconstruct L/R from the 6-point stencil (eMLP-VC), then AUSMPW+ ----
// win flattened win[m*NV+v]. Differentiate F w.r.t. win (S, ugn held constant).
__device__ void flux_face(const float win[36], const float S[3], float ugn,
                          int order, float emlpEps, int lowmach, float mco, float F[NV]) {
  // distinguishing on rho(var0), p(var4)
  int regL = emlpRegion6(win[0*NV+0],win[1*NV+0],win[2*NV+0],win[3*NV+0],win[4*NV+0],
                         win[0*NV+4],win[1*NV+4],win[2*NV+4],win[3*NV+4],win[4*NV+4], emlpEps);
  int regR = emlpRegion6(win[1*NV+0],win[2*NV+0],win[3*NV+0],win[4*NV+0],win[5*NV+0],
                         win[1*NV+4],win[2*NV+4],win[3*NV+4],win[4*NV+4],win[5*NV+4], emlpEps);
  float qL[NV], qR[NV];
  for (int v = 0; v < 5; v++) {
    float s0=win[0*NV+v], s1=win[1*NV+v], s2=win[2*NV+v], s3=win[3*NV+v], s4=win[4*NV+v], s5=win[5*NV+v];
    float ho[2];
    reconLR6(s0,s1,s2,s3,s4,s5, order, ho);
    float hoL=ho[0], hoR=ho[1];
    float dmL = s2 - s1, dpL = s3 - s2;
    float qLv = hoL;
    if (regL != 0) {
      float beL = (fabsf(dmL) > 1e-20f) ? (hoL - s2) / (0.5f*dmL) : 0.f;
      float rL  = (fabsf(dmL) > 1e-20f) ? dpL / dmL : 0.f;
      float phi = fmaxf(0.f, fminf(2.f*rL, beL));
      qLv = s2 + 0.5f*phi*dmL;
    }
    float dmR = s3 - s2, dpR = s4 - s3;
    float qRv = hoR;
    if (regR != 0) {
      float beR = (fabsf(dpR) > 1e-20f) ? (s3 - hoR) / (0.5f*dpR) : 0.f;
      float rR  = (fabsf(dpR) > 1e-20f) ? dmR / dpR : 0.f;
      float phi = fmaxf(0.f, fminf(2.f*rR, beR));
      qRv = s3 - 0.5f*phi*dpR;
    }
    qL[v] = qLv; qR[v] = qRv;
  }
  qL[5] = win[2*NV+5]; qR[5] = win[3*NV+5];
  // low-Mach reconstruction adjustment
  if (lowmach) {
    float cL = sqrtf(fmaxf(GAM*qL[4]/fmaxf(qL[0],1e-9f), 1e-12f));
    float cR = sqrtf(fmaxf(GAM*qR[4]/fmaxf(qR[0],1e-9f), 1e-12f));
    float ML = sqrtf(qL[1]*qL[1]+qL[2]*qL[2]+qL[3]*qL[3]) / cL;
    float MR = sqrtf(qR[1]*qR[1]+qR[2]*qR[2]+qR[3]*qR[3]) / cR;
    float mm = fminf(1.f, fmaxf(ML, MR));
    float aa = 1.f - mm*mm;
    for (int v = 0; v < 5; v++) {
      float s1=win[1*NV+v], s2=win[2*NV+v], s3=win[3*NV+v], s4=win[4*NV+v];
      float dmL = s2-s1, dpL = s3-s2, dpR = s4-s3;
      float rL = (fabsf(dmL)>1e-20f) ? dpL/dmL : 0.f;
      float sbL = fmaxf(0.f, fmaxf(fminf(2.f*rL,1.f), fminf(rL,2.f)));
      float LsupL = s2 + 0.5f*sbL*dmL;
      float rR = (fabsf(dpR)>1e-20f) ? (s3-s2)/dpR : 0.f;
      float sbR = fmaxf(0.f, fmaxf(fminf(2.f*rR,1.f), fminf(rR,2.f)));
      float RsupR = s3 - 0.5f*sbR*dpR;
      float qLo = qL[v], qRo = qR[v];
      float dLR = qRo - qLo, dsL = LsupL - qLo;
      if (dLR*dsL > 0.f) qL[v] = qLo + (dLR>0.f?1.f:-1.f)*fminf(aa*0.5f*fabsf(dLR), fabsf(dsL));
      float dRL = qLo - qRo, dsR = RsupR - qRo;
      if (dRL*dsR > 0.f) qR[v] = qRo + (dRL>0.f?1.f:-1.f)*fminf(aa*0.5f*fabsf(dRL), fabsf(dsR));
    }
  }
  // monotonicity safety net
  for (int v = 0; v < 5; v++) {
    float s1=win[1*NV+v], s2=win[2*NV+v], s3=win[3*NV+v], s4=win[4*NV+v];
    float loL = fminf(s1, fminf(s2, s3)), hiL = fmaxf(s1, fmaxf(s2, s3));
    qL[v] = fmaxf(loL, fminf(hiL, qL[v]));
    float loR = fminf(s2, fminf(s3, s4)), hiR = fmaxf(s2, fmaxf(s3, s4));
    qR[v] = fmaxf(loR, fminf(hiR, qR[v]));
  }
  // positivity fallback
  if (qL[0] <= 0.f || qL[4] <= 0.f) { for (int v = 0; v < NV; v++) qL[v] = win[2*NV+v]; }
  if (qR[0] <= 0.f || qR[4] <= 0.f) { for (int v = 0; v < NV; v++) qR[v] = win[3*NV+v]; }

  ausmpwp_pg(qL, qR, S, ugn, F, lowmach, mco);
}

// ---- viscous flux (SA family), faithful to flux.cu viscFlux ----------------------
// Wide stencil: the eta/zeta velocity-gradient stencils read the L/R cells' transverse
// neighbours. Passed explicitly so cuad differentiates F w.r.t. all of them (this is
// what makes the RANS Jacobian wide). eta neighbours: cL+/-se (cLp/cLm), cR+/-se (cRp/cRm);
// zeta: cL+/-sz (dLp/dLm), cR+/-sz (dRp/dRm). xe,xz,xxi,S = geometry (const for dR/dQ).
// SA turbulent viscosity included; Vreman(LES) path omitted (RANS). F[1..5] += viscous.
#define PRL 0.72f
#define PRT 0.9f
#define SA_SIG_V (2.0f/3.0f)
#define SA_CV1_V 7.1f
__device__ void viscFlux_face(const float wL[NV], const float wR[NV],
    const float cLp[NV], const float cLm[NV], const float cRp[NV], const float cRm[NV],
    const float dLp[NV], const float dLm[NV], const float dRp[NV], const float dRm[NV],
    const float xe[3], const float xz[3], const float xxi[3], const float S[3],
    float muinf, float Sc, float F[NV]) {
  float Tl = GAM*wL[4]/wL[0], Tr = GAM*wR[4]/wR[0];
  float gxi[5], geta[5], gzeta[5];
  gxi[0]=wR[1]-wL[1]; gxi[1]=wR[2]-wL[2]; gxi[2]=wR[3]-wL[3]; gxi[3]=Tr-Tl; gxi[4]=wR[5]-wL[5];
  geta[0]=0.25f*((cLp[1]+cRp[1])-(cLm[1]+cRm[1]));
  geta[1]=0.25f*((cLp[2]+cRp[2])-(cLm[2]+cRm[2]));
  geta[2]=0.25f*((cLp[3]+cRp[3])-(cLm[3]+cRm[3]));
  geta[3]=0.25f*(GAM*(cLp[4]/cLp[0]+cRp[4]/cRp[0]) - GAM*(cLm[4]/cLm[0]+cRm[4]/cRm[0]));
  geta[4]=0.25f*((cLp[5]+cRp[5])-(cLm[5]+cRm[5]));
  gzeta[0]=0.25f*((dLp[1]+dRp[1])-(dLm[1]+dRm[1]));
  gzeta[1]=0.25f*((dLp[2]+dRp[2])-(dLm[2]+dRm[2]));
  gzeta[2]=0.25f*((dLp[3]+dRp[3])-(dLm[3]+dRm[3]));
  gzeta[3]=0.25f*(GAM*(dLp[4]/dLp[0]+dRp[4]/dRp[0]) - GAM*(dLm[4]/dLm[0]+dRm[4]/dRm[0]));
  gzeta[4]=0.25f*((dLp[5]+dRp[5])-(dLm[5]+dRm[5]));
  float bxc[3]={ xe[1]*xz[2]-xe[2]*xz[1], xe[2]*xz[0]-xe[0]*xz[2], xe[0]*xz[1]-xe[1]*xz[0] };
  float cxa[3]={ xz[1]*xxi[2]-xz[2]*xxi[1], xz[2]*xxi[0]-xz[0]*xxi[2], xz[0]*xxi[1]-xz[1]*xxi[0] };
  float axb[3]={ xxi[1]*xe[2]-xxi[2]*xe[1], xxi[2]*xe[0]-xxi[0]*xe[2], xxi[0]*xe[1]-xxi[1]*xe[0] };
  float det = xxi[0]*bxc[0]+xxi[1]*bxc[1]+xxi[2]*bxc[2];
  float di = 1.f/(fabsf(det)>1e-30f ? det : 1e-30f);
  // gr[v][m] flattened to gr[v*3+m] (cuad tracks 1D varied arrays; 2D locals not yet).
  float gr[15];
  for (int v=0;v<5;v++){
    gr[v*3+0]=(gxi[v]*bxc[0]+geta[v]*cxa[0]+gzeta[v]*axb[0])*di;
    gr[v*3+1]=(gxi[v]*bxc[1]+geta[v]*cxa[1]+gzeta[v]*axb[1])*di;
    gr[v*3+2]=(gxi[v]*bxc[2]+geta[v]*cxa[2]+gzeta[v]*axb[2])*di;
  }
  float Tf=0.5f*(Tl+Tr), rhof=0.5f*(wL[0]+wR[0]);
  float nutf=fmaxf(0.f, 0.5f*(wL[5]+wR[5]));
  float mul = muinf*Tf*sqrtf(Tf)*(1.f+Sc)/(Tf+Sc);      // sutherland inlined
  float chi=rhof*nutf/mul;
  float c3=chi*chi*chi;
  float mut = rhof*nutf * c3/(c3 + SA_CV1_V*SA_CV1_V*SA_CV1_V);
  float mu = mul + mut;
  float dvg=(2.f/3.f)*(gr[0]+gr[4]+gr[8]);
  float txx=mu*(2.f*gr[0]-dvg), tyy=mu*(2.f*gr[4]-dvg), tzz=mu*(2.f*gr[8]-dvg);
  float txy=mu*(gr[1]+gr[3]), txz=mu*(gr[2]+gr[6]), tyz=mu*(gr[5]+gr[7]);
  float kq=(mul/PRL+mut/PRT)/GM1;
  float uf=0.5f*(wL[1]+wR[1]), vf=0.5f*(wL[2]+wR[2]), wf=0.5f*(wL[3]+wR[3]);
  F[1]-= txx*S[0]+txy*S[1]+txz*S[2];
  F[2]-= txy*S[0]+tyy*S[1]+tyz*S[2];
  F[3]-= txz*S[0]+tyz*S[1]+tzz*S[2];
  F[4]-= (txx*uf+txy*vf+txz*wf+kq*gr[9])*S[0]
       + (txy*uf+tyy*vf+tyz*wf+kq*gr[10])*S[1]
       + (txz*uf+tyz*vf+tzz*wf+kq*gr[11])*S[2];
  F[5]-= (mul+rhof*nutf)/SA_SIG_V*(gr[12]*S[0]+gr[13]*S[1]+gr[14]*S[2]);
}

// ---- flux_face for order-3, limiter=none, lowMach=0 (EXACT match to fluxKernel's
// `else` reconstruction path used by naca_meshsens100k.cfg): plain reconLR + positivity
// + AUSMPW+. No eMLP-VC, no MLP-clip, no low-Mach, no shock sensor. ------------------
__device__ void flux_face3(const float win[36], const float S[3], float ugn, float F[NV]) {
  float qL[NV], qR[NV];
  for (int v = 0; v < 5; v++) {
    float ho[2];
    reconLR6(win[0*NV+v],win[1*NV+v],win[2*NV+v],win[3*NV+v],win[4*NV+v],win[5*NV+v], 3, ho);
    qL[v]=ho[0]; qR[v]=ho[1];
  }
  qL[5] = win[2*NV+5]; qR[5] = win[3*NV+5];
  if (qL[0] <= 0.f || qL[4] <= 0.f) { for (int v=0;v<NV;v++) qL[v]=win[2*NV+v]; }
  if (qR[0] <= 0.f || qR[4] <= 0.f) { for (int v=0;v<NV;v++) qR[v]=win[3*NV+v]; }
  ausmpwp_pg(qL, qR, S, ugn, F, 0, 0.f);
}

// ---- SA-noft2 source (RANS, desMode=0, bcmRetc=0, beta=1), faithful to flux.cu
// saSourceKernel. Green-Gauss velocity/nut gradients over the 6 face neighbours (wide
// stencil -> row-5 Jacobian). loc = local primitives [6]; nbr[6*g + v] = neighbour g's
// primitive v, g=0..5 = {i-1,i+1,j-1,j+1,k-1,k+1}; Sf[3*g+m] = that face's area vector
// (geometry, const). Returns the SA source residual contribution r[5] += this.
#define SAF_CB1 0.1355f
#define SAF_CB2 0.622f
#define SAF_SIG (2.0f/3.0f)
#define SAF_KAP 0.41f
#define SAF_CW1 (SAF_CB1/(SAF_KAP*SAF_KAP) + (1.0f+SAF_CB2)/SAF_SIG)
#define SAF_CW2 0.3f
#define SAF_CW3 2.0f
#define SAF_CV1 7.1f
__device__ float sa_source(const float loc[NV], const float nbr[36], const float Sf[18],
                           float wd, float V, float muinf, float Sc) {
  float gu[3]={0,0,0}, gv[3]={0,0,0}, gw[3]={0,0,0}, gn[3]={0,0,0};
  for (int g=0; g<6; g++) {
    float sgn = (g&1) ? 1.f : -1.f;              // pm=0(-) for even g, pm=1(+) for odd g
    float fu = 0.5f*(loc[1]+nbr[6*g+1]);
    float fv = 0.5f*(loc[2]+nbr[6*g+2]);
    float fw = 0.5f*(loc[3]+nbr[6*g+3]);
    float fn = 0.5f*(loc[5]+nbr[6*g+5]);
    for (int m=0;m<3;m++){ float s=Sf[3*g+m];
      gu[m]+=sgn*fu*s; gv[m]+=sgn*fv*s; gw[m]+=sgn*fw*s; gn[m]+=sgn*fn*s; }
  }
  float Vi = 1.f/fmaxf(V,1e-30f);
  for (int m=0;m<3;m++){ gu[m]*=Vi; gv[m]*=Vi; gw[m]*=Vi; gn[m]*=Vi; }
  float wx=gw[1]-gv[2], wy=gu[2]-gw[0], wz=gv[0]-gu[1];
  float Om = sqrtf(wx*wx+wy*wy+wz*wz);
  float rho=loc[0], p=loc[4], nut=fmaxf(loc[5],0.f);
  float d=fmaxf(wd,1e-10f);
  float T=GAM*p/rho;
  float mul = muinf*T*sqrtf(T)*(1.f+Sc)/(T+Sc);      // sutherland inlined
  float chi=rho*nut/mul;
  float c3=chi*chi*chi;
  float fv1=c3/(c3+SAF_CV1*SAF_CV1*SAF_CV1);
  float fv2=1.f - chi/(1.f+chi*fv1);
  float kd2=SAF_KAP*SAF_KAP*d*d;
  float Stil=Om + nut/kd2*fv2;
  Stil=fmaxf(Stil, 0.3f*Om);
  float rr=fminf(nut/fmaxf(Stil*kd2,1e-30f), 10.f);
  float r6=rr*rr*rr; r6*=r6;
  float gg=rr + SAF_CW2*(r6*rr - rr);
  const float cw36=SAF_CW3*SAF_CW3*SAF_CW3*SAF_CW3*SAF_CW3*SAF_CW3;
  float tg=SAF_CW3/fmaxf(gg,1e-20f);
  float t6=tg*tg*tg; t6*=t6;
  float fw=powf((1.f+cw36)/(1.f+t6), 1.f/6.f);
  float prod=SAF_CB1*Stil*rho*nut;                    // gammaBC=1, beta=1
  float dest=SAF_CW1*fw*rho*(nut/d)*(nut/d);
  float dif2=SAF_CB2/SAF_SIG*rho*(gn[0]*gn[0]+gn[1]*gn[1]+gn[2]*gn[2]);
  return -(prod - dest + dif2)*V;
}

// ---- wall force per face (pressure + friction), faithful to implicit.cu forceKernel.
// Reads only the wall cell's primitives w[6]. Geometry (S area vec, dn wall-normal dist,
// am |S|, pinf) is constant for dJ/dQ. ug = moving-wall velocity (0 for static). cuad
// differentiates F[3] w.r.t. w -> exact dForce/dQ (chain cons2prim) -> exact dCD/dQ = the
// adjoint RHS b, which the ill-conditioned adjoint amplifies (so it MUST be exact, not FD).
__device__ void force_face(const float w[NV], const float S[3], float dn, float am,
                           float pinf, float muinf, float Sc, const float ug[3], float F[3]) {
  float rho=w[0], u=w[1]-ug[0], v=w[2]-ug[1], ww=w[3]-ug[2], p=w[4];
  float nx=S[0]/am, ny=S[1]/am, nz=S[2]/am;
  float un=u*nx+v*ny+ww*nz;
  float utx=u-un*nx, uty=v-un*ny, utz=ww-un*nz;
  float T=GAM*p/rho;
  float mul=muinf*T*sqrtf(T)*(1.f+Sc)/(T+Sc);       // sutherland inlined
  F[0]=(p-pinf)*S[0] + mul*utx/dn*am;
  F[1]=(p-pinf)*S[1] + mul*uty/dn*am;
  F[2]=(p-pinf)*S[2] + mul*utz/dn*am;
}
