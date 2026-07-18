// cuad input: faithful per-cell Spalart-Allmaras source (matches flux.cu's
// saSourceKernel assembly and common.h constants). cuad differentiates this to
// produce the tangent (cuad_sa_d.cuh) and adjoint (cuad_sa_b.cuh) that are
// compiled into cudaflow (src/cuad_sa.cu). The FIML field-inversion gradient needs
// dsrc/dbeta; the discrete adjoint of the SA equation needs dsrc/dQ.
#define SA_CB1 0.1355f
#define SA_CB2 0.622f
#define SA_SIG (2.0f / 3.0f)
#define SA_KAP 0.41f
#define SA_CW1 (SA_CB1 / (SA_KAP * SA_KAP) + (1.0f + SA_CB2) / SA_SIG)
#define SA_CW2 0.3f
#define SA_CW3 2.0f
#define SA_CV1 7.1f

// SA source residual contribution -(production - destruction + diffusion)*V,
// with the FIML field beta multiplying production. Upstream stencil quantities
// (vorticity Om, molecular viscosity mul, nut-gradient gn, intermittency gate
// gammaBC, cell volume V) enter as inputs.
__device__ float sa_res(float rho, float nut, float mul, float Om, float d,
                        float beta, float gammaBC, float gn0, float gn1,
                        float gn2, float V) {
    float chi = rho * nut / mul;
    float chi3 = chi * chi * chi;
    float fv1 = chi3 / (chi3 + SA_CV1 * SA_CV1 * SA_CV1);
    float fv2 = 1.f - chi / (1.f + chi * fv1);
    float k2d2 = SA_KAP * SA_KAP * d * d;
    float Stil = fmaxf(Om + nut / k2d2 * fv2, 1e-8f);
    float r = fminf(nut / (Stil * k2d2), 10.f);
    float g = r + SA_CW2 * (powf(r, 6.f) - r);
    float cw36 = powf(SA_CW3, 6.f);
    float fw = g * powf((1.f + cw36) / (powf(g, 6.f) + cw36), 1.f / 6.f);

    float prod = gammaBC * beta * SA_CB1 * Stil * rho * nut;
    float dest = SA_CW1 * fw * rho * (nut / d) * (nut / d);
    float dif2 = SA_CB2 / SA_SIG * rho * (gn0 * gn0 + gn1 * gn1 + gn2 * gn2);
    return -(prod - dest + dif2) * V;
}
