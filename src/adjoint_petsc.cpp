// adjoint linear solve via PETSc (thin wrapper).
// cudaflow (FP32) assembles the block sparsity of the TRANSPOSED adjoint Jacobian
// as (block-row, block-col, NV*NV block) triples and passes them here; PETSc
// (double) builds a SEQBAIJ matrix, sets up GMRES + ILU(k) (the KSP/PC
// combo), and solves  A^T psi = b. All connectivity (interior stencil + O-grid
// periodic seam + BC) is just extra triples, so PETSc handles the seam that the
// compact-stencil ADI preconditioner cannot.
#include <petscksp.h>
#include <vector>

static bool gPetscInit = false;

// Assemble a SEQBAIJ from block triples (blocks ROW-MAJOR, PETSc row-oriented).
static Mat buildMat(int n, int bs, long nblocks, const int *brow,
                    const int *bcol, const double *blocks) {
  std::vector<int> perRow(n, 0);
  for (long k = 0; k < nblocks; k++) perRow[brow[k]]++;
  int maxnz = 0; for (int i = 0; i < n; i++) if (perRow[i] > maxnz) maxnz = perRow[i];
  Mat A;
  MatCreateSeqBAIJ(PETSC_COMM_SELF, bs, n * bs, n * bs, maxnz, perRow.data(), &A);
  MatSetOption(A, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE);
  std::vector<PetscScalar> blk(bs * bs);
  for (long k = 0; k < nblocks; k++) {
    const double *src = blocks + k * (long)bs * bs;
    for (int e = 0; e < bs * bs; e++) blk[e] = src[e];
    PetscInt row = brow[k], col = bcol[k];
    MatSetValuesBlocked(A, 1, &row, 1, &col, blk.data(), ADD_VALUES);
  }
  MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY);
  MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY);
  return A;
}

// Operator/preconditioner structure: operator A = EXACT transpose Jacobian (matvec only, never
// factored); preconditioner P = 1st-order transpose Jacobian (ILU-factored).
// Solve A psi = b. Returns |r|/|b|.
extern "C" double petscAdjSolve2(int n, int bs,
                                 long nA, const int *browA, const int *bcolA, const double *blocksA,
                                 long nP, const int *browP, const int *bcolP, const double *blocksP,
                                 const double *b, double *x, int maxit,
                                 double rtol, int ilu_levels, int verbose) {
  if (!gPetscInit) {
    int argc = 1; char arg0[] = "cudaflow"; char *argv[] = {arg0, nullptr};
    char **av = argv;
    PetscInitialize(&argc, &av, nullptr, nullptr);
    gPetscInit = true;
  }
  Mat A = buildMat(n, bs, nA, browA, bcolA, blocksA);
  Mat P = buildMat(n, bs, nP, browP, bcolP, blocksP);

  Vec bv, xv;
  MatCreateVecs(A, &xv, &bv);
  for (int i = 0; i < n * bs; i++) { PetscInt ii = i; PetscScalar val = b[i]; VecSetValues(bv, 1, &ii, &val, INSERT_VALUES); }
  VecAssemblyBegin(bv); VecAssemblyEnd(bv);
  VecSet(xv, 0.0);

  KSP ksp; PC pc;
  KSPCreate(PETSC_COMM_SELF, &ksp);
  KSPSetOperators(ksp, A, P);   // matvec uses A (exact); ILU built on P (1st-order)
  KSPSetType(ksp, KSPGMRES);
  KSPGMRESSetRestart(ksp, 60);
  KSPSetTolerances(ksp, rtol, 1e-50, PETSC_DEFAULT, maxit);
  // symmetric Jacobi scaling: the conservative vars (rho, rho*E, rho*nut, ...)
  // differ by orders of magnitude -> badly-scaled Jacobian -> unstable ILU.
  KSPSetDiagonalScale(ksp, PETSC_TRUE);
  KSPSetDiagonalScaleFix(ksp, PETSC_TRUE);
  // right preconditioning + true-residual norm: converge the ACTUAL residual
  // (left-PC preconditioned norm can be tiny while the true residual is large).
  KSPSetPCSide(ksp, PC_RIGHT);
  KSPSetNormType(ksp, KSP_NORM_UNPRECONDITIONED);
  KSPGetPC(ksp, &pc);
  PCSetType(pc, PCILU);
  PCFactorSetLevels(pc, ilu_levels);
  PCFactorSetMatOrderingType(pc, MATORDERINGRCM);        // reverse Cuthill-McKee
  PCFactorSetShiftType(pc, MAT_SHIFT_INBLOCKS); // stabilize bad pivots (BAIJ-supported)
  if (verbose) {
    PetscReal an, pn, bn; MatNorm(A, NORM_FROBENIUS, &an); MatNorm(P, NORM_FROBENIUS, &pn);
    VecNorm(bv, NORM_2, &bn);
    PetscPrintf(PETSC_COMM_SELF, "  petsc: |A_exact|=%.3e |P_1st|=%.3e |b|=%.3e n=%d bs=%d\n",
                (double)an, (double)pn, (double)bn, n, bs);
  }
  if (verbose) KSPMonitorSet(ksp,
      [](KSP, PetscInt it, PetscReal rn, void *) -> PetscErrorCode {
        if (it % 25 == 0) PetscPrintf(PETSC_COMM_SELF, "  petsc ksp %4d  |r| %.3e\n", (int)it, (double)rn);
        return 0; }, nullptr, nullptr);
  KSPSetFromOptions(ksp);

  KSPSolve(ksp, bv, xv);
  PetscReal rnorm; PetscInt its; KSPConvergedReason reason;
  KSPGetResidualNorm(ksp, &rnorm); KSPGetIterationNumber(ksp, &its);
  KSPGetConvergedReason(ksp, &reason);
  if (verbose) PetscPrintf(PETSC_COMM_SELF, "  petsc KSP converged reason = %d\n", (int)reason);
  PetscReal bnrm; VecNorm(bv, NORM_2, &bnrm); if (bnrm <= 0) bnrm = 1;

  const PetscScalar *xa; VecGetArrayRead(xv, &xa);
  for (int i = 0; i < n * bs; i++) x[i] = PetscRealPart(xa[i]);
  VecRestoreArrayRead(xv, &xa);
  if (verbose) PetscPrintf(PETSC_COMM_SELF, "  petsc GMRES+ILU(%d): %d its, |r|/|b| %.3e\n",
                           ilu_levels, (int)its, (double)(rnorm / bnrm));
  double rel = rnorm / bnrm;
  KSPDestroy(&ksp); MatDestroy(&A); MatDestroy(&P); VecDestroy(&bv); VecDestroy(&xv);
  return rel;
}
