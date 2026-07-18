#include "common.h"

// make ghost/receiver data consistent with current Q
void syncState(Sim& s) {
  cons2prim(s);        // Q -> W on all padded cells
  oversetExchange(s);  // chimera receivers (sets W and Q; donors are interior)
  applyBC(s);          // physical boundary ghosts (2 passes: faces then corners)
  matchExchange(s);    // 1-to-1 block ghosts, tangentially extended
  // NOTE(seam): a match pre-pass before applyBC was tested and is BIT-IDENTICAL (applyBC does
  // not consume match ghosts). The rotating-O-grid periodic-seam pressure bump (2x wall spike
  // -> mode-1 -> 1/rev grid-locked force, cylinder validation 2026-07-17) originates elsewhere
  // (suspect: matchExchange corner/tangential-extension approximation feeding the 5th-order
  // /eMLP-VC stencils at wall∩seam corners).
}

static void printLine(Sim& s, const char* tag, int it, float cfl, double res, double& res0,
                      float msPerIt, long realCells) {
  if (res0 < 0 && res > 0) res0 = res;
  double F[3];
  forces(s, F);
  float alr = s.cfg.aoa * (float)M_PI / 180.f;
  float qd = 0.5f * s.cfg.mach * s.cfg.mach * s.cfg.aref;
  double CD = (F[0]*cos(alr) + F[1]*sin(alr)) / qd;
  double CL = (-F[0]*sin(alr) + F[1]*cos(alr)) / qd;
  printf("%s %6d  t %8.3f  cfl %6.1f  res %.4e (%.2e)  CL %+.5f  CD %+.5f  Faxial %+.4e  [%.1f ms/it, %.0f Mcell/s]\n",
         tag, it, s.time, cfl, res, (res0 > 0) ? res/res0 : 1.0, CL, CD, F[0],
         msPerIt, realCells / (msPerIt * 1e3));
  fflush(stdout);
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);   // line-buffered: progress visible when redirected
  if (argc < 2) { fprintf(stderr, "usage: %s input.cfg\n", argv[0]); return 1; }
  Sim s;
  readConfig(argv[1], s.cfg);
  if (s.cfg.cuadCheck) { cuadSaSelfTest(); return 0; }  // GPU self-test of cuad-generated adjoint
  readGrid(s);
  readBC(s);
  computeGeometry(s);
  setupMotion(s);
  if (s.haveMotion && !s.cfg.unsteady) {
    fprintf(stderr, "rotate requires unsteady = 1 (ALE moving mesh)\n"); return 1;
  }
  initFlow(s);
  printf("DADI eigenvector self-test: max err = %.3e (should be small)\n", dadiSelfTest());
  if (!s.cfg.restartFile.empty()) {
    if (readRestart(s, s.cfg.restartFile.c_str())) printf("restart from %s (t=%.4f)\n", s.cfg.restartFile.c_str(), s.time);
    else fprintf(stderr, "restart read failed, starting from freestream\n");
  }
  if (s.haveMotion && s.time != 0.0) moveMesh(s, s.time);
  // hover point-sink far-field: rotor tip radius = max node distance from the rotation axis
  // over moving (blade) blocks (rotation-invariant, so measured once). Feeds disk area A=pi R^2.
  if (s.cfg.hoverSink && s.haveMotion) {
    double R2 = 0.0;
    for (int b = 0; b < (int)s.blk.size(); b++) {
      Blk& B = s.blk[b]; if (!B.moving) continue;
      auto& ax = s.rotAx[b]; auto& c = s.rotC[b];
      long o = s.devNodeBase[B.dev] + B.noff, nn = (long)B.niN * B.njN * B.nkN;
      for (long p = 0; p < nn; p++) {
        double px = s.hx0[o+p]-c[0], py = s.hy0[o+p]-c[1], pz = s.hz0[o+p]-c[2];
        double d = px*ax[0]+py*ax[1]+pz*ax[2];               // axial projection
        double r2 = (px-d*ax[0])*(px-d*ax[0]) + (py-d*ax[1])*(py-d*ax[1]) + (pz-d*ax[2])*(pz-d*ax[2]);
        if (r2 > R2) R2 = r2;
      }
    }
    s.rotorR = (float)sqrt(R2);
    printf("hover point-sink far-field ON: rotor R=%.4f, disk A=%.4f\n", s.rotorR, (float)(M_PI*R2));
  }
  buildMatch(s);
  oversetAssemble(s);
  computeWallDistance(s);
  blankSingular(s);           // iblank collapsed singular-line cells (vol_floor grids: CRM etc.)
  mgBuild(s);                 // allocate pseudo-time multigrid coarse levels (no-op if mg_levels<=1)
  if (s.cfg.amr) amrInit(s);
  syncState(s);
  syncAll(s);

  // plain forward run with a prescribed beta field (e.g. FIML truth-data generation)
  if (!s.cfg.betaFile.empty() && !s.cfg.adjoint && !s.cfg.fiml) betaInit(s);

  if (s.cfg.cuadJac) { void cuadJacValidate(Sim&); cuadJacValidate(s); printf("done.\n"); return 0; }

  // ---- field-inversion / adjoint modes ----
  if (s.cfg.adjoint || s.cfg.fiml) {
    betaInit(s);
    loadObjRef(s);
    if (s.cfg.ffd && s.cfg.ffdEval) ffdEval(s);      // single design eval for external optimizer
    else if (s.cfg.ffd && s.cfg.ffdOpt) ffdOptimize(s);   // built-in steepest descent
    else if (s.cfg.ffd) validateFFDGradient(s);       // shape-adjoint stage 2: dJ/dD vs FD
    else if (s.cfg.meshSens) validateMeshSensitivity(s);  // shape-adjoint stage 1: dJ/dX vs FD
    else if (s.cfg.fiml) fimlOptimize(s);
    else validateGradient(s);      // adjoint gradient + FD check
    writeSolution(s, s.cfg.niter);
    writeRestart(s, (s.cfg.outPrefix + ".rst").c_str());
    printf("done.\n");
    return 0;
  }

  auto curCells = [&]() {
    long rc = 0;
    for (auto& B : s.blk) rc += (long)B.ni * B.nj * B.nk;
    return rc;
  };
  const Cfg& c = s.cfg;

  cudaSetDevice(0);
  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0); cudaEventCreate(&ev1);
  cudaEventRecord(ev0);
  double res0 = -1.0;
  long iterTot = 0;
  auto rampCfl = [&](long n) {
    if (c.cflRamp > 0 && c.cflMax > c.cfl0)
      return c.cfl0 + (c.cflMax - c.cfl0) * fminf(1.f, (float)n / (float)c.cflRamp);
    return c.cfl0;
  };
  auto elapsed = [&](long nIts) {
    cudaSetDevice(0);
    cudaEventRecord(ev1); cudaEventSynchronize(ev1);
    float ms; cudaEventElapsedTime(&ms, ev0, ev1);
    cudaEventRecord(ev0);
    return ms / std::max(nIts, 1L);
  };

  if (!c.unsteady) {
    // ------------------------------------------------ steady
    for (int it = 1; it <= c.niter; it++) {
      float cfl = rampCfl(it);
      if (s.amr.on && it % c.nadapt == 0) { amrAdapt(s, it % c.nprint == 0); syncState(s); }
      if (c.implicitOn) {
        computeRHS(s);
        computeDt(s, cfl, 0.f);
        implicitSweeps(s);
        updateQ(s);
      } else {
        rk3(s, cfl, 0.f);
      }
      syncState(s);
      if (it % c.nprint == 0 || it == 1) {
        double res = resNorm(s);
        printLine(s, "it", it, cfl, res, res0, elapsed((it == 1) ? 1 : c.nprint), curCells());
        if (!std::isfinite(res)) { fprintf(stderr, "diverged (NaN residual), aborting\n"); break; }
      }
      if (it % c.nsave == 0) { writeSolution(s, it); writeRestart(s, (c.outPrefix + ".rst").c_str()); }
    }
    writeSolution(s, c.niter);
    if (c.saCheck == 9) { computeRHS(s); resProbe(s); }   // limit-cycle localization diagnostic
    if (c.nPart > 0) trackParticles(s);                   // Euler-Lagrange dispersed particles through the frozen gas
    if (c.cfBlk >= 0 || c.wallOut) writeCf(s, (c.outPrefix + ".cf").c_str());
    if (!c.cfTargetOut.empty()) {   // dump the objective's wall field as a twin-experiment target
      std::vector<float> wf;
      void computeWallCp(Sim&, std::vector<float>&);
      if (c.objMode == "qw") computeWallQw(s, wf); else if (c.objMode == "cp") computeWallCp(s, wf); else computeWallCf(s, wf);
      FILE* fp=fopen(c.cfTargetOut.c_str(),"wb"); if(fp){ fwrite(wf.data(),4,wf.size(),fp); fclose(fp);
        printf("wrote %zu wall %s values to %s\n", wf.size(), c.objMode=="qw"?"heat-flux":"Cf", c.cfTargetOut.c_str()); }
    }
  } else if (c.implicitOn) {
    // ------------------------------------------------ unsteady: dual-time BDF2
    for (int d = 0; d < s.ndev; d++) {   // Qn = Qn1 = Q(0)
      CUCHK(cudaSetDevice(d));
      CUCHK(cudaMemcpy(s.dev[d].qn, s.dev[d].q, (long)NV*s.dev[d].totC*4, cudaMemcpyDeviceToDevice));
      CUCHK(cudaMemcpy(s.dev[d].qn1, s.dev[d].q, (long)NV*s.dev[d].totC*4, cudaMemcpyDeviceToDevice));
    }
    float rdt = 1.f / c.dtPhys;
    FILE* pfp = nullptr;                       // unsteady two-way-coupled particles
    if (c.nPart > 0) {
      initParticles(s);
      pfp = c.partOut.empty() ? nullptr : fopen(c.partOut.c_str(), "w");
      if (pfp) fprintf(pfp, "# step time pid x y z u v w T alive(1=active 0=exit 2=deposited)\n");
      printf("=== unsteady particle coupling: %d particles d=%.3g rho_p=%.0f npp=%.3g 2way=%d ===\n",
             c.nPart, c.partDia, c.partRho, c.partNpp, c.part2way);
      dumpParticles(s, pfp, 0, s.time);
    }
    for (int n = 1; n <= c.ntime; n++) {
      shiftTimeLevels(s);
      // update the hover sink strength Q = A*v_i = sqrt(A*T/2) from the current thrust,
      // so the far-field entrainment tracks the developing disk loading (rho=1).
      if (c.hoverSink && s.rotorR > 0.f) {
        double Fq[3]; forces(s, Fq);
        double A = M_PI * (double)s.rotorR * (double)s.rotorR;
        s.sinkQ = (float)sqrt(A * fabs(Fq[0]) * 0.5);
      }
      if (c.nPart > 0) advanceParticlesCoupled(s, c.dtPhys);   // advance particles on Q^n, fill reaction source
      if (s.haveMotion) {
        moveMesh(s, s.time + c.dtPhys);   // geometry at t^{n+1} (BDF fluxes)
        mgMoveNodes(s);                    // keep multigrid coarse-level geometry in sync
        oversetAssemble(s, false);
        if (c.wdUpdate > 0 && n % c.wdUpdate == 0) computeWallDistance(s);
        syncState(s);                      // refresh interpolated data on new connectivity
      }
      if (s.amr.on && n % c.nadapt == 0) { amrAdapt(s, n % c.nprint == 0); syncState(s); }
      int bdf2 = (n > 1);
      float dualJ = (bdf2 ? 1.5f : 1.f) * rdt;
      double resIn0 = -1.0, res = 0.0;
      int m = 0;
      for (m = 1; m <= c.nsub; m++) {
        float cfl = rampCfl(++iterTot);
        computeRHS(s);
        if (bdf2) addDualSource(s, 1.5f, -2.0f, 0.5f, rdt);
        else addDualSource(s, 1.0f, -1.0f, 0.0f, rdt);
        computeDt(s, cfl, dualJ);
        if (c.mgLevels > 1) mgVCycle(s, cfl, dualJ, rdt, bdf2);   // FAS pseudo-time multigrid
        else { implicitSweeps(s); updateQ(s); }
        syncState(s);
        if (c.innerTol > 0.f) {
          res = resNorm(s);
          if (resIn0 < 0) resIn0 = std::max(res, 1e-300);
          // DIAG (env FV_SUBRES): per-subiter unsteady-residual trace — stall vs slow-geometric
          if (getenv("FV_SUBRES")) { printf("    sub %3d  res %.6e  (%.3e)\n", m, res, res/resIn0); fflush(stdout); }
          // DIAG (env FV_QDUMP): dump q at half/full nsub — the difference is the plateau CRAWL
          // DIRECTION, whose spatial/variable structure identifies the floored mode.
          if (getenv("FV_QDUMP") && (m == c.nsub/2 || m == c.nsub)) {
            DevMem& D0 = s.dev[0];
            std::vector<float> hq((long)NV*D0.totC);
            CUCHK(cudaMemcpy(hq.data(), D0.q, hq.size()*4, cudaMemcpyDeviceToHost));
            char fn[64]; snprintf(fn, 64, "/tmp/qdump_%d.bin", m);
            FILE* fp = fopen(fn, "wb"); fwrite(hq.data(), 4, hq.size(), fp); fclose(fp);
            printf("  FV_QDUMP: wrote %s\n", fn); fflush(stdout);
          }
          if (res < c.innerTol * resIn0) break;
        }
      }
      // DIAG (env FV_RESDUMP=<step>): dump r/ib/vol after the subiter loop of that step, then exit.
      if (getenv("FV_RESDUMP") && n == atoi(getenv("FV_RESDUMP"))) {
        DevMem& D0 = s.dev[0];
        std::vector<float> hr((long)NV*D0.totC), hv(D0.totC);
        std::vector<char> hib(D0.totC);
        CUCHK(cudaMemcpy(hr.data(), D0.r, hr.size()*4, cudaMemcpyDeviceToHost));
        CUCHK(cudaMemcpy(hv.data(), D0.vol, hv.size()*4, cudaMemcpyDeviceToHost));
        CUCHK(cudaMemcpy(hib.data(), D0.ib, hib.size(), cudaMemcpyDeviceToHost));
        FILE* fp = fopen("/tmp/resdump.bin", "wb");
        fwrite(hr.data(), 4, hr.size(), fp); fwrite(hv.data(), 4, hv.size(), fp);
        fwrite(hib.data(), 1, hib.size(), fp); fclose(fp);
        printf("  FV_RESDUMP: wrote /tmp/resdump.bin at step %d, exiting\n", n); exit(0);
      }
      s.time += c.dtPhys;
      if (c.avgStart > 0 && n >= c.avgStart) accumAvg(s);
      if (c.innerTol <= 0.f) res = resNorm(s);
      if (n % c.nprint == 0 || n == 1) {
        printLine(s, "ts", n, c.cflMax, res, res0,
                  elapsed(((n == 1) ? 1 : c.nprint) * (long)std::min(m, c.nsub)), curCells());
        // OVERFLOW subiteration diagnostic: subiters used and inner (pseudo-time) residual drop.
        // OVERFLOW target = >=2 orders drop/step; msub<nsub => converged before the cap = smooth loads.
        printf("      subiters=%d/%d  inner_drop=%.2e\n", (int)std::min(m, c.nsub), c.nsub,
               (resIn0 > 0) ? res / resIn0 : 1.0);
        fflush(stdout);
      }
      static int probed = 0;
      if (!probed && res0 > 0 && res > 1e4*res0) { mgProbe(s); probed = 1; }   // localize divergence once
      if (!std::isfinite(res)) { fprintf(stderr, "diverged (NaN residual), aborting\n"); break; }
      if (n % c.nsave == 0) {
        writeSolution(s, n); writeRestart(s, (c.outPrefix + ".rst").c_str());
        if (c.cfBlk >= 0 || c.wallOut || c.avgStart > 0) writeCf(s, (c.outPrefix + ".cf").c_str());
      }
      if (c.nPart > 0 && (n % c.partOutEvery == 0 || n == c.ntime)) dumpParticles(s, pfp, n, s.time);
    }
    if (c.nPart > 0) { if (pfp) fclose(pfp); freeParticles(s); }
    writeSolution(s, c.ntime);
    if (c.cfBlk >= 0 || c.wallOut || c.avgStart > 0) writeCf(s, (c.outPrefix + ".cf").c_str());
  } else {
    // ------------------------------------------------ unsteady: explicit RK3, global time step
    for (int n = 1; n <= c.ntime; n++) {
      float cfl = rampCfl(n);
      computeDt(s, cfl, 0.f);
      float dtg = dtMin(s);
      if (c.dtPhys > 0.f) dtg = fminf(dtg, c.dtPhys);
      if (s.haveMotion) {
        moveMesh(s, s.time + dtg);
        oversetAssemble(s, false);
        if (c.wdUpdate > 0 && n % c.wdUpdate == 0) computeWallDistance(s);
        syncState(s);
      }
      rk3(s, cfl, dtg);
      syncState(s);
      s.time += dtg;
      if (c.avgStart > 0 && n >= c.avgStart) accumAvg(s);
      if (n % c.nprint == 0 || n == 1) {
        double res = resNorm(s);
        printf("   (dt = %.3e)\n", dtg);
        printLine(s, "ts", n, cfl, res, res0, elapsed((n == 1) ? 1 : c.nprint), curCells());
        if (!std::isfinite(res)) { fprintf(stderr, "diverged (NaN residual), aborting\n"); break; }
      }
      if (n % c.nsave == 0) {
        writeSolution(s, n); writeRestart(s, (c.outPrefix + ".rst").c_str());
        if (c.cfBlk >= 0 || c.wallOut || c.avgStart > 0) writeCf(s, (c.outPrefix + ".cf").c_str());
      }
    }
    writeSolution(s, c.ntime);
    if (c.cfBlk >= 0 || c.wallOut || c.avgStart > 0) writeCf(s, (c.outPrefix + ".cf").c_str());
  }

  writeRestart(s, (c.outPrefix + ".rst").c_str());
  syncAll(s);
  printf("done.\n");
  return 0;
}
