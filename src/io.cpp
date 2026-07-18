#include "common.h"
#include <fstream>
#include <sstream>
#include <map>
#include <algorithm>

// ---------------------------------------------------------------- config
void readConfig(const char* f, Cfg& c) {
  std::ifstream in(f);
  if (!in) { fprintf(stderr, "cannot open config %s\n", f); exit(1); }
  std::string line;
  while (std::getline(in, line)) {
    size_t h = line.find('#'); if (h != std::string::npos) line = line.substr(0, h);
    size_t eq = line.find('='); if (eq == std::string::npos) continue;
    std::string k = line.substr(0, eq), v = line.substr(eq + 1);
    auto trim = [](std::string& s) {
      size_t a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r");
      s = (a == std::string::npos) ? "" : s.substr(a, b - a + 1);
    };
    trim(k); trim(v);
    if      (k == "grid") c.gridFile = v;
    else if (k == "bc") c.bcFile = v;
    else if (k == "output") c.outPrefix = v;
    else if (k == "grid_binary") c.gridBinary = atoi(v.c_str());
    else if (k == "mach") c.mach = atof(v.c_str());
    else if (k == "aoa") c.aoa = atof(v.c_str());
    else if (k == "beta") c.beta = atof(v.c_str());
    else if (k == "reynolds") c.reynolds = atof(v.c_str());
    else if (k == "mu_inf") c.muInf = atof(v.c_str());   // direct nondim viscosity (hover, mach=0)
    else if (k == "hover_sink") c.hoverSink = atoi(v.c_str());   // point-sink far-field for hover
    else if (k == "tinf") c.tinf = atof(v.c_str());
    else if (k == "cfl") c.cfl0 = atof(v.c_str());
    else if (k == "cfl_max") c.cflMax = atof(v.c_str());
    else if (k == "cfl_ramp") c.cflRamp = atoi(v.c_str());
    else if (k == "niter") c.niter = atoi(v.c_str());
    else if (k == "nprint") c.nprint = atoi(v.c_str());
    else if (k == "nsave") c.nsave = atoi(v.c_str());
    else if (k == "order") c.order = atoi(v.c_str());
    else if (k == "limiter") c.limiter = (v == "emlpvc" || v == "emlp-vc" || v == "2") ? 2
                                        : (v == "mlp" || v == "1") ? 1 : 0;
    else if (k == "emlpvc_eps") c.emlpvcEps = atof(v.c_str());
    else if (k == "low_mach" || k == "emlpvc_lowmach") c.emlpvcLM = atoi(v.c_str());
    else if (k == "lowmach_flux") c.lowMachFlux = atoi(v.c_str());
    else if (k == "central6") c.central6 = atof(v.c_str());
    else if (k == "implicit") c.implicitOn = atoi(v.c_str());
    else if (k == "sweeps") c.nsweep = atoi(v.c_str());
    else if (k == "implicit_line") c.implicitLine = atoi(v.c_str());
    else if (k == "precond") c.precond = atoi(v.c_str());
    else if (k == "precond_mfloor") c.precondMfloor = atof(v.c_str());
    else if (k == "overset_implicit") c.oversetImplicit = atoi(v.c_str());
    else if (k == "mg_levels") c.mgLevels = atoi(v.c_str());
    else if (k == "mg_pre") c.mgPre = atoi(v.c_str());
    else if (k == "mg_post") c.mgPost = atoi(v.c_str());
    else if (k == "mg_relax") c.mgRelax = atof(v.c_str());
    else if (k == "mg_buffer") c.mgBuffer = atoi(v.c_str());
    else if (k == "mg_holemax") c.mgHoleMax = atoi(v.c_str());
    else if (k == "omega") c.omega = atof(v.c_str());
    else if (k == "viscous") c.viscous = atoi(v.c_str());
    else if (k == "sa") c.turb = atoi(v.c_str()) ? TURB_SA : TURB_NONE;   // legacy
    else if (k == "turb") {
      if (v == "none") c.turb = TURB_NONE;
      else if (v == "sa") c.turb = TURB_SA;
      else if (v == "ddes") c.turb = TURB_DDES;
      else if (v == "iddes") c.turb = TURB_IDDES;
      else if (v == "vreman") c.turb = TURB_VREMAN;
      else { fprintf(stderr, "unknown turb model '%s'\n", v.c_str()); exit(1); }
    }
    else if (k == "cdes") c.cdes = atof(v.c_str());
    else if (k == "body_force") c.bodyForce = atof(v.c_str());
    else if (k == "init_perturb") c.initPerturb = atof(v.c_str());
    else if (k == "les_d4") c.lesD4 = atof(v.c_str());
    else if (k == "kep2") c.kep2 = atoi(v.c_str());
    else if (k == "unsteady") c.unsteady = atoi(v.c_str());
    else if (k == "dt") c.dtPhys = atof(v.c_str());
    else if (k == "ntime") c.ntime = atoi(v.c_str());
    else if (k == "nsub") c.nsub = atoi(v.c_str());
    else if (k == "inner_tol") c.innerTol = atof(v.c_str());
    else if (k == "hole_offset") c.holeOffset = atof(v.c_str());
    else if (k == "overset_ihc") c.oversetIHC = atoi(v.c_str());
    else if (k == "ihc_ratio") c.ihcRatio = atof(v.c_str());
    else if (k == "ihc_hold") c.ihcHold = atof(v.c_str());
    else if (k == "overset_cubic") c.oversetCubic = atof(v.c_str());
    else if (k == "overset_holemask") c.oversetHoleMask = atoi(v.c_str());
    else if (k == "overset_conservative") c.oversetConservative = atoi(v.c_str());
    else if (k == "overset_cleanpref") c.oversetCleanPref = atoi(v.c_str());
    else if (k == "restart") c.restartFile = v;
    else if (k == "aref") c.aref = atof(v.c_str());
    else if (k == "ngpu") c.ngpu = atoi(v.c_str());
    else if (k == "kep") c.kep = atoi(v.c_str());
    else if (k == "wd_update") c.wdUpdate = atoi(v.c_str());
    else if (k == "gpu_assembly") c.gpuAsm = atoi(v.c_str());
    else if (k == "amr") c.amr = atoi(v.c_str());
    else if (k == "amr_base") c.amrBase = atoi(v.c_str());
    else if (k == "brick") c.brick = atoi(v.c_str());
    else if (k == "amr_levels") c.amrLevels = atoi(v.c_str());
    else if (k == "amr_thresh") c.amrThresh = atof(v.c_str());
    else if (k == "amr_coarsen") c.amrCoarsen = atof(v.c_str());
    else if (k == "nadapt") c.nadapt = atoi(v.c_str());
    else if (k == "max_bricks") c.maxBricks = atoi(v.c_str());
    else if (k == "forcing") {
      std::istringstream fs(v);
      // forcing = <blk> <x0> <x1> <amp> <freq> <beta> <rand>
      if (!(fs >> c.fBlk >> c.fX0 >> c.fX1 >> c.fAmp >> c.fFreq >> c.fBeta >> c.fRand)) {
        fprintf(stderr, "forcing = <blk> <x0> <x1> <amp> <freq> <beta> <rand>\n"); exit(1);
      }
    }
    else if (k == "avg_start") c.avgStart = atoi(v.c_str());
    else if (k == "cf_blk") c.cfBlk = atoi(v.c_str());
    else if (k == "twall") c.twall = atof(v.c_str());
    else if (k == "shock_sensor") c.shockSensor = atoi(v.c_str());
    else if (k == "shock_thresh") c.shockThr = atof(v.c_str());
    else if (k == "wall_out") c.wallOut = atoi(v.c_str());
    else if (k == "real_gas") c.realGas = atoi(v.c_str());
    else if (k == "theta_vib") c.thetaVib = atof(v.c_str());
    else if (k == "adjoint") c.adjoint = atoi(v.c_str());
    else if (k == "beta_file") c.betaFile = v;
    else if (k == "objective") c.objMode = v;
    else if (k == "obj_target") c.objTarget = atof(v.c_str());
    else if (k == "obj_ref") c.objRef = v;
    else if (k == "cf_target_out") c.cfTargetOut = v;
    else if (k == "beta_reg") c.betaReg = atof(v.c_str());
    else if (k == "fiml") c.fiml = atoi(v.c_str());
    else if (k == "fiml_step") c.fimlStep = atof(v.c_str());
    else if (k == "mf_adjoint") c.mfAdjoint = atoi(v.c_str());
    else if (k == "sa_check") c.saCheck = atoi(v.c_str());
    else if (k == "fd_amp") c.fdAmp = atof(v.c_str());
    else if (k == "vol_floor") c.volFloor = atof(v.c_str());
    else if (k == "mesh_sens") c.meshSens = atoi(v.c_str());
    else if (k == "sens_eps") c.sensEps = atof(v.c_str());
    else if (k == "sens_p") c.sensP = atoi(v.c_str());
    else if (k == "ffd") c.ffd = atoi(v.c_str());
    else if (k == "ffd_box") sscanf(v.c_str(), "%f %f %f %f %f %f", &c.ffdBox[0],&c.ffdBox[1],&c.ffdBox[2],&c.ffdBox[3],&c.ffdBox[4],&c.ffdBox[5]);
    else if (k == "ffd_nx") c.ffdNx = atoi(v.c_str());
    else if (k == "ffd_ny") c.ffdNy = atoi(v.c_str());
    else if (k == "ffd_nz") c.ffdNz = atoi(v.c_str());
    else if (k == "ffd_opt") c.ffdOpt = atoi(v.c_str());
    else if (k == "ffd_step") c.ffdStep = atof(v.c_str());
    else if (k == "obj_raw") c.objRaw = atoi(v.c_str());
    else if (k == "ffd_eval") c.ffdEval = atoi(v.c_str());
    else if (k == "design_in") c.designIn = v;
    else if (k == "design_out") c.designOut = v;
    else if (k == "cuad_check") c.cuadCheck = atoi(v.c_str());
    else if (k == "cuad_jac") c.cuadJac = atoi(v.c_str());
    else if (k == "adj_ad") c.adjAD = atoi(v.c_str());
    else if (k == "adj_bcgeom") c.adjBCgeom = atoi(v.c_str());
    else if (k == "ffd_noadj") c.ffdNoAdj = atoi(v.c_str());
    else if (k == "adj_fixedpoint") c.adjFixedPoint = atoi(v.c_str());
    else if (k == "adj_omega") c.adjOmega = atof(v.c_str());
    else if (k == "adj_petsc") c.adjPetsc = atoi(v.c_str());
    else if (k == "adj_ilu") c.adjIlu = atoi(v.c_str());
    else if (k == "adj_seam") c.adjSeam = atoi(v.c_str());
    else if (k == "sa_bcm") c.saBCM = atoi(v.c_str());
    else if (k == "tu_inf") c.tuInf = atof(v.c_str());
    // ---- Euler-Lagrange particle tracking ----
    else if (k == "particles") {   // particles = <count> <diameter> <rho_p> [Tp0]
      std::istringstream ps(v); ps >> c.nPart >> c.partDia >> c.partRho; ps >> c.partTp0;
    }
    else if (k == "part_inject") { std::istringstream ps(v);   // x0 y0 z0 x1 y1 z1
      for (int m=0;m<6;m++) ps >> c.partInj[m]; }
    else if (k == "part_vel") { std::istringstream ps(v); ps >> c.partVel[0] >> c.partVel[1] >> c.partVel[2]; c.partVelSet = 1; }
    else if (k == "part_time") { std::istringstream ps(v); ps >> c.partSteps >> c.partDt >> c.partSub; }
    else if (k == "part_heat") c.partHeat = atoi(v.c_str());
    else if (k == "part_out") c.partOut = v;
    else if (k == "part_out_every") c.partOutEvery = atoi(v.c_str());
    else if (k == "part_wall") { std::istringstream ps(v); ps >> c.partEn >> c.partEt >> c.partVcrit; c.partWall = 1; }
    else if (k == "part_npp") c.partNpp = atof(v.c_str());
    else if (k == "part_2way") c.part2way = atoi(v.c_str());
    else if (k == "rotate") {
      std::istringstream rs(v);
      std::array<double,8> r{};
      if (!(rs >> r[0] >> r[1] >> r[2] >> r[3] >> r[4] >> r[5] >> r[6] >> r[7])) {
        fprintf(stderr, "rotate = <blk> <omega> <cx> <cy> <cz> <ax> <ay> <az>\n"); exit(1);
      }
      c.rot.push_back(r);
    }
    else fprintf(stderr, "warning: unknown config key '%s'\n", k.c_str());
  }
  if (c.order != 1 && c.order != 2 && c.order != 3 && c.order != 5) { fprintf(stderr, "order must be 1,2,3,5\n"); exit(1); }
  if (!c.viscous) c.turb = TURB_NONE;
}

// ---------------------------------------------------------------- grid (Plot3D nodes, multiblock, i fastest)
void readGrid(Sim& s) {
  const Cfg& c = s.cfg;
  int nb = 0;
  std::vector<int> dims;
  std::vector<std::vector<double>> tx, ty, tz;   // temp per-block coords

  if (c.gridBinary) {
    FILE* fp = fopen(c.gridFile.c_str(), "rb");
    if (!fp) { fprintf(stderr, "cannot open grid %s\n", c.gridFile.c_str()); exit(1); }
    if (fread(&nb, 4, 1, fp) != 1) { fprintf(stderr, "bad grid file\n"); exit(1); }
    dims.resize(3 * nb);
    if (fread(dims.data(), 4, 3 * nb, fp) != (size_t)(3 * nb)) { fprintf(stderr, "bad grid dims\n"); exit(1); }
    tx.resize(nb); ty.resize(nb); tz.resize(nb);
    for (int b = 0; b < nb; b++) {
      long n = (long)dims[3*b] * dims[3*b+1] * dims[3*b+2];
      tx[b].resize(n); ty[b].resize(n); tz[b].resize(n);
      if (fread(tx[b].data(), 8, n, fp) != (size_t)n ||
          fread(ty[b].data(), 8, n, fp) != (size_t)n ||
          fread(tz[b].data(), 8, n, fp) != (size_t)n) { fprintf(stderr, "grid read error blk %d\n", b); exit(1); }
    }
    fclose(fp);
  } else {
    std::ifstream in(c.gridFile);
    if (!in) { fprintf(stderr, "cannot open grid %s\n", c.gridFile.c_str()); exit(1); }
    in >> nb; dims.resize(3 * nb);
    for (int i = 0; i < 3 * nb; i++) in >> dims[i];
    tx.resize(nb); ty.resize(nb); tz.resize(nb);
    for (int b = 0; b < nb; b++) {
      long n = (long)dims[3*b] * dims[3*b+1] * dims[3*b+2];
      tx[b].resize(n); ty[b].resize(n); tz[b].resize(n);
      for (long p = 0; p < n; p++) in >> tx[b][p];
      for (long p = 0; p < n; p++) in >> ty[b][p];
      for (long p = 0; p < n; p++) in >> tz[b][p];
    }
  }

  // ---- device assignment: greedy by cell count
  int avail = 1;
  cudaGetDeviceCount(&avail);
  s.ndev = std::min(std::max(1, (c.ngpu > 0) ? std::min(c.ngpu, avail) : avail), nb);
  std::vector<long> load(s.ndev, 0);
  std::vector<int> orderIdx(nb);
  for (int b = 0; b < nb; b++) orderIdx[b] = b;
  std::sort(orderIdx.begin(), orderIdx.end(), [&](int a, int b2) {
    long ca = (long)(dims[3*a]-1)*(dims[3*a+1]-1)*(dims[3*a+2]-1);
    long cb = (long)(dims[3*b2]-1)*(dims[3*b2+1]-1)*(dims[3*b2+2]-1);
    return ca > cb;
  });
  s.blk.resize(nb);
  for (int oi = 0; oi < nb; oi++) {
    int b = orderIdx[oi];
    int d = 0;
    for (int m = 1; m < s.ndev; m++) if (load[m] < load[d]) d = m;
    s.blk[b].dev = d;
    load[d] += (long)(dims[3*b]-1)*(dims[3*b+1]-1)*(dims[3*b+2]-1);
  }

  // ---- offsets (device-local), device-major host layout
  s.dev.resize(s.ndev);
  s.devCellBase.assign(s.ndev, 0);
  s.devNodeBase.assign(s.ndev, 0);
  for (int b = 0; b < nb; b++) {
    Blk& B = s.blk[b];
    B.niN = dims[3*b]; B.njN = dims[3*b+1]; B.nkN = dims[3*b+2];
    B.ni = B.niN - 1; B.nj = B.njN - 1; B.nk = B.nkN - 1;
    B.nit = B.ni + 2*NG; B.njt = B.nj + 2*NG; B.nkt = B.nk + 2*NG;
    B.ncT = (long)B.nit * B.njt * B.nkt;
    B.coff = s.dev[B.dev].totC; B.noff = s.dev[B.dev].totN;
    s.dev[B.dev].totC += B.ncT;
    s.dev[B.dev].totN += (long)B.niN * B.njN * B.nkN;
  }
  s.totC = s.totN = 0;
  for (int d = 0; d < s.ndev; d++) {
    s.devCellBase[d] = s.totC; s.devNodeBase[d] = s.totN;
    s.totC += s.dev[d].totC; s.totN += s.dev[d].totN;
  }
  s.hx.resize(s.totN); s.hy.resize(s.totN); s.hz.resize(s.totN);
  for (int b = 0; b < nb; b++) {
    const Blk& B = s.blk[b];
    long o = s.devNodeBase[B.dev] + B.noff;
    long n = (long)B.niN * B.njN * B.nkN;
    for (long p = 0; p < n; p++) {
      s.hx[o + p] = (float)tx[b][p]; s.hy[o + p] = (float)ty[b][p]; s.hz[o + p] = (float)tz[b][p];
    }
  }
  long realCells = 0;
  for (auto& B : s.blk) realCells += (long)B.ni * B.nj * B.nk;
  printf("grid: %d blocks, %ld cells, %d GPU(s)", nb, realCells, s.ndev);
  for (int d = 0; d < s.ndev; d++) printf("  [dev%d: %ld]", d, load[d]);
  printf("\n");
}

// ---------------------------------------------------------------- BC file
void readBC(Sim& s) {
  std::ifstream in(s.cfg.bcFile);
  if (!in) { fprintf(stderr, "cannot open bc %s\n", s.cfg.bcFile.c_str()); exit(1); }
  std::map<std::string, int> fm = {{"imin",0},{"imax",1},{"jmin",2},{"jmax",3},{"kmin",4},{"kmax",5}};
  std::map<std::string, int> tm = {{"wall",BC_WALL},{"symmetry",BC_SYMM},{"farfield",BC_FARF},
                                   {"extrapolate",BC_EXTRAP},{"overset",BC_OVERSET},{"match",BC_MATCH},
                                   {"supersonic_inflow",BC_SUPINF},{"supersonic_outflow",BC_SUPOUT},
                                   {"slip_wall",BC_SLIPWALL},{"pressure_outlet",BC_PRESOUT},
                                   {"velocity_inlet",BC_VELIN}};
  std::string line;
  while (std::getline(in, line)) {
    size_t h = line.find('#'); if (h != std::string::npos) line = line.substr(0, h);
    std::istringstream ss(line);
    Patch p{}; std::string fs, ts;
    if (!(ss >> p.blk >> fs >> p.a0 >> p.a1 >> p.b0 >> p.b1 >> ts)) continue;
    if (!fm.count(fs) || !tm.count(ts)) { fprintf(stderr, "bad bc line: %s\n", line.c_str()); exit(1); }
    p.face = fm[fs]; p.type = tm[ts];
    int hasT = 0, ta = 1, tb = 2, da0 = 0, db0 = 0;
    if (p.type == BC_MATCH) {
      std::string dfs;
      if (!(ss >> p.donorBlk >> dfs) || !fm.count(dfs)) { fprintf(stderr, "match needs donor: %s\n", line.c_str()); exit(1); }
      p.donorFace = fm[dfs];
      if (ss >> ta >> tb >> da0 >> db0) {   // optional transform (da0/db0 1-based)
        hasT = 1;
        if (abs(ta) < 1 || abs(ta) > 2 || abs(tb) < 1 || abs(tb) > 2 || abs(ta) == abs(tb)) {
          fprintf(stderr, "match transform: ta/tb must be +-1/+-2 and distinct: %s\n", line.c_str()); exit(1);
        }
      } else if (p.face / 2 != p.donorFace / 2) {
        fprintf(stderr, "match across different face directions needs explicit transform "
                        "(ta tb da0 db0): %s\n", line.c_str()); exit(1);
      }
    }
    const Blk& B = s.blk[p.blk];
    int na, nb2;
    if (p.face < 2) { na = B.nj; nb2 = B.nk; } else if (p.face < 4) { na = B.nk; nb2 = B.ni; }
    else { na = B.ni; nb2 = B.nj; }
    if (p.a0 == 0 && p.a1 == 0) { p.a0 = 1; p.a1 = na; }
    if (p.b0 == 0 && p.b1 == 0) { p.b0 = 1; p.b1 = nb2; }
    p.a0--; p.a1--; p.b0--; p.b1--;
    p.ta = ta; p.tb = tb;
    p.da0 = hasT ? da0 - 1 : p.a0;   // 0-based donor coords of receiver (a0,b0)
    p.db0 = hasT ? db0 - 1 : p.b0;
    s.patch.push_back(p);
  }
  printf("bc: %zu patches\n", s.patch.size());
}

// ---------------------------------------------------------------- output (VTK .vts / .vtp, binary)
// VTK inline base64 binary (UNcompressed): DataArray content = base64( UInt64 byteCount || raw data ).
// Pure ASCII (no raw bytes in the XML) so every VTK/ParaView build parses it -- unlike the older
// encoding="raw" appended form which some ParaView parsers reject.
static std::string base64enc(const unsigned char* d, size_t n) {
  static const char T[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string o; o.reserve((n + 2) / 3 * 4);
  for (size_t i = 0; i < n; i += 3) {
    unsigned x = (unsigned)d[i] << 16;
    if (i + 1 < n) x |= (unsigned)d[i+1] << 8;
    if (i + 2 < n) x |= (unsigned)d[i+2];
    o += T[(x>>18)&63]; o += T[(x>>12)&63];
    o += (i+1 < n) ? T[(x>>6)&63] : '=';
    o += (i+2 < n) ? T[x&63]      : '=';
  }
  return o;
}
// write one Float32 DataArray inline as base64 binary (name=nullptr for the Points array)
static void writeArrB64(FILE* fp, const char* name, int ncomp, const float* d, long ntuple) {
  long nf = (long)ncomp * ntuple;
  std::vector<unsigned char> raw(8 + (size_t)nf * 4);
  unsigned long long nb = (unsigned long long)nf * 4;
  memcpy(raw.data(), &nb, 8);
  memcpy(raw.data() + 8, d, (size_t)nf * 4);
  std::string s = base64enc(raw.data(), raw.size());
  fprintf(fp, "<DataArray type=\"Float32\"");
  if (name) fprintf(fp, " Name=\"%s\"", name);
  if (ncomp > 1) fprintf(fp, " NumberOfComponents=\"%d\"", ncomp);
  fprintf(fp, " format=\"binary\">\n%s\n</DataArray>\n", s.c_str());
}

static void writeVTS(Sim& s, int b, const std::vector<float>& hw,
                     const std::vector<char>& hib, const std::vector<float>& hwd,
                     const std::vector<float>& hvort, const std::vector<float>& hq, const char* fn) {
  const Blk& B = s.blk[b];
  FILE* fp = fopen(fn, "wb");
  if (!fp) { fprintf(stderr, "cannot write %s\n", fn); return; }
  long nc = (long)B.ni * B.nj * B.nk, nn = (long)B.niN * B.njN * B.nkN;
  long cw = 6 * s.devCellBase[B.dev] + (long)NV * B.coff;   // base into hw
  long cs = s.devCellBase[B.dev] + B.coff;                  // base into hib/hwd/hvort/hq
  const int NARR = 10;
  const char* names[NARR] = {"rho","u","v","w","p","nut","iblank","wdist","vorticity","qcriterion"};
  fprintf(fp, "<VTKFile type=\"StructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n");
  fprintf(fp, "<StructuredGrid WholeExtent=\"0 %d 0 %d 0 %d\">\n<Piece Extent=\"0 %d 0 %d 0 %d\">\n",
          B.ni, B.nj, B.nk, B.ni, B.nj, B.nk);
  fprintf(fp, "<CellData>\n");
  std::vector<float> buf(nc);
  for (int v = 0; v < NARR; v++) {
    long p = 0;
    for (int k = 0; k < B.nk; k++) for (int j = 0; j < B.nj; j++) for (int i = 0; i < B.ni; i++) {
      long cell = cidx(B, i, j, k);
      buf[p++] = (v < 6) ? hw[cw + (long)v * B.ncT + cell]
               : (v == 6) ? (float)hib[cs + cell]
               : (v == 7) ? hwd[cs + cell]
               : (v == 8) ? hvort[cs + cell]
                          : hq[cs + cell];
    }
    writeArrB64(fp, names[v], 1, buf.data(), nc);
  }
  fprintf(fp, "</CellData>\n<Points>\n");
  std::vector<float> pts(nn * 3);
  const float *px = s.hostX(B), *py = s.hostY(B), *pz = s.hostZ(B);
  for (long p = 0; p < nn; p++) {
    pts[3*p] = px[B.noff + p]; pts[3*p+1] = py[B.noff + p]; pts[3*p+2] = pz[B.noff + p];
  }
  writeArrB64(fp, nullptr, 3, pts.data(), nn);
  fprintf(fp, "</Points>\n</Piece>\n</StructuredGrid>\n</VTKFile>\n");
  fclose(fp);
}

static void writeArrB64i64(FILE* fp, const char* name, const long long* d, long n) {
  std::vector<unsigned char> raw(8 + (size_t)n * 8);
  unsigned long long nb = (unsigned long long)n * 8;
  memcpy(raw.data(), &nb, 8); memcpy(raw.data() + 8, d, (size_t)n * 8);
  std::string s = base64enc(raw.data(), raw.size());
  fprintf(fp, "<DataArray type=\"Int64\" Name=\"%s\" format=\"binary\">\n%s\n</DataArray>\n", name, s.c_str());
}

// wall surface as a single .vtp (PolyData) with per-face Cp and Cf. Written alongside the
// volume .vts every save so the surface field is directly openable in ParaView.
static void writeSurface(Sim& s, int iter) {
  std::vector<float> pts, cp, cf;
  wallSurfaceData(s, pts, cp, cf);
  long nq = (long)cp.size();
  if (!nq) return;
  long np = 4 * nq;
  std::vector<long long> conn(np), offs(nq);
  for (long i = 0; i < np; i++) conn[i] = i;
  for (long q = 0; q < nq; q++) offs[q] = 4 * (q + 1);
  char fn[512]; snprintf(fn, 512, "%s_%06d_surf.vtp", s.cfg.outPrefix.c_str(), iter);
  FILE* fp = fopen(fn, "wb"); if (!fp) { fprintf(stderr, "cannot write %s\n", fn); return; }
  fprintf(fp, "<VTKFile type=\"PolyData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n");
  fprintf(fp, "<PolyData>\n<Piece NumberOfPoints=\"%ld\" NumberOfVerts=\"0\" NumberOfLines=\"0\" "
              "NumberOfStrips=\"0\" NumberOfPolys=\"%ld\">\n", np, nq);
  fprintf(fp, "<CellData Scalars=\"Cp\">\n");
  writeArrB64(fp, "Cp", 1, cp.data(), nq);
  writeArrB64(fp, "Cf", 1, cf.data(), nq);
  fprintf(fp, "</CellData>\n<Points>\n");
  writeArrB64(fp, nullptr, 3, pts.data(), np);
  fprintf(fp, "</Points>\n<Polys>\n");
  writeArrB64i64(fp, "connectivity", conn.data(), np);
  writeArrB64i64(fp, "offsets", offs.data(), nq);
  fprintf(fp, "</Polys>\n</Piece>\n</PolyData>\n</VTKFile>\n");
  fclose(fp);
  printf("wrote %s (%ld wall faces, Cp+Cf)\n", fn, nq);
}

void writeSolution(Sim& s, int iter) {
  if (s.amr.on) {   // brick node coordinates exist only on the device
    CUCHK(cudaSetDevice(0));
    CUCHK(cudaMemcpy(s.hx.data(), s.dev[0].x, s.totN * 4, cudaMemcpyDeviceToHost));
    CUCHK(cudaMemcpy(s.hy.data(), s.dev[0].y, s.totN * 4, cudaMemcpyDeviceToHost));
    CUCHK(cudaMemcpy(s.hz.data(), s.dev[0].z, s.totN * 4, cudaMemcpyDeviceToHost));
  }
  std::vector<float> hw((long)NV * s.totC);
  std::vector<char> hib(s.totC);
  std::vector<float> hwd(s.totC);
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    CUCHK(cudaMemcpy(hw.data() + 6*s.devCellBase[d], s.dev[d].w, (long)NV*s.dev[d].totC*4, cudaMemcpyDeviceToHost));
    CUCHK(cudaMemcpy(hib.data() + s.devCellBase[d], s.dev[d].ib, s.dev[d].totC, cudaMemcpyDeviceToHost));
    CUCHK(cudaMemcpy(hwd.data() + s.devCellBase[d], s.dev[d].wd, s.dev[d].totC*4, cudaMemcpyDeviceToHost));
  }
  std::vector<float> hvort, hq;
  computeVortQ(s, hvort, hq);   // vorticity magnitude + Q-criterion from current W
  char fn[512];
  for (size_t b = 0; b < s.blk.size(); b++) {
    snprintf(fn, 512, "%s_%06d_b%02zu.vts", s.cfg.outPrefix.c_str(), iter, b);
    writeVTS(s, (int)b, hw, hib, hwd, hvort, hq, fn);
  }
  snprintf(fn, 512, "%s_%06d.vtm", s.cfg.outPrefix.c_str(), iter);
  // .vts paths inside the .vtm must be relative to the .vtm's own directory,
  // so reference the basename of the output prefix only (not the full path)
  size_t slash = s.cfg.outPrefix.find_last_of('/');
  std::string base = (slash == std::string::npos) ? s.cfg.outPrefix : s.cfg.outPrefix.substr(slash + 1);
  FILE* fp = fopen(fn, "w");
  fprintf(fp, "<VTKFile type=\"vtkMultiBlockDataSet\" version=\"1.0\">\n<vtkMultiBlockDataSet>\n");
  for (size_t b = 0; b < s.blk.size(); b++)
    fprintf(fp, "<DataSet index=\"%zu\" file=\"%s_%06d_b%02zu.vts\"/>\n", b, base.c_str(), iter, b);
  fprintf(fp, "</vtkMultiBlockDataSet>\n</VTKFile>\n");
  fclose(fp);
  printf("wrote %s (t=%.4f)\n", fn, s.time);
  writeSurface(s, iter);   // wall surface (.vtp) with Cp + Cf alongside the volume
}

// ---------------------------------------------------------------- restart (raw Q, device-major)
void writeRestart(Sim& s, const char* f) {
  FILE* fp = fopen(f, "wb");
  long n = (long)NV * s.totC;
  fwrite(&n, 8, 1, fp);
  std::vector<float> hq;
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    hq.resize((long)NV * s.dev[d].totC);
    CUCHK(cudaMemcpy(hq.data(), s.dev[d].q, hq.size() * 4, cudaMemcpyDeviceToHost));
    fwrite(hq.data(), 4, hq.size(), fp);
  }
  fwrite(&s.time, 8, 1, fp);
  fclose(fp);
}
bool readRestart(Sim& s, const char* f) {
  FILE* fp = fopen(f, "rb"); if (!fp) return false;
  long n = 0;
  if (fread(&n, 8, 1, fp) != 1 || n != (long)NV * s.totC) { fclose(fp); return false; }
  std::vector<float> hq;
  for (int d = 0; d < s.ndev; d++) {
    hq.resize((long)NV * s.dev[d].totC);
    if (fread(hq.data(), 4, hq.size(), fp) != hq.size()) { fclose(fp); return false; }
    CUCHK(cudaSetDevice(d));
    CUCHK(cudaMemcpy(s.dev[d].q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
  }
  if (fread(&s.time, 8, 1, fp) != 1) s.time = 0.0;
  fclose(fp);
  return true;
}
