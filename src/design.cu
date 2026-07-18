// design.cu — geometric (shape) design chain for discrete-adjoint
// shape optimization.  The flow adjoint psi (solveAdjoint) is design-variable
// agnostic; here we add the GEOMETRIC half of the total derivative
//
//     dJ/dX = dJ/dX|_Q  +  psi^T dR/dX|_Q         (volume-mesh sensitivity)
//
// which, chained through mesh warping (dX_vol/dX_surf) and a parameterization
// (dX_surf/dD, e.g. an FFD lattice), yields dJ/dD for the optimizer.
//
// STAGE 1 (this file, so far): the volume-mesh sensitivity dJ/dX and a
// directional-derivative validation against re-solved finite differences,
// mirroring validateGradient() but perturbing the GRID instead of beta.
//
// Everything the residual sees geometrically is on-the-fly from node coordinates
// (metrics.cuh: face areas/centroids, cell volume, wall distance), so a node
// perturbation + geometry refresh + residual eval gives dR/dX to FD accuracy.
// FP32 metric-difference cancellation is controlled by scaling each node's
// perturbation to the LOCAL mesh spacing (per-node eps).
#include "common.h"
#include "metrics.cuh"
#include <vector>
#include <cmath>
#include <cstdio>
#include <unordered_map>

void syncState(Sim& s);
void buildJacobian(Sim& s);      // exact colored dR/dQ (adjoint.cu)
void computeDJDQ(Sim& s);        // dJ/dQ seed          (adjoint.cu)
extern bool gGeomQuiet;

// residual R(Q; X) with the cached geometry (volumes, wall distance) refreshed
// for the current node positions, then ghosts/primitives made consistent.
// gFreezeWd: when set, leave D.wd untouched -> the residual sees ONLY the local
// metric/volume geometry dependence (compact stencil, colorable). The non-local
// wall-distance dependence is then added analytically by wdSensX.
static bool gFreezeWd = false;
static void evalRgeom(Sim& s) {
  recomputeGeom(s);
  if (!gFreezeWd) computeWallDistance(s);
  syncState(s);
  computeRHS(s);
}

// per-node local mesh scale = min length of the (up to 6) edges meeting the node.
// Used to size the FP32-safe finite-difference step per node.
static void localScale(Sim& s, std::vector<float>& sc) {
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  long tot = (long)B.niN*B.njN*B.nkN;
  std::vector<float> x(D.totN), y(D.totN), z(D.totN);
  CUCHK(cudaMemcpy(x.data(), D.x, D.totN*4, cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(y.data(), D.y, D.totN*4, cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(z.data(), D.z, D.totN*4, cudaMemcpyDeviceToHost));
  sc.assign(tot, 1e30f);
  auto edge = [&](long a, long b){ float dx=x[a]-x[b],dy=y[a]-y[b],dz=z[a]-z[b];
                                   return sqrtf(dx*dx+dy*dy+dz*dz); };
  for (int k=0;k<B.nkN;k++) for (int j=0;j<B.njN;j++) for (int i=0;i<B.niN;i++) {
    long n = B.noff + nidx(B,i,j,k); float m = 1e30f;
    if (i+1<B.niN) m=fminf(m, edge(n, B.noff+nidx(B,i+1,j,k)));
    if (i-1>=0)    m=fminf(m, edge(n, B.noff+nidx(B,i-1,j,k)));
    if (j+1<B.njN) m=fminf(m, edge(n, B.noff+nidx(B,i,j+1,k)));
    if (j-1>=0)    m=fminf(m, edge(n, B.noff+nidx(B,i,j-1,k)));
    if (k+1<B.nkN) m=fminf(m, edge(n, B.noff+nidx(B,i,j,k+1)));
    if (k-1>=0)    m=fminf(m, edge(n, B.noff+nidx(B,i,j,k-1)));
    sc[nidx(B,i,j,k)] = (m<1e29f) ? m : 1.f;
  }
}

// unique color node in cell c's 1D influence window [c-4, c+5] matching residue r (mod P).
static inline int findColor(int c, int r, int P, int nN) {
  for (int n=c-4; n<=c+5; n++) { if (n<0||n>=nN) continue; if (((n%P)+P)%P==r) return n; }
  return -1;
}

// COINCIDENT nodes: on an O-grid the periodic seam nodes (i=0 and i=ni-1) sit at the
// SAME physical point. A single design point must move all its copies together, else
// a lone perturbation tears the seam and corrupts the sensitivity. rep[n] = the lowest
// node index sharing n's position; group[rep] lists all copies. Built by hashing the
// rounded coordinate.
static void buildCoincident(Sim& s, std::vector<long>& rep, std::vector<std::vector<long>>& group) {
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  long tot=(long)B.niN*B.njN*B.nkN;
  std::vector<float> hx(D.totN),hy(D.totN),hz(D.totN);
  CUCHK(cudaMemcpy(hx.data(),D.x,D.totN*4,cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(hy.data(),D.y,D.totN*4,cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(hz.data(),D.z,D.totN*4,cudaMemcpyDeviceToHost));
  rep.resize(tot); for(long n=0;n<tot;n++) rep[n]=n;
  std::unordered_map<long long,long> seen;
  auto key=[&](long n){ long long a=(long long)llround(hx[B.noff+n]*1e7),
    b=(long long)llround(hy[B.noff+n]*1e7), c=(long long)llround(hz[B.noff+n]*1e7);
    return (a*73856093LL) ^ (b*19349663LL) ^ (c*83492791LL); };
  for (long n=0;n<tot;n++){ long long k=key(n); auto it=seen.find(k);
    if(it==seen.end()) seen[k]=n; else rep[n]=it->second; }
  group.assign(tot,{});
  for (long n=0;n<tot;n++) group[rep[n]].push_back(n);
}

// ---- dJ/dX|_Q : objective's explicit geometry dependence (frozen flow) --------
// J depends on X only through wall geometry (face normals -> forces; wall-normal
// spacing -> Cf/qw/cp), so only near-wall nodes matter; perturb them one at a time.
static void objSensX(Sim& s, const std::vector<float>& sc, std::vector<double>& gJ) {
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  long tot = (long)B.niN*B.njN*B.nkN;
  gJ.assign(3*tot, 0.0);
  std::vector<char> mark(tot, 0);
  for (auto& P : s.patch) {
    if (P.type != BC_WALL && P.type != BC_SLIPWALL) continue;
    int dir=P.face/2, side=P.face%2, nm=(dir==0)?B.ni:(dir==1)?B.nj:B.nk;
    for (int b=P.b0;b<=P.b1+1;b++) for (int a=P.a0;a<=P.a1+1;a++) for (int L=0;L<=3;L++) {
      int mm = side ? nm-L : L, ii,jj,kk;
      if (dir==0){ ii=mm; jj=a; kk=b; } else if (dir==1){ ii=b; jj=mm; kk=a; } else { ii=a; jj=b; kk=mm; }
      if (ii<0||jj<0||kk<0||ii>=B.niN||jj>=B.njN||kk>=B.nkN) continue;
      mark[nidx(B,ii,jj,kk)] = 1;
    }
  }
  // coincident-node groups: move all copies of a physical point together (O-grid seam)
  std::vector<long> rep; std::vector<std::vector<long>> group;
  buildCoincident(s, rep, group);
  syncState(s);                       // primitives consistent with the frozen Q
  float* arr[3] = {D.x, D.y, D.z};
  for (long nd=0; nd<tot; nd++) {
    if (!mark[nd] || rep[nd]!=nd) continue;    // process each physical point once (rep)
    const std::vector<long>& g = group[nd];
    float eps = fmaxf(s.cfg.sensEps * sc[nd], 1e-9f);
    for (int d=0; d<3; d++) {
      std::vector<float> x0(g.size());
      for (size_t m=0;m<g.size();m++) CUCHK(cudaMemcpy(&x0[m], arr[d]+B.noff+g[m], 4, cudaMemcpyDeviceToHost));
      for (size_t m=0;m<g.size();m++){ float v=x0[m]+eps; CUCHK(cudaMemcpy(arr[d]+B.noff+g[m],&v,4,cudaMemcpyHostToDevice)); }
      double Jp = objective(s);
      for (size_t m=0;m<g.size();m++){ float v=x0[m]-eps; CUCHK(cudaMemcpy(arr[d]+B.noff+g[m],&v,4,cudaMemcpyHostToDevice)); }
      double Jm = objective(s);
      for (size_t m=0;m<g.size();m++) CUCHK(cudaMemcpy(arr[d]+B.noff+g[m],&x0[m],4,cudaMemcpyHostToDevice));
      gJ[d*tot+nd] = (Jp-Jm)/(2.0*eps);        // sensitivity of the physical point -> rep
    }
  }
}

// ---- psi^T dR/dX|_Q : residual's geometry sensitivity, colored FD --------------
static void resSensX(Sim& s, const std::vector<float>& psi, const std::vector<float>& sc,
                     std::vector<double>& gR) {
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  long tot = (long)B.niN*B.njN*B.nkN, o=(long)NV*B.coff;
  if (s.cfg.adjAD) {   // exact geometry-mode AD (no FP32 node-FD cancellation), flux+viscous
    void cuadResSensX_AD(Sim&, const std::vector<float>&, std::vector<double>&);
    cuadResSensX_AD(s, psi, gR); return;
  }
  gR.assign(3*tot, 0.0);
  int P = s.cfg.sensP;
  std::vector<float> Rp((long)NV*D.totC), Rm((long)NV*D.totC);
  float* arr[3] = {D.x, D.y, D.z};
  gGeomQuiet = true;
  gFreezeWd  = true;   // compact metric/volume part only; wall-distance term added by wdSensX
  if (P <= 1) {   // BRUTE FORCE (debug): perturb every node coord individually, no coloring
    for (int d=0; d<3; d++) {
      for (int k=0;k<B.nkN;k++) for (int j=0;j<B.njN;j++) for (int i=0;i<B.niN;i++) {
        long ng = nidx(B,i,j,k); float en = fmaxf(s.cfg.sensEps*sc[ng], 1e-9f);
        float x0; CUCHK(cudaMemcpy(&x0, arr[d]+B.noff+ng, 4, cudaMemcpyDeviceToHost));
        float v=x0+en; CUCHK(cudaMemcpy(arr[d]+B.noff+ng,&v,4,cudaMemcpyHostToDevice));
        evalRgeom(s); CUCHK(cudaMemcpy(Rp.data(),D.r,Rp.size()*4,cudaMemcpyDeviceToHost));
        v=x0-en; CUCHK(cudaMemcpy(arr[d]+B.noff+ng,&v,4,cudaMemcpyHostToDevice));
        evalRgeom(s); CUCHK(cudaMemcpy(Rm.data(),D.r,Rm.size()*4,cudaMemcpyDeviceToHost));
        CUCHK(cudaMemcpy(arr[d]+B.noff+ng,&x0,4,cudaMemcpyHostToDevice));
        double dot=0;
        for (int kk=0;kk<B.nk;kk++) for (int jj=0;jj<B.nj;jj++) for (int ii=0;ii<B.ni;ii++) {
          long cc=cidx(B,ii,jj,kk);
          for (int v2=0;v2<NV;v2++) dot += (double)psi[o+(long)v2*B.ncT+cc]*
              ((double)Rp[o+(long)v2*B.ncT+cc]-(double)Rm[o+(long)v2*B.ncT+cc]);
        }
        gR[d*tot+ng] = dot/(2.0*en);
      }
    }
    gGeomQuiet=false; gFreezeWd=false; evalRgeom(s); return;
  }
  for (int d=0; d<3; d++) {
    for (int cx=0;cx<P;cx++) for (int cy=0;cy<P;cy++) for (int cz=0;cz<P;cz++) {
      std::vector<long> nodes; std::vector<float> x0, eps;
      for (int k=0;k<B.nkN;k++) for (int j=0;j<B.njN;j++) for (int i=0;i<B.niN;i++)
        if (i%P==cx && j%P==cy && k%P==cz) {
          long ng = nidx(B,i,j,k);
          nodes.push_back(ng); eps.push_back(fmaxf(s.cfg.sensEps*sc[ng], 1e-9f));
        }
      if (nodes.empty()) continue;
      x0.resize(nodes.size());
      for (size_t m=0;m<nodes.size();m++) CUCHK(cudaMemcpy(&x0[m], arr[d]+B.noff+nodes[m], 4, cudaMemcpyDeviceToHost));
      for (size_t m=0;m<nodes.size();m++){ float v=x0[m]+eps[m]; CUCHK(cudaMemcpy(arr[d]+B.noff+nodes[m],&v,4,cudaMemcpyHostToDevice)); }
      evalRgeom(s); CUCHK(cudaMemcpy(Rp.data(), D.r, Rp.size()*4, cudaMemcpyDeviceToHost));
      for (size_t m=0;m<nodes.size();m++){ float v=x0[m]-eps[m]; CUCHK(cudaMemcpy(arr[d]+B.noff+nodes[m],&v,4,cudaMemcpyHostToDevice)); }
      evalRgeom(s); CUCHK(cudaMemcpy(Rm.data(), D.r, Rm.size()*4, cudaMemcpyDeviceToHost));
      for (size_t m=0;m<nodes.size();m++) CUCHK(cudaMemcpy(arr[d]+B.noff+nodes[m], &x0[m], 4, cudaMemcpyHostToDevice));
      // attribute: node->box. For each perturbed color node sum psi^T dR over the
      // cells in its influence box [n-W, n+W]. With W=(P-1)/2 the same-color boxes
      // tile the grid without overlap (P > 2W), so each cell's dR is counted once by
      // the color node that perturbed it -- exactly the brute-force contraction.
      int W = (P-1)/2;
      for (size_t m=0;m<nodes.size();m++) {
        long ng = nodes[m]; float en = eps[m];
        int ni=ng%B.niN, nj=(ng/B.niN)%B.njN, nk=ng/((long)B.niN*B.njN);
        int i0=std::max(0,ni-W), i1=std::min(B.ni-1,ni+W);
        int j0=std::max(0,nj-W), j1=std::min(B.nj-1,nj+W);
        int k0=std::max(0,nk-W), k1=std::min(B.nk-1,nk+W);
        double dot=0;
        for (int k=k0;k<=k1;k++) for (int j=j0;j<=j1;j++) for (int i=i0;i<=i1;i++) {
          long cc=cidx(B,i,j,k);
          for (int v=0;v<NV;v++) dot += (double)psi[o+(long)v*B.ncT+cc] *
                ((double)Rp[o+(long)v*B.ncT+cc]-(double)Rm[o+(long)v*B.ncT+cc]);
        }
        gR[d*tot+ng] += dot/(2.0*en);
      }
    }
  }
  gGeomQuiet = false; gFreezeWd = false;
  evalRgeom(s);   // restore base residual/state (recomputes wall distance)
}

// ---- wall-distance term : psi^T (dR/dwd)(dwd/dX) -------------------------------
// wd_c = |x_c - x_wf*| (nearest wall face). dR/dwd is diagonal (SA source uses the
// cell's own wd) -> one uniform-bump residual eval. dwd/dX is analytic and sparse:
// +u_c/8 on the cell's 8 nodes, -u_c/4 on the nearest wall face's 4 nodes.
struct WFace { double c[3]; long n[4]; };
static void buildWallFaces(const Blk& B, const std::vector<Patch>& patch,
                           const std::vector<float>& x, const std::vector<float>& y,
                           const std::vector<float>& z, std::vector<WFace>& wf) {
  for (const auto& P : patch) {
    if (P.type != BC_WALL) continue;
    int dir=P.face/2, side=P.face%2;
    int nN = (dir==0)?B.niN:(dir==1)?B.njN:B.nkN; int m = side ? nN-1 : 0;
    for (int b=P.b0;b<=P.b1;b++) for (int a=P.a0;a<=P.a1;a++) {
      WFace f; long nn[4]; const int dd[4][2]={{0,0},{1,0},{1,1},{0,1}};
      for (int t=0;t<4;t++) {
        int da=dd[t][0], db=dd[t][1], ii,jj,kk;
        if (dir==0){ ii=m; jj=a+da; kk=b+db; }
        else if (dir==1){ ii=b+db; jj=m; kk=a+da; }
        else { ii=a+da; jj=b+db; kk=m; }
        nn[t]=B.noff+nidx(B,ii,jj,kk);
      }
      f.c[0]=f.c[1]=f.c[2]=0;
      for (int t=0;t<4;t++){ f.n[t]=nn[t]; f.c[0]+=x[nn[t]]; f.c[1]+=y[nn[t]]; f.c[2]+=z[nn[t]]; }
      f.c[0]*=0.25; f.c[1]*=0.25; f.c[2]*=0.25;
      wf.push_back(f);
    }
  }
}

static void wdSensX(Sim& s, const std::vector<float>& psi, std::vector<double>& gWd) {
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  long tot=(long)B.niN*B.njN*B.nkN, o=(long)NV*B.coff;
  gWd.assign(3*tot, 0.0);
  std::vector<float> wd(D.totC); CUCHK(cudaMemcpy(wd.data(),D.wd,D.totC*4,cudaMemcpyDeviceToHost));
  const double delta=1e-3;
  // dR_c,5 / dwd_c : exact via cuad sa_source_d (wd_dot=1) when adj_ad, else FP32 bump FD.
  std::vector<float> dRdwdAD; bool useAD = s.cfg.adjAD;
  std::vector<float> R0((long)NV*D.totC), Rp((long)NV*D.totC);
  if (useAD) { void cuadSaDwd(Sim&, std::vector<float>&); cuadSaDwd(s, dRdwdAD); }
  else {
    syncState(s); computeRHS(s);
    CUCHK(cudaMemcpy(R0.data(),D.r,R0.size()*4,cudaMemcpyDeviceToHost));
    std::vector<float> wdb(D.totC); for(long c=0;c<D.totC;c++) wdb[c]=wd[c]*(float)(1.0+delta);
    CUCHK(cudaMemcpy(D.wd,wdb.data(),D.totC*4,cudaMemcpyHostToDevice));
    computeRHS(s);
    CUCHK(cudaMemcpy(Rp.data(),D.r,Rp.size()*4,cudaMemcpyDeviceToHost));
    CUCHK(cudaMemcpy(D.wd,wd.data(),D.totC*4,cudaMemcpyHostToDevice)); computeRHS(s);   // restore
  }
  // nodes + wall faces
  std::vector<float> hx(D.totN),hy(D.totN),hz(D.totN);
  CUCHK(cudaMemcpy(hx.data(),D.x,D.totN*4,cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(hy.data(),D.y,D.totN*4,cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(hz.data(),D.z,D.totN*4,cudaMemcpyDeviceToHost));
  std::vector<WFace> wf; buildWallFaces(B, s.patch, hx, hy, hz, wf);
  if (wf.empty()) return;
  for (int k=0;k<B.nk;k++) for (int j=0;j<B.nj;j++) for (int i=0;i<B.ni;i++) {
    long cc=cidx(B,i,j,k);
    double xc[3]={0,0,0}; long q8[8]; int qn=0;
    for (int dk=0;dk<2;dk++) for (int dj=0;dj<2;dj++) for (int di=0;di<2;di++) {
      long p=B.noff+nidx(B,i+di,j+dj,k+dk); q8[qn++]=p; xc[0]+=hx[p]; xc[1]+=hy[p]; xc[2]+=hz[p];
    }
    xc[0]*=0.125; xc[1]*=0.125; xc[2]*=0.125;
    // nearest wall face
    int best=0; double bd=1e300;
    for (size_t f=0;f<wf.size();f++){ double dx=xc[0]-wf[f].c[0],dy=xc[1]-wf[f].c[1],dz=xc[2]-wf[f].c[2];
      double d2=dx*dx+dy*dy+dz*dz; if(d2<bd){bd=d2;best=(int)f;} }
    double dxv=xc[0]-wf[best].c[0], dyv=xc[1]-wf[best].c[1], dzv=xc[2]-wf[best].c[2];
    double dist=sqrt(bd); if(dist<1e-30) continue;
    double u[3]={dxv/dist,dyv/dist,dzv/dist};
    double wdc=fmax((double)wd[cc],1e-30);
    double dRdwd = useAD ? (double)dRdwdAD[B.coff+cc]
                         : ((double)Rp[o+5*B.ncT+cc]-(double)R0[o+5*B.ncT+cc])/(wdc*delta);
    double sc = (double)psi[o+5*B.ncT+cc]*dRdwd;
    long tg;
    for (int t=0;t<8;t++){ tg=q8[t]; for(int d=0;d<3;d++) gWd[d*tot+tg] += sc*u[d]/8.0; }
    for (int t=0;t<4;t++){ tg=wf[best].n[t]; for(int d=0;d<3;d++) gWd[d*tot+tg] += -sc*u[d]/4.0; }
  }
}

// dJ/dX = dJ/dX|_Q + psi^T dR/dX|_Q  (requires D.psi already solved) --------------
void meshSensitivity(Sim& s, std::vector<double>& gX) {
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  long tot = (long)B.niN*B.njN*B.nkN;
  std::vector<float> sc; localScale(s, sc);
  std::vector<float> psi((long)NV*D.totC);
  CUCHK(cudaMemcpy(psi.data(), D.psi, psi.size()*4, cudaMemcpyDeviceToHost));
  std::vector<double> gJ, gR, gW;
  objSensX(s, sc, gJ);           // dJ/dX|_Q
  resSensX(s, psi, sc, gR);      // psi^T dR/dX|_{wd frozen}  (compact, colored)
  wdSensX(s, psi, gW);           // psi^T (dR/dwd)(dwd/dX)    (wall-distance term)
  gX.assign(3*tot, 0.0);
  for (long i=0;i<3*tot;i++) gX[i] = gJ[i] + gR[i] + gW[i];
}

// ============================================================ Stage-1 validation
// dJ/dX vs re-solved finite differences along a smooth node-displacement field
// (dot-product test), mirroring validateGradient() for beta.
void validateMeshSensitivity(Sim& s) {
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  long tot = (long)B.niN*B.njN*B.nkN;
  printf("=== shape-adjoint stage 1: volume mesh sensitivity dJ/dX vs FD ===\n");
  runForward(s, s.cfg.niter, true);
  if (!s.cfg.mfAdjoint) buildJacobian(s);
  double J0 = objective(s);
  printf("  J0 = %.8e\n", J0);
  computeDJDQ(s);
  solveAdjoint(s);
  std::vector<float> sc; localScale(s, sc);
  std::vector<float> psi((long)NV*D.totC);
  CUCHK(cudaMemcpy(psi.data(), D.psi, psi.size()*4, cudaMemcpyDeviceToHost));
  std::vector<double> gJ, gR, gW, gX(3*tot);
  objSensX(s, sc, gJ);           // dJ/dX|_Q   (explicit objective geometry term)
  resSensX(s, psi, sc, gR);      // psi^T dR/dX|_{wd frozen}  (compact metric/volume)
  wdSensX(s, psi, gW);           // psi^T (dR/dwd)(dwd/dX)    (wall-distance term)
  for (long i=0;i<3*tot;i++) gX[i] = gJ[i] + gR[i] + gW[i];

  // base node positions
  std::vector<float> x0(D.totN), y0(D.totN), z0(D.totN);
  CUCHK(cudaMemcpy(x0.data(), D.x, D.totN*4, cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(y0.data(), D.y, D.totN*4, cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(z0.data(), D.z, D.totN*4, cudaMemcpyDeviceToHost));

  // smooth y-displacement field ~unit max at the wall, decaying outward along the
  // wall-normal grid layers so near-wall cells are not tangled:
  //   dY = exp(-((x-xc)/Lx)^2) * exp(-layer/Ldec)
  // The wall-normal axis is DETECTED from the wall patch (kmin for an O-grid airfoil,
  // jmin for a flat plate), so this is topology-agnostic.
  int wdir=-1, wside=0;
  for (auto& P : s.patch) if (P.type==BC_WALL) { wdir=P.face/2; wside=P.face%2; break; }
  if (wdir<0) { printf("  no wall patch — cannot orient validation field\n"); return; }
  int nWN = (wdir==0)?B.niN:(wdir==1)?B.njN:B.nkN;
  int Ldec = std::max(2, nWN/4);
  double xmin=1e30,xmax=-1e30;
  for (int k=0;k<B.nkN;k++) for (int j=0;j<B.njN;j++) for (int i=0;i<B.niN;i++) {
    long n=B.noff+nidx(B,i,j,k); xmin=fmin(xmin,x0[n]); xmax=fmax(xmax,x0[n]);
  }
  double xc=0.5*(xmin+xmax), Lx=0.15*(xmax-xmin);
  std::vector<float> fld(tot, 0.f);
  double gpred=0.0, gpredJ=0.0, gpredR=0.0, gpredW=0.0;
  for (int k=0;k<B.nkN;k++) for (int j=0;j<B.njN;j++) for (int i=0;i<B.niN;i++) {
    long n=B.noff+nidx(B,i,j,k), ng=nidx(B,i,j,k);
    int idx=(wdir==0)?i:(wdir==1)?j:k;
    int layer = wside ? (nWN-1-idx) : idx;
    double dx=(x0[n]-xc)/Lx;
    float f = (float)(exp(-dx*dx)*exp(-(double)layer/Ldec));
    fld[ng] = f;
    gpredJ += gJ[1*tot+ng]*(double)f;                  // y-component only
    gpredR += gR[1*tot+ng]*(double)f;
    gpredW += gW[1*tot+ng]*(double)f;
  }
  gpred = gpredJ + gpredR + gpredW;
  const double a = s.cfg.fdAmp;

  // (A) FROZEN-Q check of the explicit term: move nodes +/-a*fld, recompute J with the
  // flow FROZEN (no re-solve) -> should match gpredJ (validates objSensX in isolation).
  auto setY = [&](double amp){
    std::vector<float> yy = y0;
    for (int k=0;k<B.nkN;k++) for (int j=0;j<B.njN;j++) for (int i=0;i<B.niN;i++)
      { long n=B.noff+nidx(B,i,j,k); yy[n]=y0[n]+(float)(amp*fld[nidx(B,i,j,k)]); }
    CUCHK(cudaMemcpy(D.y, yy.data(), D.totN*4, cudaMemcpyHostToDevice));
  };
  syncState(s);
  setY(+a); double JfP=objective(s);
  setY(-a); double JfM=objective(s);
  setY(0);  recomputeGeom(s); computeWallDistance(s); syncState(s);
  double gJfd=(JfP-JfM)/(2.0*a);
  printf("  explicit dJ/dX|_Q : adjoint(objSensX) %+.6e   frozen-Q FD %+.6e   rel.err %.2e\n",
         gpredJ, gJfd, fabs(gpredJ-gJfd)/(fabs(gJfd)+1e-300));
  printf("  psi^T dR/dX  compact(metric/vol) %+.6e  +  wall-dist %+.6e\n", gpredR, gpredW);
  printf("  gpred total (objSens + resSens + wdSens) = %+.6e\n", gpred);
  auto applyField = [&](double amp){
    std::vector<float> yy = y0;
    for (int k=0;k<B.nkN;k++) for (int j=0;j<B.njN;j++) for (int i=0;i<B.niN;i++) {
      long n=B.noff+nidx(B,i,j,k); yy[n] = y0[n] + (float)(amp*fld[nidx(B,i,j,k)]);
    }
    CUCHK(cudaMemcpy(D.y, yy.data(), D.totN*4, cudaMemcpyHostToDevice));
    recomputeGeom(s); computeWallDistance(s); syncState(s);
  };
  applyField(+a); runForward(s, s.cfg.niter, false); double Jp = objective(s);
  applyField(-a); runForward(s, s.cfg.niter, false); double Jm = objective(s);
  // restore base geometry + state
  CUCHK(cudaMemcpy(D.x, x0.data(), D.totN*4, cudaMemcpyHostToDevice));
  CUCHK(cudaMemcpy(D.y, y0.data(), D.totN*4, cudaMemcpyHostToDevice));
  CUCHK(cudaMemcpy(D.z, z0.data(), D.totN*4, cudaMemcpyHostToDevice));
  recomputeGeom(s); computeWallDistance(s); syncState(s);
  runForward(s, s.cfg.niter, false);

  double gFD = (Jp-Jm)/(2.0*a);
  double re = fabs(gpred-gFD)/(fabs(gFD)+1e-300);
  printf("  directional derivative:  adjoint %+.6e   FD %+.6e   rel.err %.2e  %s\n",
         gpred, gFD, re, re<0.05?"[PASS]":"[check]");
  printf("    (J+ %.8e  J- %.8e  J0 %.8e  fd_amp %.3g  sens_eps %.2g  sens_p %d)\n",
         Jp, Jm, J0, a, s.cfg.sensEps, s.cfg.sensP);
}

// ============================================================ Stage 2: FFD chain
// A control-point lattice encloses the near field. Each node inside the box gets a
// y-displacement  dy(node) = sum_ijk B_i(u) B_j(v) B_k(w) * D_ijk  (Bernstein FFD of
// the DISPLACEMENT field; D_ijk = control-point y-displacements = design variables).
// Then dJ/dD_ijk = sum_{nodes in box} B_i(u)B_j(v)B_k(w) * gX[y,node].  Chaining the
// Stage-1 mesh sensitivity gX gives the design gradient with no separate warp: the
// Bernstein interpolation IS a smooth warp of the embedded volume (far field fixed).
static inline double bern(int n, int i, double t) {   // Bernstein B_i^n(t), 0<=t<=1
  // C(n,i) t^i (1-t)^(n-i)
  double c=1; for (int k=0;k<i;k++) c = c*(n-k)/(k+1);
  return c*pow(t,i)*pow(1.0-t,n-i);
}
struct FFDmap { std::vector<long> node; std::vector<float> u,v,w; };  // in-box nodes + params

static void ffdSetup(Sim& s, FFDmap& F) {
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  const float* bx = s.cfg.ffdBox;
  std::vector<float> hx(D.totN),hy(D.totN),hz(D.totN);
  CUCHK(cudaMemcpy(hx.data(),D.x,D.totN*4,cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(hy.data(),D.y,D.totN*4,cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(hz.data(),D.z,D.totN*4,cudaMemcpyDeviceToHost));
  double Lx=bx[1]-bx[0], Ly=bx[3]-bx[2], Lz=bx[5]-bx[4];
  for (int k=0;k<B.nkN;k++) for (int j=0;j<B.njN;j++) for (int i=0;i<B.niN;i++) {
    long n=B.noff+nidx(B,i,j,k);
    double u=(hx[n]-bx[0])/Lx, v=(hy[n]-bx[2])/Ly, w=(Lz>1e-12)?(hz[n]-bx[4])/Lz:0.0;
    if (u<0||u>1||v<0||v>1||(Lz>1e-12&&(w<0||w>1))) continue;   // outside box -> fixed
    F.node.push_back(nidx(B,i,j,k)); F.u.push_back((float)u); F.v.push_back((float)v); F.w.push_back((float)(Lz>1e-12?w:0.0));
  }
}

// dJ/dD_ijk = sum_nodes B_ijk(node) * gX_y(node)
static void ffdGradient(Sim& s, const FFDmap& F, const std::vector<double>& gX, std::vector<double>& gD) {
  const Blk& B = s.blk[0]; long tot=(long)B.niN*B.njN*B.nkN;
  int nx=s.cfg.ffdNx, ny=s.cfg.ffdNy, nz=s.cfg.ffdNz;
  gD.assign((long)nx*ny*nz, 0.0);
  for (size_t m=0;m<F.node.size();m++) {
    double gy = gX[1*tot + F.node[m]];
    for (int i=0;i<nx;i++){ double bi=bern(nx-1,i,F.u[m]);
      for (int j=0;j<ny;j++){ double bj=bern(ny-1,j,F.v[m]);
        for (int k=0;k<nz;k++){ double bk=bern(nz-1,k,F.w[m]);
          gD[(long)(k*ny+j)*nx+i] += bi*bj*bk*gy; } } }
  }
}

// apply y-displacement field for design vector D (device nodes updated)
static void ffdApplyY(Sim& s, const FFDmap& F, const std::vector<double>& D,
                      const std::vector<float>& y0) {
  const Blk& B = s.blk[0]; DevMem& Dv = s.dev[0];
  int nx=s.cfg.ffdNx, ny=s.cfg.ffdNy, nz=s.cfg.ffdNz;
  std::vector<float> yy = y0;
  for (size_t m=0;m<F.node.size();m++) {
    double dy=0;
    for (int i=0;i<nx;i++){ double bi=bern(nx-1,i,F.u[m]);
      for (int j=0;j<ny;j++){ double bj=bern(ny-1,j,F.v[m]);
        for (int k=0;k<nz;k++){ double bk=bern(nz-1,k,F.w[m]);
          dy += bi*bj*bk*D[(long)(k*ny+j)*nx+i]; } } }
    yy[B.noff+F.node[m]] = y0[B.noff+F.node[m]] + (float)dy;
  }
  CUCHK(cudaMemcpy(Dv.y, yy.data(), Dv.totN*4, cudaMemcpyHostToDevice));
}

void validateFFDGradient(Sim& s) {
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  int nx=s.cfg.ffdNx, ny=s.cfg.ffdNy, nz=s.cfg.ffdNz; long nd=(long)nx*ny*nz;
  printf("=== shape-adjoint stage 2: FFD design gradient dJ/dD vs FD ===\n");
  printf("  FFD box [%.3g,%.3g]x[%.3g,%.3g]x[%.3g,%.3g]  lattice %dx%dx%d = %ld dv\n",
         s.cfg.ffdBox[0],s.cfg.ffdBox[1],s.cfg.ffdBox[2],s.cfg.ffdBox[3],s.cfg.ffdBox[4],s.cfg.ffdBox[5],nx,ny,nz,nd);
  runForward(s, s.cfg.niter, true);
  if (!s.cfg.mfAdjoint) buildJacobian(s);
  double J0 = objective(s); printf("  J0 = %.8e\n", J0);
  computeDJDQ(s); solveAdjoint(s);
  std::vector<double> gX; meshSensitivity(s, gX);
  FFDmap F; ffdSetup(s, F);
  printf("  FFD controls %ld nodes of %d in box\n", (long)F.node.size(), B.niN*B.njN*B.nkN);
  std::vector<double> gD; ffdGradient(s, F, gX, gD);

  std::vector<float> x0(D.totN), y0(D.totN), z0(D.totN);
  CUCHK(cudaMemcpy(x0.data(),D.x,D.totN*4,cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(y0.data(),D.y,D.totN*4,cudaMemcpyDeviceToHost));
  CUCHK(cudaMemcpy(z0.data(),D.z,D.totN*4,cudaMemcpyDeviceToHost));
  // perturbation direction: a smooth-ish unit vector over the design variables
  std::vector<double> dD(nd,0.0); double gpred=0;
  for (int i=0;i<nx;i++) for (int j=0;j<ny;j++) for (int k=0;k<nz;k++) {
    double val = sin(1.0+i)*cos(1.0+j);   // arbitrary reproducible direction
    dD[(long)(k*ny+j)*nx+i] = val; gpred += gD[(long)(k*ny+j)*nx+i]*val;
  }
  const double a = s.cfg.fdAmp;
  auto applyAmp=[&](double amp){ std::vector<double> Dv(nd); for(long q=0;q<nd;q++) Dv[q]=amp*dD[q];
    ffdApplyY(s,F,Dv,y0); recomputeGeom(s); computeWallDistance(s); syncState(s); };
  applyAmp(+a); runForward(s,s.cfg.niter,false); double Jp=objective(s);
  applyAmp(-a); runForward(s,s.cfg.niter,false); double Jm=objective(s);
  CUCHK(cudaMemcpy(D.y,y0.data(),D.totN*4,cudaMemcpyHostToDevice));
  recomputeGeom(s); computeWallDistance(s); syncState(s); runForward(s,s.cfg.niter,false);
  double gFD=(Jp-Jm)/(2.0*a), re=fabs(gpred-gFD)/(fabs(gFD)+1e-300);
  printf("  design directional deriv:  adjoint %+.6e   FD %+.6e   rel.err %.2e  %s\n",
         gpred, gFD, re, re<0.05?"[PASS]":"[check]");
  printf("    (J+ %.8e  J- %.8e  fd_amp %.3g)\n", Jp, Jm, a);
}

// ============================================================ shape optimization
// Steepest-descent minimization of the objective over the FFD design variables,
// using the validated adjoint design gradient dJ/dD. (Simple built-in optimizer;
// the external scipy/pyOptSparse driver is the constrained-optimization path.)
void ffdOptimize(Sim& s) {
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  int nx=s.cfg.ffdNx, ny=s.cfg.ffdNy, nz=s.cfg.ffdNz; long nd=(long)nx*ny*nz;
  printf("=== FFD shape optimization: %d steps, obj '%s', %ld design vars ===\n",
         s.cfg.ffdOpt, s.cfg.objMode.c_str(), nd);
  runForward(s, s.cfg.niter, true);
  FFDmap F; ffdSetup(s, F);
  std::vector<float> y0(D.totN); CUCHK(cudaMemcpy(y0.data(),D.y,D.totN*4,cudaMemcpyDeviceToHost));
  std::vector<double> Dvar(nd, 0.0);
  auto report=[&](int it){ double Fo[3]; forces(s,Fo);
    float alr=s.cfg.aoa*(float)M_PI/180.f, qd=0.5f*s.cfg.mach*s.cfg.mach*s.cfg.aref;
    double cd=(Fo[0]*cos(alr)+Fo[1]*sin(alr))/qd, cl=(-Fo[0]*sin(alr)+Fo[1]*cos(alr))/qd;
    printf("  opt %3d  J=%.6e  CD=%.6e  CL=%.6e\n", it, objective(s), cd, cl); fflush(stdout); };
  report(0);
  for (int it=1; it<=s.cfg.ffdOpt; it++) {
    if (!s.cfg.mfAdjoint) buildJacobian(s);
    computeDJDQ(s); solveAdjoint(s);
    std::vector<double> gX; meshSensitivity(s, gX);
    std::vector<double> gD; ffdGradient(s, F, gX, gD);
    double gmax=0; for (long q=0;q<nd;q++) gmax=fmax(gmax,fabs(gD[q]));
    if (gmax<=0) { printf("  zero gradient, stop\n"); break; }
    double step = s.cfg.ffdStep/gmax;                 // normalized: max |dP| = ffdStep
    for (long q=0;q<nd;q++) Dvar[q] -= step*gD[q];     // descent
    ffdApplyY(s, F, Dvar, y0);
    recomputeGeom(s); computeWallDistance(s); syncState(s);
    runForward(s, s.cfg.niter, false);
    report(it);
  }
  { // shape comparison: airfoil surface (j=0 line), baseline y0 vs optimized D.y
    std::vector<float> yf(D.totN), xf(D.totN);
    CUCHK(cudaMemcpy(yf.data(), D.y, D.totN*4, cudaMemcpyDeviceToHost));
    CUCHK(cudaMemcpy(xf.data(), D.x, D.totN*4, cudaMemcpyDeviceToHost));
    FILE* sf = fopen("shape_surface.txt", "w");
    for (int i = 0; i < B.niN; i++) { long n = B.noff + nidx(B, i, 0, 0);
      fprintf(sf, "%.8e %.8e %.8e\n", xf[n], y0[n], yf[n]); }
    fclose(sf);
    printf("  wrote airfoil surface (x  y_baseline  y_optimized) to shape_surface.txt\n");
  }
  writeSolution(s, s.cfg.niter);
  printf("  optimization done.\n");
}

// ============================================================ external-optimizer interface
// Single design evaluation: read the FFD design vector from design_in (nd values; missing
// -> baseline 0), deform the mesh, solve the flow, then compute CD, CL and their design
// gradients dCD/dD, dCL/dD (one adjoint per functional). Write design_out:
//   line 1:  CD CL
//   next nd: dCD/dD_i  dCL/dD_i
// A Python scipy/pyOptSparse driver calls cudaflow once per design point and caches this.
void ffdEval(Sim& s) {
  const Blk& B = s.blk[0]; DevMem& D = s.dev[0];
  int nx=s.cfg.ffdNx, ny=s.cfg.ffdNy, nz=s.cfg.ffdNz; long nd=(long)nx*ny*nz;
  FFDmap F; ffdSetup(s, F);
  std::vector<float> y0(D.totN); CUCHK(cudaMemcpy(y0.data(),D.y,D.totN*4,cudaMemcpyDeviceToHost));
  std::vector<double> Dvar(nd, 0.0);
  if (!s.cfg.designIn.empty()) { FILE* fp=fopen(s.cfg.designIn.c_str(),"r");
    if (fp) { for(long q=0;q<nd;q++){ if(fscanf(fp,"%lf",&Dvar[q])!=1) break; } fclose(fp);
      printf("design: read %ld vars from %s\n", nd, s.cfg.designIn.c_str()); } }
  ffdApplyY(s, F, Dvar, y0);
  recomputeGeom(s); computeWallDistance(s); syncState(s);
  runForward(s, s.cfg.niter, true);
  // functionals
  double Fo[3]; forces(s,Fo);
  float alr=s.cfg.aoa*(float)M_PI/180.f, qd=0.5f*s.cfg.mach*s.cfg.mach*s.cfg.aref;
  double CD=(Fo[0]*cos(alr)+Fo[1]*sin(alr))/qd, CL=(-Fo[0]*sin(alr)+Fo[1]*cos(alr))/qd;
  printf("design eval: CD=%.8e  CL=%.8e\n", CD, CL);
  // forward-only mode: write just the functionals (external optimizer does FD)
  if (s.cfg.ffdNoAdj) {
    std::string of0 = s.cfg.designOut.empty() ? "design_out.txt" : s.cfg.designOut;
    FILE* fp0 = fopen(of0.c_str(), "w");
    fprintf(fp0, "%.10e %.10e\n", CD, CL);
    fclose(fp0);
    printf("design: wrote CD,CL (forward-only) to %s\n", of0.c_str());
    return;
  }
  // Functionals: always cd, cl (raw); plus, if objMode selects a MATCH objective
  // (cf/cp/qw inverse design, target from obj_ref), that objective's J and gradient too.
  // The exact cuad-AD adjoint (adj_ad) is objective-INDEPENDENT for the amplified terms
  // (dR/dQ, dR/dX, dR/dwd) -> only dJ/dQ (not amplified) and dJ/dX (benign) change per
  // objective, so cf/cp/qw gradients are accurate with no new AD, just this wiring.
  std::string keep = s.cfg.objMode;
  bool haveExtra = (keep=="cf" || keep=="cp" || keep=="qw");
  double extraJ = 0.0;
  if (haveExtra) { s.cfg.objMode = keep; s.cfg.objRaw = 0; extraJ = objective(s); }
  std::vector<std::string> fns = {"cd","cl"};
  if (haveExtra) fns.push_back(keep);
  std::vector<std::vector<double>> gFunc(fns.size());
  if (!s.cfg.mfAdjoint) buildJacobian(s);   // operator dR/dQ shared by all adjoints
  for (size_t f=0; f<fns.size(); f++) {
    s.cfg.objMode = fns[f];
    s.cfg.objRaw = (fns[f]=="cd"||fns[f]=="cl") ? 1 : 0;   // cd/cl raw; cf/cp/qw = match J
    computeDJDQ(s); solveAdjoint(s);
    std::vector<double> gX; meshSensitivity(s, gX);
    ffdGradient(s, F, gX, gFunc[f]);
  }
  s.cfg.objMode = keep; s.cfg.objRaw = 0;
  // write
  std::string of = s.cfg.designOut.empty() ? "design_out.txt" : s.cfg.designOut;
  FILE* fp = fopen(of.c_str(), "w");
  if (haveExtra) fprintf(fp, "%.10e %.10e %.10e\n", CD, CL, extraJ);
  else           fprintf(fp, "%.10e %.10e\n", CD, CL);
  for (long q=0;q<nd;q++) {
    for (size_t f=0; f<fns.size(); f++) fprintf(fp, "%.10e%s", gFunc[f][q], f+1<fns.size()?" ":"");
    fprintf(fp, "\n");
  }
  fclose(fp);
  printf("design: wrote CD,CL%s + gradients (%ld vars) to %s\n", haveExtra?("+"+keep).c_str():"", nd, of.c_str());
}
