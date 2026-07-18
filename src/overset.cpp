// Host-side preprocessing: match-BC gather lists, hole cutting, fringe marking,
// donor search (structured walk + Newton trilinear inversion), grouped into
// same-device lists and cross-device transfers. Runs once at startup.
#include "common.h"
#include "metrics.cuh"
#include <algorithm>
#include <array>
#include <map>

// ---------------------------------------------------------------- wall faces (centers + inward normals)
void hostWallFaces(Sim& s, int onlyBlk, std::vector<float>& centers, std::vector<float>& normals) {
  centers.clear(); normals.clear();
  for (auto& P : s.patch) {
    if (P.type != BC_WALL && P.type != BC_SLIPWALL) continue;   // slip walls count toward wall distance
    if (onlyBlk >= 0 && P.blk != onlyBlk) continue;
    const Blk& B = s.blk[P.blk];
    const float *hx = s.hostX(B), *hy = s.hostY(B), *hz = s.hostZ(B);
    int dir = P.face / 2, side = P.face % 2;
    int fpl = side ? ((dir == 0) ? B.ni : (dir == 1) ? B.nj : B.nk) : 0;
    float sgn = side ? -1.f : 1.f;   // inward (into fluid)
    for (int b = P.b0; b <= P.b1; b++)
      for (int a = P.a0; a <= P.a1; a++) {
        float S[3], C[3];
        if (dir == 0) faceI(B, hx, hy, hz, fpl, a, b, S, C);
        else if (dir == 1) faceJ(B, hx, hy, hz, b, fpl, a, S, C);
        else faceK(B, hx, hy, hz, a, b, fpl, S, C);
        float m = sqrtf(S[0]*S[0] + S[1]*S[1] + S[2]*S[2]) + 1e-30f;
        centers.push_back(C[0]); centers.push_back(C[1]); centers.push_back(C[2]);
        normals.push_back(sgn*S[0]/m); normals.push_back(sgn*S[1]/m); normals.push_back(sgn*S[2]/m);
      }
  }
}

// ---------------------------------------------------------------- match gather lists
static long cellOfFace(const Blk& B, int face, int m, int a, int b) {
  int dir = face / 2;
  if (dir == 0) return cidx(B, m, a, b);
  if (dir == 1) return cidx(B, b, m, a);
  return cidx(B, a, b, m);
}

void buildMatch(Sim& s) {
  std::vector<std::vector<MPair>> same(s.ndev);
  std::map<std::pair<int,int>, std::pair<std::vector<Addr>, std::vector<Addr>>> cross; // (sd,dd) -> (src,dst)
  for (auto& P : s.patch) {
    if (P.type != BC_MATCH) continue;
    const Blk& A = s.blk[P.blk];
    const Blk& D = s.blk[P.donorBlk];
    int dirA = P.face / 2, side = P.face % 2, dside = P.donorFace % 2;
    int nmA = (dirA == 0) ? A.ni : (dirA == 1) ? A.nj : A.nk;
    int dirD = P.donorFace / 2;
    int nmD = (dirD == 0) ? D.ni : (dirD == 1) ? D.nj : D.nk;
    int ndA, ndB;   // donor face tangential extents (a', b')
    if (dirD == 0) { ndA = D.nj; ndB = D.nk; } else if (dirD == 1) { ndA = D.nk; ndB = D.ni; }
    else { ndA = D.ni; ndB = D.nj; }
    // tangential range extended by NG: also copy the donor's edge ghosts across
    // the interface so corner ghosts hold physical data (runs after applyBC)
    for (int b = P.b0 - NG; b <= P.b1 + NG; b++)
      for (int a = P.a0 - NG; a <= P.a1 + NG; a++) {
        int ah = a - P.a0, bh = b - P.b0;
        int dc[2];
        dc[abs(P.ta) - 1] = P.da0 + ((P.ta > 0) ? ah : -ah);
        dc[abs(P.tb) - 1] = P.db0 + ((P.tb > 0) ? bh : -bh);
        if (dc[0] < -NG || dc[0] >= ndA + NG || dc[1] < -NG || dc[1] >= ndB + NG) {
          fprintf(stderr, "match blk %d: donor coords (%d,%d) out of range (%d x %d) — bad transform\n",
                  P.blk, dc[0], dc[1], ndA, ndB); exit(1);
        }
        for (int g = 1; g <= NG; g++) {
          int mg = side ? (nmA - 1 + g) : -g;
          int md = dside ? (nmD - g) : (g - 1);
          long db = (long)NV * A.coff + cellOfFace(A, P.face, mg, a, b);
          long sb = (long)NV * D.coff + cellOfFace(D, P.donorFace, md, dc[0], dc[1]);
          if (A.dev == D.dev) {
            MPair m; m.db = db; m.ds = (int)A.ncT; m.sb = sb; m.ss = (int)D.ncT;
            same[A.dev].push_back(m);
          } else {
            auto& pr = cross[{D.dev, A.dev}];
            pr.first.push_back({sb, (int)D.ncT});
            pr.second.push_back({db, (int)A.ncT});
          }
        }
      }
  }
  s.mSame.assign(s.ndev, nullptr); s.mSameN.assign(s.ndev, 0);
  long tot = 0;
  for (int d = 0; d < s.ndev; d++) {
    s.mSameN[d] = (long)same[d].size(); tot += s.mSameN[d];
    if (s.mSameN[d]) {
      CUCHK(cudaSetDevice(d));
      CUCHK(cudaMalloc(&s.mSame[d], s.mSameN[d] * sizeof(MPair)));
      CUCHK(cudaMemcpy(s.mSame[d], same[d].data(), s.mSameN[d] * sizeof(MPair), cudaMemcpyHostToDevice));
    }
  }
  for (auto& kv : cross) {
    Xfer X; X.sd = kv.first.first; X.dd = kv.first.second;
    X.n = (long)kv.second.first.size(); tot += X.n;
    CUCHK(cudaSetDevice(X.sd));
    CUCHK(cudaMalloc(&X.src, X.n * sizeof(Addr)));
    CUCHK(cudaMemcpy(X.src, kv.second.first.data(), X.n * sizeof(Addr), cudaMemcpyHostToDevice));
    CUCHK(cudaMalloc(&X.bs, X.n * NV * 4));
    CUCHK(cudaSetDevice(X.dd));
    CUCHK(cudaMalloc(&X.dst, X.n * sizeof(Addr)));
    CUCHK(cudaMemcpy(X.dst, kv.second.second.data(), X.n * sizeof(Addr), cudaMemcpyHostToDevice));
    CUCHK(cudaMalloc(&X.bd, X.n * NV * 4));
    s.mX.push_back(X);
  }
  printf("match: %ld ghost pairs (%zu cross-device transfers)\n", tot, s.mX.size());
}

// ---------------------------------------------------------------- donor search machinery
struct BlkGeo {
  std::vector<float> cx, cy, cz;
  float bb0[3], bb1[3];
  int bn[3];
  std::vector<int> bin;
};

static void buildGeo(Sim& s, int b, BlkGeo& G) {
  const Blk& B = s.blk[b];
  const float *hx = s.hostX(B), *hy = s.hostY(B), *hz = s.hostZ(B);
  long n = (long)B.ni * B.nj * B.nk;
  G.cx.resize(n); G.cy.resize(n); G.cz.resize(n);
  for (int m = 0; m < 3; m++) { G.bb0[m] = 3e38f; G.bb1[m] = -3e38f; }
  long nn = (long)B.niN * B.njN * B.nkN;
  for (long p = 0; p < nn; p++) {
    G.bb0[0] = std::min(G.bb0[0], hx[B.noff + p]); G.bb1[0] = std::max(G.bb1[0], hx[B.noff + p]);
    G.bb0[1] = std::min(G.bb0[1], hy[B.noff + p]); G.bb1[1] = std::max(G.bb1[1], hy[B.noff + p]);
    G.bb0[2] = std::min(G.bb0[2], hz[B.noff + p]); G.bb1[2] = std::max(G.bb1[2], hz[B.noff + p]);
  }
  for (int k = 0; k < B.nk; k++) for (int j = 0; j < B.nj; j++) for (int i = 0; i < B.ni; i++) {
    float C[3];
    cellCenter(B, hx, hy, hz, i, j, k, C);
    long t = ((long)k * B.nj + j) * B.ni + i;
    G.cx[t] = C[0]; G.cy[t] = C[1]; G.cz[t] = C[2];
  }
  for (int m = 0; m < 3; m++) G.bn[m] = 48;
  G.bin.assign((long)G.bn[0]*G.bn[1]*G.bn[2], -1);
  for (long t = 0; t < n; t++) {
    float pp[3] = {G.cx[t], G.cy[t], G.cz[t]};
    int idc[3];
    for (int m = 0; m < 3; m++) {
      float ext = G.bb1[m] - G.bb0[m] + 1e-30f;
      idc[m] = std::max(0, std::min(G.bn[m]-1, (int)((pp[m]-G.bb0[m])/ext*G.bn[m])));
    }
    G.bin[((long)idc[2]*G.bn[1] + idc[1])*G.bn[0] + idc[0]] = (int)t;
  }
}

static bool newtonSTU(const double P[8][3], const double p[3], double& s, double& t, double& u) {
  s = t = u = 0.5;
  for (int it = 0; it < 20; it++) {
    double w[8] = { (1-s)*(1-t)*(1-u), s*(1-t)*(1-u), (1-s)*t*(1-u), s*t*(1-u),
                    (1-s)*(1-t)*u,     s*(1-t)*u,     (1-s)*t*u,     s*t*u };
    double ws[8] = { -(1-t)*(1-u), (1-t)*(1-u), -t*(1-u), t*(1-u), -(1-t)*u, (1-t)*u, -t*u, t*u };
    double wt[8] = { -(1-s)*(1-u), -s*(1-u), (1-s)*(1-u), s*(1-u), -(1-s)*u, -s*u, (1-s)*u, s*u };
    double wu[8] = { -(1-s)*(1-t), -s*(1-t), -(1-s)*t, -s*t, (1-s)*(1-t), s*(1-t), (1-s)*t, s*t };
    double F[3] = {-p[0], -p[1], -p[2]}, Js[3] = {0,0,0}, Jt[3] = {0,0,0}, Ju[3] = {0,0,0};
    for (int c = 0; c < 8; c++) for (int m = 0; m < 3; m++) {
      F[m] += w[c]*P[c][m]; Js[m] += ws[c]*P[c][m]; Jt[m] += wt[c]*P[c][m]; Ju[m] += wu[c]*P[c][m];
    }
    double det = Js[0]*(Jt[1]*Ju[2]-Jt[2]*Ju[1]) - Jt[0]*(Js[1]*Ju[2]-Js[2]*Ju[1]) + Ju[0]*(Js[1]*Jt[2]-Js[2]*Jt[1]);
    if (fabs(det) < 1e-30) return false;
    double di = 1.0/det;
    double ds = -( F[0]*(Jt[1]*Ju[2]-Jt[2]*Ju[1]) - Jt[0]*(F[1]*Ju[2]-F[2]*Ju[1]) + Ju[0]*(F[1]*Jt[2]-F[2]*Jt[1]) )*di;
    double dt = -( Js[0]*(F[1]*Ju[2]-F[2]*Ju[1]) - F[0]*(Js[1]*Ju[2]-Js[2]*Ju[1]) + Ju[0]*(Js[1]*F[2]-Js[2]*F[1]) )*di;
    double du = -( Js[0]*(Jt[1]*F[2]-Jt[2]*F[1]) - Jt[0]*(Js[1]*F[2]-Js[2]*F[1]) + F[0]*(Js[1]*Jt[2]-Js[2]*Jt[1]) )*di;
    s += ds; t += dt; u += du;
    if (fabs(ds) + fabs(dt) + fabs(du) < 1e-10) break;
    if (fabs(s) + fabs(t) + fabs(u) > 100.0) break;
  }
  return true;
}

static bool walkSearch(const Blk& B, const BlkGeo& G, const int per[3], const double p[3],
                       int& io, int& jo, int& ko, double& so, double& to, double& uo) {
  int n[3] = {B.ni, B.nj, B.nk};
  int nd[3];
  for (int m = 0; m < 3; m++) { nd[m] = per[m] ? n[m] : n[m]-1; if (nd[m] < 1) return false; }
  if (p[0] < G.bb0[0] || p[0] > G.bb1[0] || p[1] < G.bb0[1] ||
      p[1] > G.bb1[1] || p[2] < G.bb0[2] || p[2] > G.bb1[2]) return false;
  int idc[3];
  {
    float pp[3] = {(float)p[0], (float)p[1], (float)p[2]};
    for (int m = 0; m < 3; m++) {
      float ext = G.bb1[m] - G.bb0[m] + 1e-30f;
      idc[m] = std::max(0, std::min(G.bn[m]-1, (int)((pp[m]-G.bb0[m])/ext*G.bn[m])));
    }
  }
  int seed = -1;
  for (int rad = 0; rad < 5 && seed < 0; rad++)
    for (int dk = -rad; dk <= rad && seed < 0; dk++)
      for (int dj = -rad; dj <= rad && seed < 0; dj++)
        for (int di = -rad; di <= rad && seed < 0; di++) {
          int bi = idc[0]+di, bj = idc[1]+dj, bk = idc[2]+dk;
          if (bi < 0 || bj < 0 || bk < 0 || bi >= G.bn[0] || bj >= G.bn[1] || bk >= G.bn[2]) continue;
          int v = G.bin[((long)bk*G.bn[1] + bj)*G.bn[0] + bi];
          if (v >= 0) seed = v;
        }
  if (seed < 0) return false;
  int c3[3] = { seed % B.ni, (seed / B.ni) % B.nj, seed / (B.ni * B.nj) };
  for (int m = 0; m < 3; m++) c3[m] = std::min(c3[m], nd[m]-1);
  int stuck = 0;
  for (int hop = 0; hop < 400; hop++) {
    double P[8][3];
    for (int c = 0; c < 8; c++) {
      int ii = c3[0] + (c & 1), jj = c3[1] + ((c >> 1) & 1), kk = c3[2] + ((c >> 2) & 1);
      if (per[0]) ii %= n[0];
      if (per[1]) jj %= n[1];
      if (per[2]) kk %= n[2];
      long t = ((long)kk * B.nj + jj) * B.ni + ii;
      P[c][0] = G.cx[t]; P[c][1] = G.cy[t]; P[c][2] = G.cz[t];
    }
    double st, tt, ut;
    if (!newtonSTU(P, p, st, tt, ut)) return false;
    const double tol = 0.02;
    if (st > -tol && st < 1+tol && tt > -tol && tt < 1+tol && ut > -tol && ut < 1+tol) {
      io = c3[0]; jo = c3[1]; ko = c3[2];
      so = std::min(1.0, std::max(0.0, st));
      to = std::min(1.0, std::max(0.0, tt));
      uo = std::min(1.0, std::max(0.0, ut));
      return true;
    }
    double stu[3] = {st, tt, ut};
    int moved = 0;
    for (int m = 0; m < 3; m++) {
      int d = (int)floor(stu[m]);
      d = std::max(-8, std::min(8, d));
      int nn;
      if (per[m]) nn = ((c3[m] + d) % nd[m] + nd[m]) % nd[m];
      else nn = std::max(0, std::min(nd[m]-1, c3[m] + d));
      if (nn != c3[m]) moved = 1;
      c3[m] = nn;
    }
    if (!moved) { if (++stuck > 1) return false; }
    else stuck = 0;
  }
  return false;
}

// ---------------------------------------------------------------- overset assembly
void oversetFree(Sim& s) {
  for (int d = 0; d < (int)s.rSame.size(); d++)
    if (s.rSame[d]) { CUCHK(cudaSetDevice(d)); CUCHK(cudaFree(s.rSame[d])); s.rSame[d] = nullptr; }
  for (auto& X : s.rX) {
    CUCHK(cudaSetDevice(X.sd)); CUCHK(cudaFree(X.don)); CUCHK(cudaFree(X.bs));
    CUCHK(cudaSetDevice(X.dd)); CUCHK(cudaFree(X.dst)); CUCHK(cudaFree(X.bd));
  }
  s.rX.clear();
  s.rSame.assign(s.ndev, nullptr);
  s.rSameN.assign(s.ndev, 0);
}

void oversetAssembleCPU(Sim& s, bool verbose) {
  oversetFree(s);
  int nb = (int)s.blk.size();
  std::vector<char> ib(s.totC, IB_RECV);   // pad ghosts: "has data, not solved"
  auto ibAt = [&](const Blk& B, long cell) -> char& {
    return ib[s.devCellBase[B.dev] + B.coff + cell];
  };
  for (int b = 0; b < nb; b++) {
    const Blk& B = s.blk[b];
    for (int k = 0; k < B.nk; k++) for (int j = 0; j < B.nj; j++) for (int i = 0; i < B.ni; i++)
      ibAt(B, cidx(B, i, j, k)) = IB_ACTIVE;
  }

  std::vector<BlkGeo> geo(nb);
  for (int b = 0; b < nb; b++) buildGeo(s, b, geo[b]);

  // ---- hole cutting
  long nHole = 0;
  for (int bd = 0; bd < nb; bd++) {
    std::vector<float> wc, wn;
    hostWallFaces(s, bd, wc, wn);
    int nw = (int)(wc.size() / 3);
    if (!nw) continue;
    float bb0[3] = {3e38f,3e38f,3e38f}, bb1[3] = {-3e38f,-3e38f,-3e38f};
    for (int f = 0; f < nw; f++) for (int m = 0; m < 3; m++) {
      bb0[m] = std::min(bb0[m], wc[3*f+m]); bb1[m] = std::max(bb1[m], wc[3*f+m]);
    }
    for (int m = 0; m < 3; m++) { bb0[m] -= s.cfg.holeOffset + 1e-6f; bb1[m] += s.cfg.holeOffset + 1e-6f; }
    for (int a = 0; a < nb; a++) {
      if (a == bd) continue;
      const Blk& A = s.blk[a];
      const BlkGeo& G = geo[a];
      long n = (long)A.ni * A.nj * A.nk;
      for (long t = 0; t < n; t++) {
        float px = G.cx[t], py = G.cy[t], pz = G.cz[t];
        if (px < bb0[0] || px > bb1[0] || py < bb0[1] || py > bb1[1] || pz < bb0[2] || pz > bb1[2]) continue;
        float dmin = 3e38f; int fmin = -1;
        for (int f = 0; f < nw; f++) {
          float dx = px-wc[3*f], dy = py-wc[3*f+1], dz = pz-wc[3*f+2];
          float d2 = dx*dx + dy*dy + dz*dz;
          if (d2 < dmin) { dmin = d2; fmin = f; }
        }
        float dx = px-wc[3*fmin], dy = py-wc[3*fmin+1], dz = pz-wc[3*fmin+2];
        float dot = dx*wn[3*fmin] + dy*wn[3*fmin+1] + dz*wn[3*fmin+2];
        if (dot < s.cfg.holeOffset) {
          int i = (int)(t % A.ni), j = (int)((t / A.ni) % A.nj), k = (int)(t / ((long)A.ni*A.nj));
          ibAt(A, cidx(A, i, j, k)) = IB_HOLE;
          nHole++;
        }
      }
    }
  }

  // ---- fringe: NG layers of receivers around holes
  long nFringeHole = 0;
  for (int lay = 0; lay < NG; lay++) {
    std::vector<std::pair<int,long>> mark;
    for (int b = 0; b < nb; b++) {
      const Blk& B = s.blk[b];
      long sd[3] = {1, B.nit, (long)B.nit * B.njt};
      for (int k = 0; k < B.nk; k++) for (int j = 0; j < B.nj; j++) for (int i = 0; i < B.ni; i++) {
        long c = cidx(B, i, j, k);
        if (ibAt(B, c) != IB_ACTIVE) continue;
        bool adj = false;
        for (int d = 0; d < 3 && !adj; d++)
          for (int pm = -1; pm <= 1 && !adj; pm += 2) {
            char v = ibAt(B, c + pm * sd[d]);
            if (v == IB_HOLE || (lay > 0 && v == 100 + lay - 1)) adj = true;
          }
        if (adj) mark.push_back({b, c});
      }
    }
    for (auto& m : mark) { ibAt(s.blk[m.first], m.second) = (char)(100 + lay); nFringeHole++; }
  }
  for (long c = 0; c < s.totC; c++) if (ib[c] >= 100) ib[c] = IB_RECV;

  // ---- fringe at overset outer-boundary patches
  long nFringeOB = 0;
  for (auto& P : s.patch) {
    if (P.type != BC_OVERSET) continue;
    const Blk& B = s.blk[P.blk];
    int dir = P.face / 2, side = P.face % 2;
    int nmDir = (dir == 0) ? B.ni : (dir == 1) ? B.nj : B.nk;
    for (int b = P.b0; b <= P.b1; b++)
      for (int a = P.a0; a <= P.a1; a++)
        for (int g = 0; g < NG; g++) {
          int m = side ? (nmDir - 1 - g) : g;
          long c = cellOfFace(B, P.face, m, a, b);
          if (ibAt(B, c) == IB_ACTIVE) { ibAt(B, c) = IB_RECV; nFringeOB++; }
        }
  }

  // ---- periodic (wrap) directions per block
  std::vector<std::array<int,3>> per(nb, {0,0,0});
  for (auto& P : s.patch)
    if (P.type == BC_MATCH && P.donorBlk == P.blk &&
        P.face/2 == P.donorFace/2 && P.face != P.donorFace)
      per[P.blk][P.face/2] = 1;

  // ---- donor search
  std::vector<std::vector<Recv>> same(s.ndev);
  std::map<std::pair<int,int>, std::pair<std::vector<RecvDon>, std::vector<Addr>>> cross;
  long nOrphan = 0, nRecvTot = 0;
  for (int b = 0; b < nb; b++) {
    const Blk& B = s.blk[b];
    for (int k = 0; k < B.nk; k++) for (int j = 0; j < B.nj; j++) for (int i = 0; i < B.ni; i++) {
      long c = cidx(B, i, j, k);
      if (ibAt(B, c) != IB_RECV) continue;
      long t = ((long)k * B.nj + j) * B.ni + i;
      double p[3] = {geo[b].cx[t], geo[b].cy[t], geo[b].cz[t]};
      int bi = -1, di2 = 0, dj2 = 0, dk2 = 0; double ds = 0, dt = 0, du = 0;
      double bestVol = 1e300; int bestClean = 0;
      for (int d = 0; d < nb; d++) {
        if (d == b) continue;
        int ii, jj, kk; double st, tt, ut;
        if (!walkSearch(s.blk[d], geo[d], per[d].data(), p, ii, jj, kk, st, tt, ut)) continue;
        const Blk& D = s.blk[d];
        auto wrap = [&](int v, int m) {
          int n = (m == 0) ? D.ni : (m == 1) ? D.nj : D.nk;
          return per[d][m] ? (v % n) : v;
        };
        int clean = 1;
        for (int cc = 0; cc < 8; cc++) {
          long dc = cidx(D, wrap(ii + (cc&1), 0), wrap(jj + ((cc>>1)&1), 1), wrap(kk + ((cc>>2)&1), 2));
          if (ibAt(D, dc) != IB_ACTIVE) { clean = 0; break; }
        }
        long t0 = ((long)kk * D.nj + jj) * D.ni + ii;
        long t7 = ((long)wrap(kk+1,2) * D.nj + wrap(jj+1,1)) * D.ni + wrap(ii+1,0);
        double dx = geo[d].cx[t7]-geo[d].cx[t0], dy = geo[d].cy[t7]-geo[d].cy[t0], dz = geo[d].cz[t7]-geo[d].cz[t0];
        double vol = fabs(dx*dy*dz) + fabs(dx) + fabs(dy) + fabs(dz) + 1e-300;
        if (clean > bestClean || (clean == bestClean && vol < bestVol)) {
          bestClean = clean; bestVol = vol;
          bi = d; di2 = ii; dj2 = jj; dk2 = kk; ds = st; dt = tt; du = ut;
        }
      }
      nRecvTot++;
      long dstB = (long)NV * B.coff + c;
      if (bi < 0) {   // orphan: self-copy (keeps last valid data)
        nOrphan++;
        Recv R; R.dstB = dstB; R.dstS = (int)B.ncT;
        R.donB = dstB; R.donS = (int)B.ncT;
        R.donSI = 1; R.donSJ = B.nit; R.donSK = B.nit * B.njt;
        R.wx = R.wy = R.wz = 0.f;
        R.ibB = -1;                              // sentinel: skip hole masking on self-copy
        same[B.dev].push_back(R);
      } else {
        const Blk& D = s.blk[bi];
        long sj = D.nit, sk = (long)D.nit * D.njt;
        RecvDon rd;
        rd.donB = (long)NV * D.coff + cidx(D, di2, dj2, dk2);
        rd.ibB = (long)D.coff + cidx(D, di2, dj2, dk2);   // donor base cell for hole-corner masking
        rd.donS = (int)D.ncT;
        rd.donSI = (per[bi][0] && di2 == D.ni-1) ? (1 - D.ni) : 1;
        rd.donSJ = (int)((per[bi][1] && dj2 == D.nj-1) ? (1 - D.nj)*sj : sj);
        rd.donSK = (int)((per[bi][2] && dk2 == D.nk-1) ? (1 - D.nk)*sk : sk);
        rd.wx = (float)ds; rd.wy = (float)dt; rd.wz = (float)du;
        if (D.dev == B.dev) {
          Recv R; R.dstB = dstB; R.dstS = (int)B.ncT;
          R.donB = rd.donB; R.donS = rd.donS;
          R.donSI = rd.donSI; R.donSJ = rd.donSJ; R.donSK = rd.donSK;
          R.wx = rd.wx; R.wy = rd.wy; R.wz = rd.wz;
          R.ibB = rd.ibB;
          same[B.dev].push_back(R);
        } else {
          auto& pr = cross[{D.dev, B.dev}];
          pr.first.push_back(rd);
          pr.second.push_back({dstB, (int)B.ncT});
        }
      }
    }
  }

  s.rSame.assign(s.ndev, nullptr); s.rSameN.assign(s.ndev, 0);
  for (int d = 0; d < s.ndev; d++) {
    s.rSameN[d] = (long)same[d].size();
    if (s.rSameN[d]) {
      CUCHK(cudaSetDevice(d));
      CUCHK(cudaMalloc(&s.rSame[d], s.rSameN[d] * sizeof(Recv)));
      CUCHK(cudaMemcpy(s.rSame[d], same[d].data(), s.rSameN[d] * sizeof(Recv), cudaMemcpyHostToDevice));
    }
  }
  for (auto& kv : cross) {
    Xfer X; X.sd = kv.first.first; X.dd = kv.first.second;
    X.n = (long)kv.second.first.size();
    CUCHK(cudaSetDevice(X.sd));
    CUCHK(cudaMalloc(&X.don, X.n * sizeof(RecvDon)));
    CUCHK(cudaMemcpy(X.don, kv.second.first.data(), X.n * sizeof(RecvDon), cudaMemcpyHostToDevice));
    CUCHK(cudaMalloc(&X.bs, X.n * NV * 4));
    CUCHK(cudaSetDevice(X.dd));
    CUCHK(cudaMalloc(&X.dst, X.n * sizeof(Addr)));
    CUCHK(cudaMemcpy(X.dst, kv.second.second.data(), X.n * sizeof(Addr), cudaMemcpyHostToDevice));
    CUCHK(cudaMalloc(&X.bd, X.n * NV * 4));
    s.rX.push_back(X);
  }
  for (int d = 0; d < s.ndev; d++) {
    CUCHK(cudaSetDevice(d));
    CUCHK(cudaMemcpy(s.dev[d].ib, ib.data() + s.devCellBase[d], s.dev[d].totC, cudaMemcpyHostToDevice));
  }
  if (verbose)
    printf("overset: %ld holes, %ld receivers (%ld hole-fringe, %ld outer-boundary), %ld orphans, %zu cross-device\n",
           nHole, nRecvTot, nFringeHole, nFringeOB, nOrphan, s.rX.size());
  if (nOrphan && verbose) fprintf(stderr, "WARNING: %ld orphan receivers (insufficient overlap)\n", nOrphan);
}
