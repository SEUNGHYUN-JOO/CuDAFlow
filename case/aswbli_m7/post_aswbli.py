#!/usr/bin/env python3
"""
Post-process CuDAFLOW wall output for the Kussoy M=7 axisymmetric SWBLI (TMR axiswblim7).
Converts the .cf file (x, Re_x, Cf, Cp, q_wall, Stanton) into wall-pressure and
heat-flux ratios normalized at S=-6 cm, and compares against experiment + WIND-US SA.

  Usage:  python3 post_aswbli.py [aswbli_l1_sa.cf] [aswbli_L1.p3d]

CuDAFLOW nondim:  pinf = 1/gamma, rho_inf = 1, U_inf = Mach (a_inf = 1)
  Cp = (p - pinf)/(0.5*rho*U^2)  ->  p_wall = pinf + Cp*0.5*Mach^2
  Pw/Pw,ref = p_wall(S) / p_wall(S=-6)   ;   Qw/Qw,ref = q_wall(S)/q_wall(S=-6)
Surface coordinate S: arc length along the wall (jmin) with S=0 at the flare start (x=0).
"""
import sys, os, numpy as np

GAMMA = 1.4
CF   = sys.argv[1] if len(sys.argv) > 1 else "aswbli_l1_sa.cf"
GRID = sys.argv[2] if len(sys.argv) > 2 else "aswbli_L1.p3d"
SREF = -6.0   # cm, normalization station

def read_cf(fn):
    x=[]; cf=[]; cp=[]; qw=[]
    mach=7.11
    for ln in open(fn):
        if ln.startswith("#"):
            if "M_inf=" in ln:
                try: mach=float(ln.split("M_inf=")[1].split()[0])
                except: pass
            continue
        t=ln.split()
        if len(t)<6: continue
        x.append(float(t[0])); cf.append(float(t[2])); cp.append(float(t[3])); qw.append(float(t[4]))
    return mach, np.array(x), np.array(cf), np.array(cp), np.array(qw)

def wall_line_Sx(gridfn):
    """Build S(x) from the grid wall line (block-1 jmin, one wedge plane)."""
    t=open(gridfn).read().split(); it=iter(t); nb=int(next(it))
    dims=[[int(next(it)) for _ in range(3)] for _ in range(nb)]
    vals=np.array([float(v) for v in it]); p=0; walls=[]
    for (ni,nj,nk) in dims:              # ni=streamwise, nj=wall-normal, nk=wedge
        n=ni*nj*nk
        X=vals[p:p+n].reshape(nk,nj,ni); Z=vals[p+2*n:p+3*n].reshape(nk,nj,ni); p+=3*n
        xw=X[0,0,:]; zw=Z[0,0,:]          # k=0 wedge plane, j=0 wall, all i
        walls.append((xw,zw))
    xw=np.concatenate([walls[0][0], walls[1][0]])
    zw=np.concatenate([walls[0][1], walls[1][1]])
    o=np.argsort(xw); xw=xw[o]; zw=zw[o]
    _,u=np.unique(np.round(xw,6),return_index=True); xw=xw[u]; zw=zw[u]
    ds=np.concatenate([[0.0], np.sqrt(np.diff(xw)**2+np.diff(zw)**2)])
    s=np.cumsum(ds)
    s -= np.interp(0.0, xw, s)            # S=0 at flare start (x=0)
    return xw, s

def Sof(x, xw, sw): return np.interp(x, xw, sw)

def load_dat(fn):
    d=[]
    if not os.path.exists(fn): return None
    for ln in open(fn):
        ln=ln.strip()
        if not ln or ln.startswith("#") or ln[0].isalpha() or ln.startswith("VARIABLES") or ln.startswith("ZONE"):
            continue
        t=ln.replace(",", " ").split()
        try: d.append([float(v) for v in t])
        except: pass
    return np.array(d) if d else None

mach, x, cf, cp, qw = read_cf(CF)
xw, sw = wall_line_Sx(GRID)
S = Sof(x, xw, sw)
pinf = 1.0/GAMMA
pwall = pinf + cp*0.5*mach*mach
# reference values at S=-6
pref = np.interp(SREF, S, pwall)
qref = np.interp(SREF, S, qw)
PwR = pwall/pref
QwR = qw/qref

# write a normalized comparison table
out="aswbli_wall_norm.dat"
with open(out,"w") as f:
    f.write("# S(cm)  Pw/Pw_-6  Qw/Qw_-6  Cf   (CuDAFLOW %s)\n"%CF)
    for i in range(len(S)):
        f.write("%.5e %.5e %.5e %.5e\n"%(S[i],PwR[i],QwR[i],cf[i]))
print("wrote", out, " stations=",len(S), " Sref pwall=%.4g qref=%.4g"%(pref,qref))
print("peak Pw/Pw_-6 = %.3f at S=%.2f ;  peak Qw/Qw_-6 = %.3f at S=%.2f"
      %(PwR.max(), S[np.argmax(PwR)], QwR.max(), S[np.argmax(QwR)]))

pw_e=load_dat("pw_exp.dat"); qw_e=load_dat("qw_exp.dat"); sa=load_dat("axiswblim7_wind_wall_sa.dat")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    ax[0].plot(S,PwR,'-',color='C0',lw=2,label='CuDAFLOW (SA)')
    if sa is not None: ax[0].plot(sa[:,0],sa[:,1],'--',color='C1',label='WIND-US SA')
    if pw_e is not None: ax[0].plot(pw_e[:,0],pw_e[:,1],'ks',ms=4,label='Experiment')
    ax[0].set_xlabel('S (cm)'); ax[0].set_ylabel('$P_w/P_{w,-6}$'); ax[0].set_title('Wall pressure')
    ax[0].set_xlim(-12,15); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(S,QwR,'-',color='C0',lw=2,label='CuDAFLOW (SA)')
    if sa is not None: ax[1].plot(sa[:,0],sa[:,2],'--',color='C1',label='WIND-US SA')
    if qw_e is not None: ax[1].plot(qw_e[:,0],qw_e[:,1],'ks',ms=4,label='Experiment')
    ax[1].set_xlabel('S (cm)'); ax[1].set_ylabel('$Q_w/Q_{w,-6}$'); ax[1].set_title('Wall heat transfer')
    ax[1].set_xlim(-12,15); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.suptitle('Kussoy M=7.11 axisymmetric SWBLI (20$^\\circ$ flare) — TMR axiswblim7')
    fig.tight_layout(); fig.savefig("aswbli_val.png",dpi=130)
    print("wrote aswbli_val.png")
except Exception as e:
    print("(matplotlib unavailable, wrote table only):", e)
