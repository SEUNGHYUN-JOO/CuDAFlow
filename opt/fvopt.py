"""fvopt — an a Python optimization front-end for cudaflow.

The user defines, in Python:
  * design variables  (FFD control-point displacements, with bounds/scaling),
  * an objective       as a callable of the CFD functionals {cd, cl, ...},
  * constraints        likewise,
and fvopt drives cudaflow's GPU discrete adjoint (the `ffd_eval` hook) to get the
functionals and their exact gradients w.r.t. the design variables, then hands
everything to pyOptSparse.

Objective/constraint gradients w.r.t. the design vector are formed by the chain
rule  dObj/dD = sum_f (dObj/df) * (df/dD), where df/dD comes from the adjoint
and dObj/df is obtained by differentiating the (cheap, scalar) Python callable.
That keeps the Python side fully flexible while the CFD sensitivities stay exact.
"""
import os, subprocess, hashlib, numpy as np

FUNCS = ["cd", "cl"]  # functionals cudaflow's ffd_eval reports (+ their gradients)


class CuDAFlowOpt:
    def __init__(self, exe, cfg_template, workdir, niter=None, verbose=True,
                 grad="adjoint", fd_step=1e-3):
        self.exe = os.path.abspath(exe)
        self.workdir = os.path.abspath(workdir)
        self.cfg_template = cfg_template          # dict of cudaflow cfg key->value
        self.niter = niter
        self.verbose = verbose
        self.grad = grad          # "adjoint" (cudaflow discrete adjoint) or "fd"
        self.fd_step = fd_step
        self.dvs = []          # list of (name, n, lower, upper, scale)
        self.ndv = 0
        self.obj = None        # (name, callable(funcs)->float)
        self.cons = []         # list of (name, callable, lower, upper)
        self._cache = {}
        self.history = []
        os.makedirs(self.workdir, exist_ok=True)

    # ---------- problem definition ----------
    def add_dv(self, name, n, lower=-0.05, upper=0.05, value=0.0, scale=1.0):
        self.dvs.append(dict(name=name, n=n, lower=lower, upper=upper,
                             value=value, scale=scale))
        self.ndv += n
        return self

    def set_objective(self, name, fn):
        self.obj = (name, fn); return self

    def add_constraint(self, name, fn, lower=None, upper=None):
        self.cons.append(dict(name=name, fn=fn, lower=lower, upper=upper)); return self

    # ---------- cudaflow evaluation (cached) ----------
    def _run(self, D, adjoint):
        key = (adjoint, hashlib.md5(np.ascontiguousarray(D).tobytes()).hexdigest())
        if key in self._cache:
            return self._cache[key]
        din = os.path.join(self.workdir, "design_in.txt")
        dout = os.path.join(self.workdir, "design_out.txt")
        np.savetxt(din, np.asarray(D).reshape(-1, 1))
        cfg = dict(self.cfg_template)
        cfg.update(ffd=1, ffd_eval=1, adjoint=1, design_in=din, design_out=dout)
        cfg["ffd_noadj"] = 0 if adjoint else 1     # forward-only for FD
        if self.niter is not None:
            cfg["niter"] = self.niter
        cfgpath = os.path.join(self.workdir, "run.cfg")
        with open(cfgpath, "w") as f:
            for k, v in cfg.items():
                f.write(f"{k} = {v}\n")
        if os.path.exists(dout):
            os.remove(dout)
        subprocess.run([self.exe, os.path.basename(cfgpath)], cwd=self.workdir,
                       check=True, stdout=subprocess.DEVNULL)
        vals = np.atleast_2d(np.loadtxt(dout))
        f = {name: float(vals[0][i]) for i, name in enumerate(FUNCS)}
        res = dict(funcs=f)
        if adjoint:                                # rows: dCD/dD dCL/dD
            res["grads"] = {name: vals[1:, i].astype(float) for i, name in enumerate(FUNCS)}
        self._cache[key] = res
        return res

    def _funcs(self, D):
        return self._run(D, adjoint=(self.grad == "adjoint"))["funcs"]

    def _func_grads(self, D):
        """df/dD for every CFD functional (adjoint, or central finite diff)."""
        if self.grad == "adjoint":
            return self._run(D, adjoint=True)["grads"]
        h = self.fd_step
        g = {k: np.zeros(self.ndv) for k in FUNCS}
        for i in range(self.ndv):
            Dp = np.array(D, float); Dp[i] += h
            Dm = np.array(D, float); Dm[i] -= h
            fp, fm = self._funcs(Dp), self._funcs(Dm)
            for k in FUNCS:
                g[k][i] = (fp[k] - fm[k]) / (2 * h)
        return g

    # ---------- chain-rule: dScalar/dD for a Python functional-callable ----------
    @staticmethod
    def _dfun_df(fn, f, eps=1e-6):
        base = fn(f)
        d = {}
        for k in FUNCS:
            fp = dict(f); fp[k] = f[k] + eps
            fm = dict(f); fm[k] = f[k] - eps
            d[k] = (fn(fp) - fn(fm)) / (2 * eps)
        return base, d

    def _grad_of(self, fn, D):
        val, dfdf = self._dfun_df(fn, self._funcs(D))
        fg = self._func_grads(D)
        g = np.zeros(self.ndv)
        for k in FUNCS:
            g += dfdf[k] * fg[k]
        return val, g

    # ---------- pyOptSparse callbacks ----------
    def _flat(self, xdict):
        return np.concatenate([np.atleast_1d(xdict[d["name"]]) for d in self.dvs])

    def _split(self, g):
        out, col = {}, 0
        for d in self.dvs:
            out[d["name"]] = g[col:col + d["n"]]; col += d["n"]
        return out

    def objfun(self, xdict):
        D = self._flat(xdict)
        f = self._funcs(D)
        funcs = {self.obj[0]: self.obj[1](f)}
        for c in self.cons:
            funcs[c["name"]] = c["fn"](f)
        self.history.append(dict(cd=f["cd"], cl=f["cl"], obj=funcs[self.obj[0]]))
        if self.verbose:
            print(f"    eval  CD={f['cd']:.6e}  CL={f['cl']:.6e}"
                  f"  {self.obj[0]}={funcs[self.obj[0]]:.6e}")
        return funcs, False

    def sens(self, xdict, funcs):
        D = self._flat(xdict)
        _, gobj = self._grad_of(self.obj[1], D)
        out = {self.obj[0]: self._split(gobj)}
        for c in self.cons:
            _, gc = self._grad_of(c["fn"], D)
            out[c["name"]] = self._split(gc)
        return out, False

    # ---------- run ----------
    def optimize(self, optimizer="SLSQP", maxit=20, options=None):
        from pyoptsparse import Optimization, OPT
        prob = Optimization("cudaflow shape optimization", self.objfun)
        for d in self.dvs:
            prob.addVarGroup(d["name"], d["n"], "c", value=d["value"],
                             lower=d["lower"], upper=d["upper"], scale=d["scale"])
        for c in self.cons:
            prob.addCon(c["name"], lower=c["lower"], upper=c["upper"])
        prob.addObj(self.obj[0])
        if self.verbose:
            print(prob)
        opt = OPT(optimizer, options=options or {"MAXIT": maxit, "ACC": 1e-7})
        sol = opt(prob, sens=self.sens)
        return sol
