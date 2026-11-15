"""Hierarchical linear predictive-coding network (Rao & Ballard 1999, endstopping version).

Level 0: three overlapping 16x16 Gaussian-windowed image patches I_m.
Level 1: three modules, r_m (32 each), predict I_m via U_m      (I_m ~ U_m r_m)
Level 2: one module, r_h (128), predicts r = [r_1; r_2; r_3] via U_h  (r ~ U_h r_h = r_td)

Level-2 module uses its own bottom-up variance cfg.sigma2_l2 (see config.py).
Energy (paper eq 4-5 with Gaussian priors; exact when sigma2_l2 == sigma2_td):
  E = sum_m |I_m - U_m r_m|^2 / s2 + |r - U_h r_h|^2 / s2td
      + a1 |r|^2 + a2 |r_h|^2 + lam (|U|^2 + |U_h|^2)

Dynamics: dr/dt = -(k1/2) dE/dr (eq 7);  learning: dU/dt = -(k2/2) dE/dU (eq 9).
"""
import numpy as np


class RaoBallard99:
    def __init__(self, cfg, rng=None):
        self.cfg = cfg
        rng = rng or np.random.default_rng(cfg.seed)
        n_in = cfg.patch * cfg.patch
        U0 = rng.normal(0, cfg.init_std, (n_in, cfg.n1))
        self.U = [U0.copy() if cfg.tie_U else rng.normal(0, cfg.init_std, (n_in, cfg.n1))
                  for _ in range(cfg.n_modules)]
        sh = cfg.init_std if cfg.init_std_h < 0 else cfg.init_std_h
        self.Uh = rng.normal(0, sh, (cfg.n1 * cfg.n_modules, cfg.n2))
        self.k2 = cfg.k2_init
        self.n_seen = 0

    # ------------------------------------------------------------------ inference
    def _system(self, feedback=True, w1=None, w2=None):
        """Hessian-like matrix A and the map b = B @ [I_1;I_2;I_3] of the quadratic energy.
        Fixed point of eq 7 satisfies A x = b, x = [r; r_h]. Independent of the input."""
        c = self.cfg
        M, n1, n2 = c.n_modules, c.n1, c.n2
        nr = M * n1
        if feedback:
            A = np.zeros((nr + n2, nr + n2))
        else:
            A = np.zeros((nr, nr))
        for m, U in enumerate(self.U):
            s = slice(m * n1, (m + 1) * n1)
            A[s, s] += U.T @ U / c.sigma2
        A[:nr, :nr] += np.diag(np.full(nr, c.alpha1) if w1 is None else w1)
        if feedback:
            A[:nr, :nr] += np.eye(nr) / c.sigma2_td
            A[:nr, nr:] = -self.Uh / c.sigma2_td
            A[nr:, :nr] = -self.Uh.T / c.sigma2_l2
            A[nr:, nr:] = self.Uh.T @ self.Uh / c.sigma2_l2 + np.diag(np.full(n2, c.alpha2) if w2 is None else w2)
        elif c.no_fb_mode == "zero_td":
            # keep the (r_td - r)/s2td term but with r_td = 0
            A[:nr, :nr] += np.eye(nr) / c.sigma2_td
        return A

    def _rhs(self, inputs, feedback=True):
        c = self.cfg
        b = [U.T @ I / c.sigma2 for U, I in zip(self.U, inputs)]
        b = np.concatenate(b, axis=0)
        if feedback:
            b = np.concatenate([b, np.zeros((c.n2,) + b.shape[1:])], axis=0)
        return b

    def infer(self, inputs, feedback=True, A=None):
        """Steady-state responses. inputs: list of M arrays (256,) or (256, B).
        Returns dict with r (96,...), rh, rtd, err (= r - rtd)."""
        c = self.cfg
        nr = c.n_modules * c.n1
        if c.inference == "euler":
            return self.infer_euler(inputs, feedback)
        A = self._system(feedback) if A is None else A
        b = self._rhs(inputs, feedback)
        x = np.linalg.solve(A, b)
        if c.prior1 == "kurtotic" or (feedback and c.prior2 == "kurtotic"):
            x = self._irls(x, b, feedback)
        r = x[:nr]
        if feedback:
            rh = x[nr:]
            rtd = self.Uh @ rh
        else:
            rh = np.zeros((c.n2,) + r.shape[1:])
            rtd = np.zeros_like(r)
        return dict(r=r, rh=rh, rtd=rtd, err=r - rtd)

    def _irls(self, x, b, feedback, tol=1e-7, max_iter=200):
        """Fixed point of eq 7 with the kurtotic prior g(r) = alpha*sum log(1+r^2) (paper eq 6).
        Stationarity requires A(w) x = b with prior curvature w = alpha/(1+x^2): iterate (IRLS,
        a majorise-minimise scheme that decreases E monotonically)."""
        c = self.cfg
        nr = c.n_modules * c.n1
        single = x.ndim == 1
        X = x[:, None] if single else x
        B = b[:, None] if single else b
        for j in range(X.shape[1]):
            xj = X[:, j]
            for _ in range(max_iter):
                w1 = c.alpha1 / (1 + xj[:nr] ** 2) if c.prior1 == "kurtotic" else None
                w2 = None
                if feedback and c.prior2 == "kurtotic":
                    w2 = c.alpha2 / (1 + xj[nr:] ** 2)
                xn = np.linalg.solve(self._system(feedback, w1, w2), B[:, j])
                done = np.max(np.abs(xn - xj)) <= tol * (1e-12 + np.max(np.abs(xn)))
                xj = xn
                if done:
                    break
            X[:, j] = xj
        return X[:, 0] if single else X

    def infer_euler(self, inputs, feedback=True, n_iter=None, record=False):
        """Iterate eq 7 (and its level-2 analogue) from r = r_h = 0 with time step 1
        (i.e. each step changes r by k1 * (...)). Inputs: list of M arrays (256,) or (256, B)."""
        c = self.cfg
        n_iter = n_iter or c.n_iter
        M, n1 = c.n_modules, c.n1
        shp = inputs[0].shape[1:]
        b = [U.T @ I / c.sigma2 for U, I in zip(self.U, inputs)]
        G = [U.T @ U / c.sigma2 for U in self.U]
        r = np.zeros((M * n1,) + shp)
        rh = np.zeros((c.n2,) + shp)
        use_td = feedback or c.no_fb_mode == "zero_td"
        hist = []
        for _ in range(n_iter):
            rtd = self.Uh @ rh if feedback else 0.0
            dr = np.empty_like(r)
            for m in range(M):
                s_ = slice(m * n1, (m + 1) * n1)
                dr[s_] = b[m] - G[m] @ r[s_]
            if use_td:
                dr += (rtd - r) / c.sigma2_td
            dr -= c.alpha1 * (r / (1 + r ** 2) if c.prior1 == "kurtotic" else r)
            if feedback:
                prh = rh / (1 + rh ** 2) if c.prior2 == "kurtotic" else rh
                drh = self.Uh.T @ (r - self.Uh @ rh) / c.sigma2_l2 - c.alpha2 * prh
                rh = rh + c.k1 * drh
            r = r + c.k1 * dr
            if record:
                hist.append(r - (self.Uh @ rh if feedback else 0.0))
        if not np.all(np.isfinite(r)):
            raise FloatingPointError("euler inference diverged (k1 * lambda_max(A) > 2)")
        rtd = self.Uh @ rh if feedback else np.zeros_like(r)
        out = dict(r=r, rh=rh, rtd=rtd, err=r - rtd)
        if record:
            out["hist"] = np.array(hist)
        return out

    # ------------------------------------------------------------------ learning
    def learn(self, inputs, level2=True):
        """One training input (list of M patch vectors): converge r, then apply eq 9.
        level2=False: level-1-only phase (no feedback, U_h untouched)."""
        c = self.cfg
        out = self.infer(inputs, feedback=level2)
        r, rh = out["r"], out["rh"]
        n1 = c.n1
        dU = []
        for m in range(c.n_modules):
            rm = r[m * n1:(m + 1) * n1]
            e = inputs[m] - self.U[m] @ rm
            dU.append(np.outer(e, rm) / c.sigma2 - c.lam * self.U[m])
        if c.tie_U:
            g = sum(dU) / len(dU)
            dU = [g] * len(dU)
        for m in range(c.n_modules):
            self.U[m] = self.U[m] + self.k2 * dU[m]
        if level2:
            etd = r - self.Uh @ rh
            self.Uh += self.k2 * (np.outer(etd, rh) / c.sigma2_l2 - c.lam * self.Uh)
        self.n_seen += 1
        if self.n_seen % c.k2_every == 0:
            self.k2 /= c.k2_div
        return out

    # ------------------------------------------------------------------ io
    def save(self, path):
        np.savez(path, U=np.stack(self.U), Uh=self.Uh, k2=self.k2, n_seen=self.n_seen)

    def load(self, path):
        d = np.load(path)
        self.U = list(d["U"])
        self.Uh = d["Uh"]
        self.k2 = float(d["k2"])
        self.n_seen = int(d["n_seen"])
        return self
