"""Second network of Rao & Ballard (1999): the Fig 2d / Fig 6 network.

Level 0: a 14x14 image region, cut into nine overlapping 8x8 patches (3x3 grid, offset 3 px).
Level 1: nine modules (one shared U, 64x32), r_m (32 each), I_m ~ tanh(U r_m)
Level 2: one module, r_h (64), predicts r = [r_1; ...; r_9] (288) via r_td = tanh(U_h r_h)
Priors: kurtotic g(r) = alpha * sum log(1 + r_i^2) (paper eq 6) at both levels; h(U) = lam |U|^2.

Dynamics (paper eq 7, Euler with step k1*dt):
  dr/dt   = k1 [ U^T (f'(x) * (I - f(x))) / s2 + (r_td - r) / s2td - alpha1 r/(1+r^2) ],  x = U r
  drh/dt  = k1 [ U_h^T (f'(xh) * (r - f(xh))) / s2_l2 - alpha2 rh/(1+rh^2) ],         xh = U_h rh
Learning (paper eq 9):
  dU/dt   = k2 [ (f'(x) * (I - f(x))) r^T / s2 - lam U ]
plus the Olshausen & Field (1997) gain adaptation that keeps var(r_i) at cfg.var_goal.
Error-detecting neurons carry r - r_td.

Arrays: level-1 states are (n1, 9, B); r as a level-2 input vector is (9*n1, B), module-major.
"""
from dataclasses import dataclass, asdict
import json
import numpy as np
import scipy.io as sio


@dataclass
class Fig6Config:
    # ---------------- architecture ----------------
    patch: int = 8               # [PAPER] each level-1 module analyses an 8x8 region
    grid: int = 3                # [PAPER] nine modules in 3 rows x 3 columns
    offset: int = 3              # [PAPER] (derived) 3x3 overlapping 8x8 patches cover 14x14 => 3 px offset
    region: int = 14             # [PAPER] 14x14 level-2 region
    n1: int = 32                 # [PAPER] 32 units per level-1 module
    n2: int = 64                 # [PAPER] 64 level-2 units
    tie_U: bool = True           # [INFERRED] one U shared by the nine modules (Fig 2d shows one set of 32)
    tie_reduce: str = "sum"      # [INFERRED] eq 9 for a shared U: "sum" = gradient of the summed energy over the
                                 #            nine modules (exact); "mean" = averaged over modules

    # ---------------- objective / dynamics ----------------
    nonlin: str = "tanh"         # [PAPER] f(x) = tanh(x) at levels 1 and 2
    k1: float = 0.5              # [PAPER: other network] rate of descent for r
    dt: float = 1.0              # [INFERRED] Euler step = k1*dt, capped per level at 1/L (L = largest curvature
                                 #            of that level's linearised dynamics) so the iteration cannot diverge
    sigma2: float = 1.0          # [PAPER: other network] bottom-up noise variance
    sigma2_td: float = 10.0      # [PAPER: other network] top-down noise variance
    sigma2_l2: float = 1.0       # [INFERRED] bottom-up variance inside the level-2 module (modular PE, as config.py)
    alpha1: float = 0.044        # [INFERRED, deviates from 1.0 of the other network] = Olshausen & Field's
                                 #   sparsenet weighting (2*noise_var*beta = 2*0.01*2.2) with r = a/0.316. With alpha1=1
                                 #   and tanh-bounded inputs var(r) cannot reach a useful level (gain collapse)
    alpha2: float = 0.05         # [PAPER: other network] kurtotic prior weight, level 2
    lam: float = 0.02            # [PAPER: other network] Gaussian prior on U, U_h (weight decay)

    # ---------------- learning ----------------
    k2_init: float = 1.0         # [PAPER: other network] initial learning rate
    k2_div: float = 1.015        # [PAPER: other network] k2 divided by 1.015 ...
    k2_every: int = 40           # [PAPER: other network] ... every 40 training inputs
    k2_init_h: float = 0.01      # [INFERRED] initial k2 for U_h: k2=1 makes each update ~5x |U_h column| here
                                 #            (r has unit variance), U_h columns collapse onto one direction
    n_train1: int = 24000        # [INFERRED] level-1 inputs; paper k2 schedule continued to k2 ~ 1e-4
                                 #            (at 12000, k2 ~ 0.01, RFs still noisy)
    n_train2: int = 8000         # [INFERRED] level-2 inputs, k2 schedule restarted at k2_init_h
    n_iter_train: int = 200      # [INFERRED] Euler iterations per training input ("converge, then learn")
    gain_adapt: bool = True      # [PAPER] gain of each basis vector in U adapted -> equal var(r_i) (ref 26)
    gain_adapt_h: bool = False   # [INFERRED] literal reading: only U ("basis vectors in U"), not U_h
    var_goal: float = 0.1        # [INFERRED] target var(r_i). 0.1 is the only regime where 6b/6c effects appear (FINDINGS 10); 1.0 gives none
    var_eta: float = 0.01        # [INFERRED] running-average rate of var(r_i) (per training input)
    gain_exp: float = 0.02       # [INFERRED] gain update exponent (sparsenet's alpha)
                                 #   the gain is floored at sqrt(alpha1*sigma2): below it a smaller gain no longer
                                 #   raises var(r_i) (r ~ g p/(g^2 + alpha sigma2)), so the rule would kill the unit
    init_gain: float = 0.3       # [INFERRED] initial norm of each U column (~ sqrt(64 var(I) / (32 var_goal)))
    init_std_h: float = 0.05     # [INFERRED] std of initial U_h entries

    # ---------------- data ----------------
    images: str = "data/IMAGES.mat"    # [PAPER: ten prewhitened natural images] Olshausen's whitened set
    raw_images: str = "data/IMAGES_RAW.mat"  # [INFERRED] same images unwhitened; calibrates stimulus contrast
    input_scale: float = 1.0     # [INFERRED] multiplier on IMAGES.mat (as distributed: pixel std ~0.28)
    edge_margin: int = 4         # [INFERRED] avoid image borders when sampling

    # ---------------- evaluation ----------------
    n_iter_eval: int = 800       # [INFERRED] Euler iterations for "steady-state" responses
    contrast: float = 0.25       # [INFERRED] black element = -contrast raw-image std, white bg = 0; set so the
                                 #   best neuron's centre-grating response is ~0.6 (paper 0.76); see FINDINGS for 0.03-0.5
    whiten_stimuli: bool = True  # [INFERRED] stimuli pass through the same whitening filter as the images

    seed: int = 0

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            return cls(**json.load(f))


# ---------------------------------------------------------------------------- whitening
def whitening_filter(shape, f0=0.4):
    """Olshausen & Field's prewhitening filter R(f) = f exp(-(f/f0)^4), f in cycles/pixel.
    (IMAGES.mat = this filter applied to IMAGES_RAW.mat, rescaled; checked: r = 0.9995.)"""
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    rho = np.sqrt(fx ** 2 + fy ** 2)
    return rho * np.exp(-(rho / f0) ** 4)


def whiten(img):
    return np.real(np.fft.ifft2(np.fft.fft2(img) * whitening_filter(img.shape)))


class Fig6Images:
    """Training images (IMAGES.mat * input_scale) and the matching stimulus preprocessing.

    Stimulus contrast is in units of raw-image std: raw images are normalised to zero mean, unit std,
    whitened with the same filter, and ``self.gain`` maps that to the training-input scale."""

    def __init__(self, cfg):
        self.cfg = cfg
        arr = np.asarray(sio.loadmat(cfg.images)["IMAGES"], np.float64)
        self.images = [arr[:, :, i] * cfg.input_scale for i in range(arr.shape[2])]
        raw = np.asarray(sio.loadmat(cfg.raw_images)["IMAGESr"], np.float64)
        w = [whiten((raw[:, :, i] - raw[:, :, i].mean()) / raw[:, :, i].std()) for i in range(raw.shape[2])]
        self.gain = np.sqrt(np.mean([im.var() for im in self.images])) / np.sqrt(np.mean([x.var() for x in w]))
        self.input_std = float(np.sqrt(np.mean([im.var() for im in self.images])))

    def split(self, region):
        """14x14 region -> module inputs (64, 9); (14,14,B) -> (64, 9, B)."""
        c = self.cfg
        if region.ndim == 2:
            return self.split(region[..., None])[..., 0]
        out = []
        for i in range(c.grid):
            for j in range(c.grid):
                p = region[i * c.offset:i * c.offset + c.patch, j * c.offset:j * c.offset + c.patch]
                out.append(p.reshape(c.patch * c.patch, -1))
        return np.stack(out, axis=1)

    def sample(self, rng):
        c = self.cfg
        img = self.images[rng.integers(len(self.images))]
        e = c.edge_margin
        y = rng.integers(e, img.shape[0] - c.region - e)
        x = rng.integers(e, img.shape[1] - c.region - e)
        return self.split(img[y:y + c.region, x:x + c.region])

    def preprocess_stimulus(self, raw_canvas, pad=25):
        """raw_canvas: (14,14) or (14,14,B) raw-contrast stimulus on a zero (background) field.
        Embedded in a larger zero background, whitened, cropped back to 14x14, scaled by self.gain."""
        c = self.cfg
        x = raw_canvas if raw_canvas.ndim == 3 else raw_canvas[..., None]
        if not c.whiten_stimuli:
            return x * self.gain
        H = c.region + 2 * pad
        big = np.zeros((H, H, x.shape[2]))
        big[pad:pad + c.region, pad:pad + c.region] = x
        R = whitening_filter((H, H))[..., None]
        w = np.real(np.fft.ifft2(np.fft.fft2(big, axes=(0, 1)) * R, axes=(0, 1)))
        return w[pad:pad + c.region, pad:pad + c.region] * self.gain


# ---------------------------------------------------------------------------- model
def _prior_grad(r, alpha):
    """(1/2) g'(r) for g = alpha sum log(1+r^2)."""
    return alpha * r / (1.0 + r * r)


class Fig6Net:
    def __init__(self, cfg, rng=None):
        self.cfg = cfg
        rng = rng or np.random.default_rng(cfg.seed)
        n_in = cfg.patch * cfg.patch
        U = rng.normal(0, 1, (n_in, cfg.n1))
        self.U = cfg.init_gain * U / np.linalg.norm(U, axis=0)
        self.gain = np.full(cfg.n1, cfg.init_gain)
        self.Uh = rng.normal(0, cfg.init_std_h, (cfg.grid ** 2 * cfg.n1, cfg.n2))
        self.gain_h = np.linalg.norm(self.Uh, axis=0)
        self.svar = np.full(cfg.n1, cfg.var_goal)
        self.svar_h = np.full(cfg.n2, cfg.var_goal)
        self.k2 = cfg.k2_init
        self.n_seen = 0

    @property
    def M(self):
        return self.cfg.grid ** 2

    # ------------------------------------------------------------- inference
    def eta(self, level=1):
        """Euler step of a level: k1*dt, capped at 1/L of that level's linearised dynamics."""
        c = self.cfg
        if level == 1:
            L = np.linalg.eigvalsh(self.U.T @ self.U / c.sigma2).max() + c.alpha1 + 1 / c.sigma2_td
        else:
            L = np.linalg.eigvalsh(self.Uh.T @ self.Uh / c.sigma2_l2).max() + c.alpha2
        return min(c.k1 * c.dt, 1.0 / L)

    def infer(self, I, feedback=True, n_iter=None, record_module=None, r0=None):
        """Iterate eq 7 jointly for r and r_h from zero. I: (64, 9, B) or (64, 9).
        Returns r (n1,9,B), rh (n2,B), rtd (n1,9,B), err = r - rtd. With record_module=m also
        'hist': error r - r_td of module m at iterations 0..n_iter, shape (n_iter+1, n1, B)."""
        c = self.cfg
        single = I.ndim == 2
        if single:
            I = I[..., None]
        n_iter = n_iter or c.n_iter_eval
        B = I.shape[2]
        n1, M = c.n1, self.M
        eta = self.eta(1)
        eta_h = self.eta(2) if feedback else 0.0
        U, Uh = self.U, self.Uh
        r = np.zeros((n1, M, B)) if r0 is None else r0.copy()
        rh = np.zeros((c.n2, B))
        record = record_module is not None
        rtd = np.zeros_like(r)
        hist = [r[:, record_module] - rtd[:, record_module]] if record else None
        for _ in range(n_iter):
            x = np.einsum("pk,kmb->pmb", U, r)
            fx = np.tanh(x)
            g = (1 - fx * fx) * (I - fx)
            dr = np.einsum("pk,pmb->kmb", U, g) / c.sigma2 - _prior_grad(r, c.alpha1)
            if feedback:
                xh = Uh @ rh
                fh = np.tanh(xh)
                rtd = fh.reshape(M, n1, B).transpose(1, 0, 2)
                dr += (rtd - r) / c.sigma2_td
                rv = r.transpose(1, 0, 2).reshape(M * n1, B)
                drh = Uh.T @ ((1 - fh * fh) * (rv - fh)) / c.sigma2_l2 - _prior_grad(rh, c.alpha2)
                rh = rh + eta_h * drh
            r = r + eta * dr
            if record:
                m = record_module
                rtd_m = np.tanh(Uh[m * n1:(m + 1) * n1] @ rh) if feedback else 0.0
                hist.append(r[:, m] - rtd_m)
        if not np.all(np.isfinite(r)):
            raise FloatingPointError("Euler inference diverged; reduce cfg.dt")
        if feedback:
            rtd = np.tanh(Uh @ rh).reshape(M, n1, B).transpose(1, 0, 2)
        out = dict(r=r, rh=rh, rtd=rtd, err=r - rtd)
        if record:
            out["hist"] = np.array(hist)
        if single:
            out = {k: v[..., 0] for k, v in out.items()}
        return out

    # ------------------------------------------------------------- learning
    def _tick(self):
        self.n_seen += 1
        if self.n_seen % self.cfg.k2_every == 0:
            self.k2 /= self.cfg.k2_div

    def learn_l1(self, I):
        """Level-1 phase (no level 2 yet): converge r, eq 9 on U (shared: mean over modules), gain adaptation."""
        c = self.cfg
        out = self.infer(I[..., None], feedback=False, n_iter=c.n_iter_train)
        r = out["r"][..., 0]                                  # (n1, 9)
        fx = np.tanh(self.U @ r)
        g = (1 - fx * fx) * (I - fx)                          # (64, 9)
        dU = g @ r.T / c.sigma2
        if c.tie_reduce == "mean":
            dU = dU / self.M
        dU = dU - c.lam * self.U
        self.U = self.U + self.k2 * dU
        if c.gain_adapt:
            self.svar = (1 - c.var_eta) * self.svar + c.var_eta * np.mean(r * r, axis=1)
            self.gain = np.maximum(self.gain * (self.svar / c.var_goal) ** c.gain_exp,
                                   np.sqrt(c.alpha1 * c.sigma2))
            self.U = self.U * (self.gain / np.linalg.norm(self.U, axis=0))
        self._tick()
        return out

    def learn_l2(self, I):
        """Level-2 phase: U fixed; converge r and r_h jointly, eq 9 on U_h."""
        c = self.cfg
        out = self.infer(I[..., None], feedback=True, n_iter=c.n_iter_train)
        r, rh = out["r"][..., 0], out["rh"][:, 0]
        rv = r.T.reshape(-1)
        fh = np.tanh(self.Uh @ rh)
        dUh = np.outer((1 - fh * fh) * (rv - fh), rh) / c.sigma2_l2 - c.lam * self.Uh
        self.Uh = self.Uh + self.k2 * dUh
        if c.gain_adapt_h:
            self.svar_h = (1 - c.var_eta) * self.svar_h + c.var_eta * rh * rh
            self.gain_h = np.maximum(self.gain_h * (self.svar_h / c.var_goal) ** c.gain_exp,
                                     np.sqrt(c.alpha2 * c.sigma2_l2))
            self.Uh = self.Uh * (self.gain_h / np.linalg.norm(self.Uh, axis=0))
        self._tick()
        return out

    def reset_k2(self, level=1):
        self.k2 = self.cfg.k2_init if level == 1 else self.cfg.k2_init_h
        self.n_seen = 0

    # ------------------------------------------------------------- io
    def save(self, path):
        np.savez(path, U=self.U, Uh=self.Uh, gain=self.gain, svar=self.svar, k2=self.k2, n_seen=self.n_seen)

    def load(self, path):
        d = np.load(path)
        self.U, self.Uh = d["U"], d["Uh"]
        self.gain, self.svar = d["gain"], d["svar"]
        self.k2, self.n_seen = float(d["k2"]), int(d["n_seen"])
        return self
