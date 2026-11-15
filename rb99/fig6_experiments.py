"""Fig 6 analyses: responses of the central level-1 module's error-detecting neurons (r - r_td).

Response read-out ([INFERRED], same convention as the endstopping network's "rect"): each neuron's sign s is
the sign of its error to its own optimal centre-only stimulus; its response to any stimulus is max(s*(r - r_td), 0)
(one polarity of a bipolar error code, cf. Discussion). Steady state = after cfg.n_iter_eval Euler iterations.

Per neuron, the free stimulus parameters (orientation/phase of the grating, orientation/position of the bar
layout, orientation of the random texture) are set to those that maximise its centre-only response, as a
physiologist would. Panel conditions are then measured with these parameters.
"""
import functools
from dataclasses import replace

import numpy as np

from . import fig6_stimuli as S

# Per-panel stimulus settings ([INFERRED]; FINDINGS section 12). centre = rows/cols [lo, hi) of the centre square,
# contrast in raw-image std units, composition "post" = centre/surround combined after whitening (no filter spill).
# With USE_PANELS = False the functions use S.CENTRE, S.COMPOSE and cfg.contrast as they are.
USE_PANELS = True
# centre = (3, 11) is exactly the central module's 8x8 patch: with "post" composition its input is then identical in
# every condition, so any modulation is purely due to level-2 feedback (it is exactly 0 with feedback off).
PANELS = dict(a=dict(centre=(3, 11), contrast=0.25), b=dict(centre=(3, 11), contrast=0.25), c=dict(centre=(3, 11), contrast=0.25))


def _panel(name):
    def deco(fn):
        @functools.wraps(fn)
        def wrapped(net, ims, cfg, *a, **k):
            if not USE_PANELS:
                return fn(net, ims, cfg, *a, **k)
            old = S.CENTRE, S.COMPOSE
            S.CENTRE, S.COMPOSE = PANELS[name]["centre"], "post"
            try:
                return fn(net, ims, replace(cfg, contrast=PANELS[name]["contrast"]), *a, **k)
            finally:
                S.CENTRE, S.COMPOSE = old
        return wrapped
    return deco

CENTRE_MODULE = 4                 # module (row 1, col 1) of the 3x3 grid


def run_stimuli(net, ims, canvases, feedback=True, n_iter=None, record=False):
    """canvases: list of raw 14x14 stimuli -> dict with err (n1, B) of the centre module (+ hist)."""
    if isinstance(canvases[0], tuple):                 # S.COMPOSE == "post": (centre field, surround field) pairs
        m = S.centre_mask()[..., None]
        wc = ims.preprocess_stimulus(np.stack([c for c, _ in canvases], axis=-1))
        ws = ims.preprocess_stimulus(np.stack([s_ for _, s_ in canvases], axis=-1))
        I = ims.split(np.where(m, wc, ws))
    else:
        I = ims.split(ims.preprocess_stimulus(np.stack(canvases, axis=-1)))
    out = net.infer(I, feedback=feedback, n_iter=n_iter,
                    record_module=CENTRE_MODULE if record else None)
    res = dict(err=out["err"][:, CENTRE_MODULE], r=out["r"][:, CENTRE_MODULE], rtd=out["rtd"][:, CENTRE_MODULE])
    if record:
        res["hist"] = out["hist"]
    return res


READOUT = "abs"    # "rect": sign-aligned, half-wave rectified error; "abs": |r - r_td| (sign-aligned magnitude)


def _rect(x):
    """Response read-out of a (sign-aligned) error value."""
    return np.abs(x) if READOUT == "abs" else np.maximum(x, 0.0)


# ------------------------------------------------------------------ Fig 6a: gratings
@_panel("a")
def gratings(net, ims, cfg, n_theta=8, n_phase=4, period=4.0, feedback=True):
    thetas = np.arange(n_theta) * np.pi / n_theta
    phases = np.arange(n_phase) * period / n_phase
    keys, canv = [], []
    for ti, th in enumerate(thetas):
        for pi, ph in enumerate(phases):
            g = S.grating_set(th, ph, period, cfg.contrast)
            for k in ("centre", "iso", "surround"):
                keys.append((ti, pi, k)); canv.append(g[k])
            for j, o in enumerate(g["orth"]):
                keys.append((ti, pi, ("orth", j))); canv.append(o)
    err = run_stimuli(net, ims, canv, feedback)["err"]          # (n1, B)
    idx = {k: i for i, k in enumerate(keys)}
    n1 = err.shape[0]
    cen = np.array([[err[:, idx[(ti, pi, "centre")]] for pi in range(n_phase)] for ti in range(n_theta)])
    best = np.abs(cen).reshape(-1, n1).argmax(axis=0)            # per neuron
    out = {k: np.zeros(n1) for k in ("centre", "iso", "orth", "surround")}
    out["theta"] = np.zeros(n1); out["phase"] = np.zeros(n1)
    for n in range(n1):
        ti, pi = divmod(best[n], n_phase)
        s = np.sign(err[n, idx[(ti, pi, "centre")]]) or 1.0
        for k in ("centre", "iso", "surround"):
            out[k][n] = _rect(s * err[n, idx[(ti, pi, k)]])
        out["orth"][n] = np.mean([_rect(s * err[n, idx[(ti, pi, ("orth", j))]]) for j in range(4)])
        out["theta"][n] = np.degrees(thetas[ti]); out["phase"][n] = phases[pi]
    return out


# ------------------------------------------------------------------ Fig 6b: bar textures
@_panel("b")
def bar_textures(net, ims, cfg, shifts=(-1, 0, 1), feedback=True):
    conds = ("single", "homogeneous", "popout", "surround")
    keys, canv = [], []
    for v in (True, False):
        for dy in shifts:
            for dx in shifts:
                t = S.texture_set(v, (dy, dx), cfg.contrast)
                for k in conds:
                    keys.append((v, dy, dx, k)); canv.append(t[k])
    err = run_stimuli(net, ims, canv, feedback)["err"]
    idx = {k: i for i, k in enumerate(keys)}
    n1 = err.shape[0]
    variants = [(v, dy, dx) for v in (True, False) for dy in shifts for dx in shifts]
    single = np.array([err[:, idx[var + ("single",)]] for var in variants])   # (n_var, n1)
    best = np.abs(single).argmax(axis=0)
    out = {k: np.zeros(n1) for k in conds}
    out["vertical"] = np.zeros(n1, bool); out["shift"] = np.zeros((n1, 2))
    for n in range(n1):
        var = variants[best[n]]
        s = np.sign(err[n, idx[var + ("single",)]]) or 1.0
        for k in conds:
            out[k][n] = _rect(s * err[n, idx[var + (k,)]])
        out["vertical"][n] = var[0]; out["shift"][n] = var[1:]
    # sensitivity to the layout position: per neuron, fraction of the 9 positions (at its preferred
    # orientation) where pop-out > homogeneous (the paper notes displacement can flip the effect)
    flip = np.zeros(n1)
    for n in range(n1):
        v = variants[best[n]][0]
        c = 0
        for dy in shifts:
            for dx in shifts:
                s = np.sign(err[n, idx[(v, dy, dx, "single")]]) or 1.0
                c += _rect(s * err[n, idx[(v, dy, dx, "popout")]]) > _rect(s * err[n, idx[(v, dy, dx, "homogeneous")]])
        flip[n] = c / len(shifts) ** 2
    out["popout_gt_hom_frac_positions"] = flip
    return out


# ------------------------------------------------------------------ Fig 6c: random textures
@_panel("c")
def random_textures(net, ims, cfg, n_inst=24, n_time=70, tonic=(40, 70), seed=12345, feedback=True):
    """Time course (iterations 0..n_time) for homogeneous vs orientation-contrast random textures.
    Texture instances are fixed by `seed` (same instances for every network)."""
    rng = np.random.default_rng(seed)
    conds = ("centre", "homogeneous", "oc")
    sets = {True: [], False: []}
    for _ in range(n_inst):
        st = S.random_texture_set(rng, True, contrast=cfg.contrast)
        sets[True].append(st)
        sets[False].append({k: S._t(v) for k, v in st.items()})
    keys, canv = [], []
    for v in (True, False):
        for i, st in enumerate(sets[v]):
            for k in conds:
                keys.append((v, i, k)); canv.append(st[k])
    res = run_stimuli(net, ims, canv, feedback, n_iter=max(n_time, cfg.n_iter_eval), record=True)
    hist = res["hist"][:n_time + 1]                               # (T+1, n1, B)
    err = res["err"]
    idx = {k: i for i, k in enumerate(keys)}
    n1 = err.shape[0]
    out = dict(time=np.arange(n_time + 1))
    mean_centre = {v: np.array([[err[n, idx[(v, i, "centre")]] for i in range(n_inst)] for n in range(n1)])
                   for v in (True, False)}                        # (n1, n_inst)
    out["centre"] = np.zeros(n1)
    for k in ("homogeneous", "oc"):
        out[k] = np.zeros(n1); out[k + "_t"] = np.zeros((n1, n_time + 1))
    out["vertical"] = np.zeros(n1, bool)
    for n in range(n1):
        v = abs(mean_centre[True][n].mean()) >= abs(mean_centre[False][n].mean())
        s = np.sign(mean_centre[v][n].mean()) or 1.0
        out["vertical"][n] = v
        out["centre"][n] = np.mean([_rect(s * err[n, idx[(v, i, "centre")]]) for i in range(n_inst)])
        for k in ("homogeneous", "oc"):
            cols = [idx[(v, i, k)] for i in range(n_inst)]
            out[k][n] = np.mean(_rect(s * err[n, cols]))
            out[k + "_t"][n] = np.mean(_rect(s * hist[:, n][:, cols]), axis=1)
    a, b = tonic
    for k in ("homogeneous", "oc"):
        out[k + "_tonic"] = out[k + "_t"][:, a:b + 1].mean(axis=1)
    return out


# ------------------------------------------------------------------ summaries
def pct(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, 100.0 * (a - b) / b, np.nan)


def panel_metrics(ga, bt, rt):
    """Per-neuron metrics (arrays over the 32 centre-module neurons)."""
    m = {}
    m["a_suppression_pct"] = -pct(ga["iso"], ga["centre"])         # paper 85.3
    m["a_orth_enh_pct"] = pct(ga["orth"], ga["centre"])            # paper +19.1
    m["a_surround_rel"] = ga["surround"] / np.maximum(ga["centre"], 1e-12)   # paper 0.19/0.76 = 0.25
    m["a_order"] = (ga["iso"] < ga["centre"]) & (ga["orth"] > ga["centre"]) & (ga["surround"] < ga["centre"])
    m["a_iso_lt_c"] = ga["iso"] < ga["centre"]
    m["a_orth_gt_c"] = ga["orth"] > ga["centre"]
    m["a_sur_lt_c"] = ga["surround"] < ga["centre"]
    m["b_popout_vs_single_pct"] = pct(bt["popout"], bt["single"])    # paper +18.3
    m["b_hom_vs_single_pct"] = pct(bt["homogeneous"], bt["single"])  # paper -10.4
    m["b_surround_rel"] = bt["surround"] / np.maximum(bt["single"], 1e-12)  # paper 0.009
    m["b_popout_largest"] = (bt["popout"] > bt["single"]) & (bt["popout"] > bt["homogeneous"]) & (bt["popout"] > bt["surround"])
    m["b_order"] = m["b_popout_largest"] & (bt["homogeneous"] < bt["single"]) & (bt["surround"] < bt["homogeneous"])
    m["c_tonic_diff_pct"] = pct(rt["oc_tonic"], rt["homogeneous_tonic"])  # paper +93.5
    m["c_oc_gt_hom"] = rt["oc_tonic"] > rt["homogeneous_tonic"]
    return m


PAPER = dict(
    a=dict(centre=0.76, iso=0.11, orth=0.91, surround=0.19),
    b=dict(single=1.15, homogeneous=1.03, popout=1.36, surround=0.01),
    a_suppression_pct=85.3, a_orth_enh_pct=19.1, a_surround_rel=0.19 / 0.76,
    b_popout_vs_single_pct=100 * (1.36 - 1.15) / 1.15, b_hom_vs_single_pct=100 * (1.03 - 1.15) / 1.15,
    b_surround_rel=0.01 / 1.15, c_tonic_diff_pct=93.5,
)
