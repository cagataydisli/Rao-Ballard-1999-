"""Bar stimuli and the endstopping analyses of Figs 3 and 5."""
import numpy as np


def bar_canvas(length, width, contrast, canvas=(64, 74), center=None, angle=0.0, ss=8):
    """Anti-aliased dark bar (raw-contrast units) on a zero background.

    The bar is centred on ``center`` (row, col) and extends ``length`` px along ``angle``
    (0 = horizontal). Supersampling gives continuous dependence on length.
    """
    H, W = canvas
    cy, cx = center if center is not None else ((H - 1) / 2, (W - 1) / 2)
    off = (np.arange(ss) + 0.5) / ss - 0.5
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    acc = np.zeros((H, W))
    ca, sa = np.cos(angle), np.sin(angle)
    for dy in off:
        for dx in off:
            y = yy + dy - cy
            x = xx + dx - cx
            u = x * ca + y * sa       # along bar
            v = -x * sa + y * ca      # across bar
            acc += (np.abs(u) <= length / 2) & (np.abs(v) <= width / 2)
    return -contrast * acc / ss ** 2


def bar_inputs(ims, length, cfg, angle=0.0, dy=0.0, dx=0.0):
    """Bar centred on the central level-1 module -> list of module input vectors."""
    h, w = ims.region_shape()
    # zero background large enough that the DoG surround never sees the canvas edge (>= 4 sigma_s)
    pad = int(np.ceil(4 * max(cfg.dog_surround, cfg.dog_center))) + 8
    H, W = h + 2 * pad, w + 2 * pad
    cy = pad + (h - 1) / 2 + dy
    cx = pad + (w - 1) / 2 + dx
    raw = bar_canvas(length, cfg.bar_width, cfg.bar_contrast, (H, W), (cy, cx), angle)
    filt = ims.preprocess_stimulus(raw)
    return ims.split(filt[pad:pad + h, pad:pad + w])


def length_tuning(model, ims, cfg, feedback=True, lengths=None, angle=0.0):
    """Responses of all units for each bar length. Returns dict of arrays (n_len, 96)."""
    lengths = np.asarray(lengths if lengths is not None else cfg.bar_lengths, float)
    X = [bar_inputs(ims, L, cfg, angle, dy=cfg.bar_dy, dx=cfg.bar_dx) for L in lengths]
    inputs = [np.stack([x[m] for x in X], axis=1) for m in range(cfg.n_modules)]
    out = model.infer(inputs, feedback=feedback)
    return dict(lengths=lengths, **{k: v.T for k, v in out.items() if k in ("r", "rtd", "err", "rh")})


def readout(err, mode, r=None):
    """Turn error-unit outputs (n_len, n) into firing-rate-like responses.
    r (same shape) is used to choose each unit's sign: the polarity at which r peaks is 'on'."""
    if mode in ("rect", "signed_r"):
        ref = r if r is not None else err
        idx = np.argmax(np.abs(ref), axis=0)
        s = np.sign(ref[idx, np.arange(ref.shape[1])])
        s[s == 0] = 1
        e = err * s
        return np.maximum(e, 0) if mode == "rect" else e
    if mode == "abs":
        return np.abs(err)
    if mode == "signed":
        # sign chosen per neuron so that its largest-magnitude response is positive
        idx = np.argmax(np.abs(err), axis=0)
        s = np.sign(err[idx, np.arange(err.shape[1])])
        s[s == 0] = 1
        return err * s
    raise ValueError(mode)


def endstopping_index(resp, lengths, plateau_from):
    """(peak - plateau)/peak*100 per neuron, plateau = mean response for lengths > plateau_from."""
    peak = resp.max(axis=0)
    plateau = resp[lengths > plateau_from].mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        es = (peak - plateau) / peak * 100
    return np.nan_to_num(es), peak, plateau


def es_hist(es):
    """Fig 5b categories: degree of endstopping rounded to the nearest 10% (0,10,...,100)."""
    cat = np.clip(np.round(np.nan_to_num(np.asarray(es, float)) / 10), 0, 10).astype(int)
    return np.bincount(cat, minlength=11)


def endstopping_summary(model, ims, cfg, module=1):
    """Fig 5b statistics for the central level-1 module, with and without feedback."""
    n1 = cfg.n1
    s = slice(module * n1, (module + 1) * n1)
    res = {}
    for fb in (True, False):
        t = length_tuning(model, ims, cfg, feedback=fb)
        resp = readout(t["err"][:, s], cfg.response, t["r"][:, s])
        es, peak, plat = endstopping_index(resp, t["lengths"], cfg.plateau_from)
        opt_len = t["lengths"][resp.argmax(axis=0)]
        res["fb" if fb else "nofb"] = dict(es=es, peak=peak, plateau=plat, opt_len=opt_len,
                                           resp=resp, tuning=t)
    fb_es, nofb_es = res["fb"]["es"], res["nofb"]["es"]
    n_fb = int((fb_es > 50).sum())
    n_nofb = int((nofb_es > 50).sum())
    res["n_endstopped_fb"] = n_fb
    res["n_endstopped_nofb"] = n_nofb
    res["n_still_endstopped"] = int(((fb_es > 50) & (nofb_es > 50)).sum())
    res["reduction_pct"] = 100 * (1 - res["n_still_endstopped"] / max(n_fb, 1))
    res["hist_fb"] = es_hist(fb_es)
    res["hist_nofb"] = es_hist(nofb_es)
    es_mask = fb_es > 50
    res["mean_opt_len"] = float(res["fb"]["opt_len"][es_mask].mean()) if es_mask.any() else float("nan")
    return res
