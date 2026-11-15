"""Reproduce the endstopping figures (2b/c, 3c, 5a/b) for a trained run.

usage: python make_figures.py runs/default
"""
import rb99  # noqa: F401
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rb99.config import Config
from rb99.data import ImageSet
from rb99.model import RaoBallard99
from rb99.experiments import endstopping_summary

PAPER_HIST_FB = [0, 0, 0, 1, 1, 2, 6, 11, 6, 4, 1]
PAPER_HIST_NOFB = [11, 5, 2, 3, 2, 4, 2, 0, 2, 0, 1]


def tile(W, shape, ncol):
    n = W.shape[1]
    nrow = int(np.ceil(n / ncol))
    h, w = shape
    out = np.full((nrow * (h + 1), ncol * (w + 1)), np.nan)
    for k in range(n):
        v = W[:, k] / (np.abs(W[:, k]).max() + 1e-12)
        i, j = divmod(k, ncol)
        out[i * (h + 1): i * (h + 1) + h, j * (w + 1): j * (w + 1) + w] = v.reshape(h, w)
    return out


def level2_rfs(model, cfg, ims):
    """Effective level-2 RF in the 16x26 region: sum_m U_m @ U_h[block m] (windowed)."""
    h, w = ims.region_shape()
    n1 = cfg.n1
    rf = np.zeros((h, w, cfg.n2))
    for m in range(cfg.n_modules):
        blk = model.U[m] @ model.Uh[m * n1:(m + 1) * n1]          # (256, n2)
        blk = blk.reshape(cfg.patch, cfg.patch, cfg.n2) * ims.win[..., None]
        rf[:, m * cfg.offset: m * cfg.offset + cfg.patch] += blk
    return rf.reshape(h * w, cfg.n2)


def main(run):
    cfg = Config.from_json(os.path.join(run, "config.json"))
    ims = ImageSet(cfg)
    model = RaoBallard99(cfg).load(os.path.join(run, "model.npz"))
    res = endstopping_summary(model, ims, cfg)

    # Fig 2b/c
    fig, ax = plt.subplots(2, 1, figsize=(10, 6))
    ax[0].imshow(tile(model.U[1], (16, 16), 16), cmap="gray"); ax[0].set_title("Level 1 (central module), 32 units")
    ax[1].imshow(tile(level2_rfs(model, cfg, ims)[:, :24], ims.region_shape(), 8), cmap="gray")
    ax[1].set_title("Level 2, 24 of 128 units (effective RF)")
    for a in ax:
        a.axis("off")
    fig.savefig(os.path.join(run, "fig2_rfs.png"), dpi=110, bbox_inches="tight")

    # Fig 3c: two most endstopped units among the strongest responders
    fb = res["fb"]
    t = fb["tuning"]
    L = t["lengths"]
    s = slice(cfg.n1, 2 * cfg.n1)
    strong = np.argsort(-fb["peak"])[:12]
    # units whose endstopping is caused by feedback (large with FB, small without), as in Fig 3c/5a
    gain = fb["es"] - res["nofb"]["es"]
    pick = sorted(strong, key=lambda i: -gain[i])[:2]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, i in zip(ax, pick):
        r, td = t["r"][:, s][:, i], t["rtd"][:, s][:, i]
        sg = np.sign(r[np.abs(r).argmax()])
        a.plot(L, sg * r, "k--", label="r"); a.plot(L, sg * td, "k:", label="r_td")
        a.plot(L, fb["resp"][:, i], "k-x", label="error (r - r_td)")
        a.set_xlabel("Bar length (pixels)"); a.set_ylabel("Response"); a.set_title(f"unit {i}, ES={fb['es'][i]:.0f}%")
        ins = a.inset_axes([0.7, 0.35, 0.25, 0.25]); ins.imshow(sg * model.U[1][:, i].reshape(16, 16), cmap="gray"); ins.axis("off")
    ax[0].legend()
    fig.savefig(os.path.join(run, "fig3c_length_tuning.png"), dpi=110, bbox_inches="tight")

    # Fig 5a/b
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    i = pick[0]
    for key, style, lab in (("fb", "k-o", "with feedback"), ("nofb", "k:o", "without feedback")):
        y = res[key]["resp"][:, i]
        ax[0].plot(L, 100 * y / max(y.max(), 1e-12), style, ms=3, label=lab)
    ax[0].set_xlim(0, 20); ax[0].set_xlabel("Bar length (pixels)"); ax[0].set_ylabel("% maximum response"); ax[0].legend()
    x = np.arange(0, 101, 10)
    for a, key, paper, title in ((ax[1], "hist_fb", PAPER_HIST_FB, "with feedback"),
                                 (ax[2], "hist_nofb", PAPER_HIST_NOFB, "without feedback")):
        a.bar(x - 2, res[key], width=4, color="k", label="model")
        a.bar(x + 2, paper, width=4, color="0.6", label="paper")
        a.set_title(title); a.set_xlabel("Degree of endstopping (%)"); a.set_ylabel("Number of neurons"); a.legend()
    fig.savefig(os.path.join(run, "fig5_endstopping.png"), dpi=110, bbox_inches="tight")
    print(f"FB {res['n_endstopped_fb']}/32, noFB {res['n_endstopped_nofb']}/32, "
          f"opt len {res['mean_opt_len']:.2f}; figures written to {run}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/default")
