"""Train the endstopping network (Figs 2b/c, 3, 5) and print the Fig 5b statistics.

usage: python train.py [--out runs/default] [--set key=value ...]
"""
import rb99  # noqa: F401  (pins BLAS threads)
import argparse
import os
import time
import numpy as np

from rb99.config import Config
from rb99.data import ImageSet
from rb99.model import RaoBallard99
from rb99.experiments import endstopping_summary


def parse_overrides(cfg, items):
    for it in items or []:
        k, v = it.split("=", 1)
        cur = getattr(cfg, k)
        if isinstance(cur, tuple):
            v = tuple(int(x) for x in v.split(","))
        elif isinstance(cur, bool):
            v = v.lower() in ("1", "true", "yes")
        else:
            v = type(cur)(v)
        setattr(cfg, k, v)
    return cfg


def train(cfg, verbose=True):
    rng = np.random.default_rng(cfg.seed)
    ims = ImageSet(cfg)
    model = RaoBallard99(cfg, rng)
    t0 = time.time()
    for _ in range(cfg.l1_pretrain):
        model.learn(ims.sample(rng), level2=False)
    if cfg.l1_pretrain:
        model.k2, model.n_seen = cfg.k2_init, 0
    err1 = err2 = 0.0
    for t in range(cfg.n_train):
        inputs = ims.sample(rng)
        out = model.learn(inputs)
        e1 = sum(np.sum((I - U @ out["r"][m * cfg.n1:(m + 1) * cfg.n1]) ** 2)
                 for m, (I, U) in enumerate(zip(inputs, model.U)))
        err1 = 0.99 * err1 + 0.01 * e1 / sum(np.sum(I ** 2) for I in inputs)
        err2 = 0.99 * err2 + 0.01 * np.sum(out["err"] ** 2) / max(np.sum(out["r"] ** 2), 1e-12)
        if verbose and (t + 1) % 2000 == 0:
            print(f"  {t+1:6d}  k2={model.k2:.4f}  relErr L1={err1:.3f}  L2={err2:.3f}  "
                  f"|U|={np.mean([np.linalg.norm(U, axis=0).mean() for U in model.U]):.2f}  "
                  f"|Uh|={np.linalg.norm(model.Uh, axis=0).mean():.3f}  ({time.time()-t0:.0f}s)")
    return model, ims


def report(res):
    print(f"endstopped (>50%) with FB: {res['n_endstopped_fb']}/32 (paper 28/32)")
    print(f"endstopped without FB:     {res['n_endstopped_nofb']}/32 (paper 5/32)")
    print(f"reduction: {res['reduction_pct']:.0f}% (paper 82%)")
    print(f"hist FB   : {res['hist_fb'].tolist()}   (paper [0,0,0,1,1,2,6,11,6,4,1])")
    print(f"hist noFB : {res['hist_nofb'].tolist()}   (paper [11,5,2,3,2,4,2,0,2,0,1])")
    print(f"mean optimal bar length (endstopped units): {res['mean_opt_len']:.2f} px (paper ~4.5)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/default")
    ap.add_argument("--set", nargs="*")
    a = ap.parse_args()
    cfg = parse_overrides(Config(), a.set)
    os.makedirs(a.out, exist_ok=True)
    cfg.to_json(os.path.join(a.out, "config.json"))
    model, ims = train(cfg)
    model.save(os.path.join(a.out, "model.npz"))
    report(endstopping_summary(model, ims, cfg))
