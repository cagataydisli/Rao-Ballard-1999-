"""Train the Fig 2d / Fig 6 network (tanh, kurtotic prior, 3x3 modules of 8x8, 64 level-2 units).

Level 1 is trained first (no level 2), then level 2 with U fixed (paper Methods); the k2 schedule restarts.

usage: python train_fig6.py [--seeds 0 1 2 3 4] [--prefix runs/fig6] [--set key=value ...]
       -> runs/fig6_s<seed>/{config.json, model.npz, train_log.json}
"""
import rb99  # noqa: F401  (pins BLAS threads)
import argparse
import json
import os
import time
from dataclasses import fields
from multiprocessing import Pool

import numpy as np

from rb99.fig6_model import Fig6Config, Fig6Net, Fig6Images


def parse_overrides(cfg, items):
    types = {f.name: f.type for f in fields(cfg)}
    for it in items or []:
        k, v = it.split("=", 1)
        cur = getattr(cfg, k)
        if isinstance(cur, bool):
            v = v.lower() in ("1", "true", "yes")
        else:
            v = type(cur)(v)
        setattr(cfg, k, v)
    return cfg


def train(cfg, verbose=True):
    rng = np.random.default_rng(cfg.seed)
    ims = Fig6Images(cfg)
    net = Fig6Net(cfg, rng)
    log = dict(l1=[], l2=[])
    t0 = time.time()
    rel = sp = 0.0
    for t in range(cfg.n_train1):                     # ---- phase 1: level 1 alone
        I = ims.sample(rng)
        out = net.learn_l1(I)
        r = out["r"][..., 0]
        e = I - np.tanh(net.U @ r)
        rel = 0.99 * rel + 0.01 * np.sum(e ** 2) / max(np.sum(I ** 2), 1e-12)
        sp = 0.99 * sp + 0.01 * np.mean(np.abs(r) > 0.1)
        if (t + 1) % 2000 == 0:
            row = dict(t=t + 1, k2=net.k2, rel_err=rel, frac_active=sp,
                       gain_min=float(net.gain.min()), gain_max=float(net.gain.max()))
            log["l1"].append(row)
            if verbose:
                print(f"[s{cfg.seed}] L1 {t+1:6d} k2={net.k2:.4f} relErr={rel:.3f} active={sp:.2f} "
                      f"gain={net.gain.min():.2f}-{net.gain.max():.2f} ({time.time()-t0:.0f}s)", flush=True)
    net.reset_k2(level=2)
    rel2 = 0.0
    for t in range(cfg.n_train2):                     # ---- phase 2: level 2, U fixed
        I = ims.sample(rng)
        out = net.learn_l2(I)
        rel2 = 0.99 * rel2 + 0.01 * np.sum(out["err"] ** 2) / max(np.sum(out["r"] ** 2), 1e-12)
        if (t + 1) % 2000 == 0:
            row = dict(t=t + 1, k2=net.k2, rel_err_td=rel2,
                       uh_norm=float(np.linalg.norm(net.Uh, axis=0).mean()))
            log["l2"].append(row)
            if verbose:
                print(f"[s{cfg.seed}] L2 {t+1:6d} k2={net.k2:.4f} |r-rtd|^2/|r|^2={rel2:.3f} "
                      f"|Uh|={row['uh_norm']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    log["eta"] = [float(net.eta(1)), float(net.eta(2))]
    return net, log


def run_one(args):
    seed, prefix, overrides = args
    cfg = parse_overrides(Fig6Config(seed=seed), overrides)
    out = f"{prefix}_s{seed}"
    os.makedirs(out, exist_ok=True)
    cfg.to_json(os.path.join(out, "config.json"))
    net, log = train(cfg)
    net.save(os.path.join(out, "model.npz"))
    with open(os.path.join(out, "train_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--prefix", default="runs/fig6")
    ap.add_argument("--set", nargs="*")
    a = ap.parse_args()
    jobs = [(s, a.prefix, a.set) for s in a.seeds]
    if len(jobs) == 1:
        print(run_one(jobs[0]))
    else:
        with Pool(min(len(jobs), os.cpu_count() or 1)) as p:
            for o in p.imap_unordered(run_one, jobs):
                print("done", o, flush=True)
