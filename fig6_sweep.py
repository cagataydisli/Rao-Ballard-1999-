"""Sweep unstated Fig-6-network parameters (single seed per job, jobs in parallel).

usage: python fig6_sweep.py out.jsonl SEED "k=v k=v" "k=v ..." ...
Jobs whose level-1 settings equal the defaults reuse U from runs/fig6_s<SEED> (level 2 retrained).
Each trained net is evaluated for several centre sizes of the stimuli.
"""
import json
import os
import sys
from multiprocessing import Pool

import rb99  # noqa: F401
import numpy as np
from rb99.fig6_model import Fig6Config, Fig6Images, Fig6Net
from rb99 import fig6_experiments as X
X.USE_PANELS = False   # this tool sets geometry/contrast itself
from rb99 import fig6_stimuli as S
from train_fig6 import parse_overrides, train

L1_KEYS = ("alpha1", "var_goal", "n_train1", "input_scale", "tie_reduce", "init_gain", "gain_exp", "var_eta",
           "sigma2", "lam", "k2_init")


def selected(net, ims, cfg):
    ga = X.gratings(net, ims, cfg)
    bt = X.bar_textures(net, ims, cfg)
    rt = X.random_textures(net, ims, cfg)
    a, b, c = int(np.argmax(ga["centre"])), int(np.argmax(bt["single"])), int(np.argmax(rt["centre"]))
    m = X.panel_metrics(ga, bt, rt)
    resp = ga["centre"] >= 0.5 * ga["centre"].max()
    return dict(a=[round(float(ga[k][a]), 3) for k in ("centre", "iso", "orth", "surround")],
                b=[round(float(bt[k][b]), 3) for k in ("single", "homogeneous", "popout", "surround")],
                c=[round(float(rt[k][c]), 4) for k in ("homogeneous_tonic", "oc_tonic")],
                a_sup=round(float(m["a_suppression_pct"][a]), 1), a_orth=round(float(m["a_orth_enh_pct"][a]), 1),
                a_sup_pop=round(float(np.median(m["a_suppression_pct"][resp])), 1),
                a_orth_pop=round(float(np.median(m["a_orth_enh_pct"][resp])), 1),
                b_pop=round(float(m["b_popout_vs_single_pct"][b]), 1), b_hom=round(float(m["b_hom_vs_single_pct"][b]), 1),
                c_diff=round(float(m["c_tonic_diff_pct"][c]), 1))


def job(args):
    seed, ov = args
    cfg = parse_overrides(Fig6Config(seed=seed), ov.split())
    base = Fig6Config(seed=seed)
    try:
        src = f"runs/fig6_s{seed}/model.npz"
        if all(getattr(cfg, k) == getattr(base, k) for k in L1_KEYS) and os.path.exists(src):
            n1 = cfg.n_train1
            cfg.n_train1 = 0
            rng = np.random.default_rng(seed + 1000)
            ims = Fig6Images(cfg)
            net = Fig6Net(cfg, rng)
            net.U = np.load(src)["U"]
            net.reset_k2(level=2)
            for _ in range(cfg.n_train2):
                net.learn_l2(ims.sample(rng))
            cfg.n_train1 = n1
        else:
            net, _ = train(cfg, verbose=False)
            ims = Fig6Images(cfg)
        out = dict(ov=ov, seed=seed, uh=float(np.linalg.norm(net.Uh, axis=0).mean()))
        base_contrast = cfg.contrast
        for cen in ((2, 12), (3, 11)):
            for mult in (1.0, 2.0):
                for ro in ("rect", "abs"):
                    S.CENTRE = cen
                    X.READOUT = ro
                    cfg.contrast = base_contrast * mult
                    out[f"c{cen[1]-cen[0]}_k{cfg.contrast:g}_{ro}"] = selected(net, ims, cfg)
        X.READOUT = "rect"
        cfg.contrast = base_contrast
        return out
    except Exception as e:  # noqa
        return dict(ov=ov, seed=seed, error=repr(e))


if __name__ == "__main__":
    seed = int(sys.argv[2])
    jobs = [(seed, ov) for ov in sys.argv[3:]]
    with Pool(min(len(jobs), 11)) as p, open(sys.argv[1], "a") as f:
        for r in p.imap_unordered(job, jobs):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(json.dumps(r)[:150], flush=True)
