"""Train level 2 on top of a level-1 basis from fig6_l1fast.py and evaluate Fig 6.
usage: python fig6_l2sweep.py out.jsonl "basis.npz|seed|k=v k=v" ...   (alpha1 must be given to match the basis)
"""
import json, sys
from multiprocessing import Pool
import rb99  # noqa
import numpy as np
from rb99.fig6_model import Fig6Config, Fig6Images, Fig6Net
from rb99 import fig6_experiments as X
X.USE_PANELS = False   # this tool sets geometry/contrast itself
from train_fig6 import parse_overrides
from fig6_sweep import selected
from fig6_eval2 import fig6a


def build(basis, seed, ov):
    cfg = parse_overrides(Fig6Config(seed=seed), ov.split())
    rng = np.random.default_rng(seed + 1000)
    ims = Fig6Images(cfg)
    net = Fig6Net(cfg, rng)
    net.U = np.load(basis)["U"]
    net.reset_k2(level=2)
    rel = 0.0
    for _ in range(cfg.n_train2):
        o = net.learn_l2(ims.sample(rng))
        rel = 0.99 * rel + 0.01 * np.sum(o["err"] ** 2) / max(np.sum(o["r"] ** 2), 1e-12)
    return cfg, ims, net, rel


def job(spec):
    basis, seed, ov = spec.split("|")
    try:
        cfg, ims, net, rel = build(basis, int(seed), ov)
        out = dict(spec=spec, rel_td=round(float(rel), 3), uh=float(np.linalg.norm(net.Uh, axis=0).mean()))
        for k in (0.25, 0.5, 1.0):
            cfg.contrast = k
            for ro in ("rect", "abs"):
                X.READOUT = ro
                out[f"k{k:g}_{ro}"] = selected(net, ims, cfg)
            X.READOUT = "rect"
            v, rr = fig6a(net, ims, cfg)
            out[f"k{k:g}_drive"] = dict(a=[round(float(x), 3) for x in v], r=round(float(rr), 2))
        return out
    except Exception as e:  # noqa
        import traceback
        return dict(spec=spec, error=traceback.format_exc()[-400:])


if __name__ == "__main__":
    jobs = sys.argv[2:]
    with Pool(min(len(jobs), 12)) as p, open(sys.argv[1], "a") as f:
        for r in p.imap_unordered(job, jobs):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(json.dumps(r)[:120], flush=True)
