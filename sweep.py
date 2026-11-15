"""Grid search over the INFERRED parameters, scored against the paper's Fig 5 numbers.

usage: python sweep.py grid.json out.jsonl [n_proc]
grid.json: {"param": [values, ...], ...}  (cartesian product; untouched params keep defaults)
Each trained model is evaluated for every (response, no_fb_mode) read-out variant.
"""
import itertools
import json
import sys
from multiprocessing import Pool

import rb99  # noqa: F401  (pins BLAS threads)
import numpy as np
from rb99.config import Config
from train import train
from rb99.experiments import endstopping_summary

PAPER_HIST_FB = np.array([0, 0, 0, 1, 1, 2, 6, 11, 6, 4, 1])    # Fig 5b, categories 0,10,...,100 %
PAPER_HIST_NOFB = np.array([11, 5, 2, 3, 2, 4, 2, 0, 2, 0, 1])


def score(res):
    s = abs(res["n_endstopped_fb"] - 28) + abs(res["n_endstopped_nofb"] - 5)
    s += 0.5 * (np.abs(res["hist_fb"] - PAPER_HIST_FB).sum() + np.abs(res["hist_nofb"] - PAPER_HIST_NOFB).sum()) / 2
    s += abs(res["mean_opt_len"] - 4.5) if np.isfinite(res["mean_opt_len"]) else 10
    return float(s)


def run(params):
    cfg = Config(**params)
    try:
        model, ims = train(cfg, verbose=False)
    except Exception as e:  # noqa
        return [dict(params=params, error=repr(e))]
    sv1 = np.linalg.svd(model.U[1], compute_uv=False)
    n_active = int((sv1 ** 2 > 0.05 * sv1[0] ** 2).sum())
    A = model._system(True)
    k1lmax = float(cfg.k1 * np.linalg.eigvalsh((A + A.T) / 2).max())
    rows = []
    for resp in ("rect", "abs", "signed_r"):
        for nofb in ("remove", "zero_td"):
            cfg.response, cfg.no_fb_mode = resp, nofb
            res = endstopping_summary(model, ims, cfg)
            rows.append(dict(params=params, response=resp, no_fb_mode=nofb,
                             n_fb=res["n_endstopped_fb"], n_nofb=res["n_endstopped_nofb"],
                             red=res["reduction_pct"], hist_fb=res["hist_fb"].tolist(),
                             hist_nofb=res["hist_nofb"].tolist(), opt_len=res["mean_opt_len"],
                             Uh_norm=float(np.linalg.norm(model.Uh, axis=0).mean()),
                             n_active=n_active, k1lmax=k1lmax, score=score(res)))
    return rows


if __name__ == "__main__":
    grid = json.load(open(sys.argv[1]))
    keys = list(grid)
    combos = [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 11
    with Pool(nproc) as p, open(sys.argv[2], "w") as f:
        for rows in p.imap_unordered(run, combos):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
    print("done", len(combos))
