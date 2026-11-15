"""Seed-averaged random search over the INFERRED parameters, scored against Fig 5 of the paper.

usage:
  python rsearch.py search out.jsonl N_CONFIGS [seeds=0,1,2]
  python rsearch.py validate out.jsonl TOPK val.jsonl [seeds=10,11,12,13,14]   # held-out seeds
Score (lower is better), computed on SEED-AVERAGED statistics:
  |fb-28| + |nofb-5| + 0.5*(|hist_fb-paper|_1 + |hist_nofb-paper|_1)/2 + |opt_len-4.5|
"""
import json
import sys
from multiprocessing import Pool

import rb99  # noqa: F401
import numpy as np
from rb99.config import Config
from train import train
from rb99.experiments import endstopping_summary

P_FB = np.array([0, 0, 0, 1, 1, 2, 6, 11, 6, 4, 1])
P_NOFB = np.array([11, 5, 2, 3, 2, 4, 2, 0, 2, 0, 1])
IMAGE_SETS = [(0, 1, 2, 3, 4), (5, 6, 7, 8, 9), (0, 2, 4, 6, 8), (1, 3, 5, 7, 9)]


def sample(rng):
    return dict(
        dog_center=float(rng.choice([0.8, 1.0, 1.3])),
        dog_surround=float(rng.choice([4.0, 6.0, 8.0, 12.0, 16.0, 30.0])),
        window_sigma=float(np.round(rng.uniform(2.5, 4.0), 2)),
        input_std=float(np.round(np.exp(rng.uniform(np.log(0.08), np.log(0.4))), 3)),
        bar_width=float(rng.choice([1.0, 2.0, 3.0])),
        image_ids=IMAGE_SETS[rng.integers(len(IMAGE_SETS))],
        n_train=int(rng.choice([3000, 5000, 8000])),
    )


def sample2(rng):
    """Extended space: unbalanced DoG (dog_weight < 1) and object photos, small-scale regime."""
    photos = rng.random() < 0.5
    return dict(
        images="data/photos.npz" if photos else "data/IMAGES_RAW.mat",
        image_ids=(0, 1, 2, 3, 4) if photos else IMAGE_SETS[rng.integers(len(IMAGE_SETS))],
        dog_center=float(rng.choice([1.0, 1.5])),
        dog_surround=float(rng.choice([3.0, 4.0, 6.0, 8.0, 12.0])),
        dog_weight=float(rng.choice([0.3, 0.5, 0.65, 0.8, 0.9])),
        window_sigma=float(np.round(rng.uniform(2.5, 4.5), 2)),
        input_std=float(np.round(np.exp(rng.uniform(np.log(0.08), np.log(0.6))), 3)),
        bar_width=float(rng.choice([1.0, 2.0, 3.0])),
        n_train=5000,
    )


def sample3(rng):
    """Focused space: object photos, unbalanced DoG, horizontally offset bar."""
    return dict(
        images="data/photos.npz", image_ids=(0, 1, 2, 3, 4),
        dog_center=float(rng.choice([1.0, 1.5])),
        dog_surround=float(rng.choice([3.0, 4.0, 6.0, 8.0, 12.0])),
        dog_weight=float(rng.choice([0.5, 0.65, 0.8])),
        window_sigma=float(np.round(rng.uniform(3.0, 4.3), 2)),
        input_std=float(np.round(np.exp(rng.uniform(np.log(0.09), np.log(0.2))), 3)),
        bar_width=float(rng.choice([1.0, 2.0, 3.0])),
        bar_dx=float(rng.choice([0.5, 0.75, 1.0, 1.25, 1.5])),
        n_train=5000,
    )


def run_one(args):
    params, seed = args
    cfg = Config(**params, seed=seed)
    model, ims = train(cfg, verbose=False)
    sv = np.linalg.svd(model.U[1], compute_uv=False) ** 2
    out = dict(dims=int((sv > 0.05 * sv[0]).sum()))
    for resp in ("rect", "signed_r"):
        cfg.response = resp
        res = endstopping_summary(model, ims, cfg)
        out[resp] = dict(fb=res["n_endstopped_fb"], nofb=res["n_endstopped_nofb"], opt=res["mean_opt_len"],
                         hf=res["hist_fb"].tolist(), hn=res["hist_nofb"].tolist())
    return out


def aggregate(runs, resp):
    fb = np.mean([r[resp]["fb"] for r in runs])
    nofb = np.mean([r[resp]["nofb"] for r in runs])
    opt = np.nanmean([r[resp]["opt"] for r in runs])
    hf = np.mean([r[resp]["hf"] for r in runs], 0)
    hn = np.mean([r[resp]["hn"] for r in runs], 0)
    score = abs(fb - 28) + abs(nofb - 5) + 0.5 * (np.abs(hf - P_FB).sum() + np.abs(hn - P_NOFB).sum()) / 2
    score += abs(opt - 4.5) if np.isfinite(opt) else 10
    return dict(fb=fb, nofb=nofb, opt=opt, hf=hf.round(1).tolist(), hn=hn.round(1).tolist(),
                fb_range=[min(r[resp]["fb"] for r in runs), max(r[resp]["fb"] for r in runs)], score=float(score))


def evaluate(configs, seeds, out_path):
    tasks = [(c, s) for c in configs for s in seeds]
    with Pool(11) as p:
        res = p.map(run_one, tasks, chunksize=1)
    with open(out_path, "a") as f:
        for i, c in enumerate(configs):
            runs = res[i * len(seeds):(i + 1) * len(seeds)]
            row = dict(params=c, seeds=list(seeds), dims=float(np.mean([r["dims"] for r in runs])),
                       rect=aggregate(runs, "rect"), signed_r=aggregate(runs, "signed_r"))
            f.write(json.dumps(row) + "\n")


def parse_seeds(argv, default):
    for a in argv:
        if a.startswith("seeds="):
            return [int(x) for x in a[6:].split(",")]
    return default


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode in ("search", "search2", "search3"):
        n = int(sys.argv[3])
        fn, sd = {"search": (sample, 12345), "search2": (sample2, 777), "search3": (sample3, 4242)}[mode]
        rng = np.random.default_rng(sd)
        configs = [fn(rng) for _ in range(n)]
        evaluate(configs, parse_seeds(sys.argv, [0, 1, 2]), sys.argv[2])
    elif mode == "validate":
        rows = [json.loads(l) for l in open(sys.argv[2])]
        rows.sort(key=lambda r: min(r["rect"]["score"], r["signed_r"]["score"]))
        configs = [r["params"] for r in rows[: int(sys.argv[3])]]
        for c in configs:
            c["image_ids"] = tuple(c["image_ids"])
        evaluate(configs, parse_seeds(sys.argv, [10, 11, 12, 13, 14]), sys.argv[4])
    elif mode == "eval":   # python rsearch.py eval out.jsonl seeds=.. key=val ... (one config, Config overrides)
        from train import parse_overrides
        ov = [a for a in sys.argv[3:] if not a.startswith("seeds=")]
        c0, c1 = Config(), parse_overrides(Config(), ov)
        params = {k: getattr(c1, k) for k in vars(c0) if getattr(c1, k) != getattr(c0, k)}
        evaluate([params], parse_seeds(sys.argv, [0, 1, 2, 3, 4]), sys.argv[2])
    elif mode == "show":
        rows = [json.loads(l) for l in open(sys.argv[2])]
        key = sys.argv[3] if len(sys.argv) > 3 else "rect"
        rows.sort(key=lambda r: r[key]["score"])
        for r in rows[: int(sys.argv[4]) if len(sys.argv) > 4 else 15]:
            a = r[key]
            print(f"{a['score']:5.1f} fb={a['fb']:4.1f}{a['fb_range']} nofb={a['nofb']:4.1f} opt={a['opt']:.1f} "
                  f"dims={r['dims']:.0f} hf={a['hf']} hn={a['hn']} | {r['params']}")
