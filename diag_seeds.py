"""Seed-averaged population contrast: python diag_seeds.py n_seeds key=val ...
contrast = (|e|/|r| at L=4) / (|e|/|r| at L=25) for the central module (paper ~10)."""
import rb99, sys, numpy as np
from multiprocessing import Pool
from rb99.config import Config
from train import train, parse_overrides
from rb99.experiments import length_tuning, endstopping_summary

def one(args):
    seed, ov = args
    cfg = parse_overrides(Config(), ov + [f"seed={seed}"])
    m, ims = train(cfg, verbose=False)
    t = length_tuning(m, ims, cfg); s = slice(32, 64)
    q = lambda L: np.linalg.norm(t["err"][L, s]) / max(np.linalg.norm(t["r"][L, s]), 1e-30)
    res = endstopping_summary(m, ims, cfg)
    sv = np.linalg.svd(m.U[1], compute_uv=False) ** 2
    return q(4), q(25), res["n_endstopped_fb"], res["n_endstopped_nofb"], int((sv > 0.05 * sv[0]).sum())

if __name__ == "__main__":
    n, ov = int(sys.argv[1]), sys.argv[2:]
    with Pool(min(n, 11)) as p:
        R = np.array(p.map(one, [(k, ov) for k in range(n)]))
    print(" ".join(ov), f"| e/r@4={R[:,0].mean():.3f} e/r@25={R[:,1].mean():.3f} contrast={np.mean(R[:,0]/R[:,1]):.2f} "
          f"fb={R[:,2].mean():.1f} nofb={R[:,3].mean():.1f} L1dims={R[:,4].mean():.0f}", flush=True)
