"""Diagnostics for one configuration: python diag.py key=val key=val ...
Prints r-covariance spectrum, level-2 spectrum, error/r ratio vs bar length, endstopping counts."""
import rb99, sys, numpy as np
from rb99.config import Config
from train import train, parse_overrides
from rb99.experiments import length_tuning, endstopping_summary

def diag(cfg):
    m, ims = train(cfg, verbose=False)
    rng = np.random.default_rng(1)
    R = np.stack([m.infer(ims.sample(rng))["r"] for _ in range(3000)])
    ev = np.linalg.eigvalsh(np.cov(R.T))[::-1]
    ev1 = np.linalg.eigvalsh(np.cov(R[:, 32:64].T))[::-1]
    t = length_tuning(m, ims, cfg)
    s = slice(32, 64)
    rel = {L: np.linalg.norm(t["err"][L, s]) / max(np.linalg.norm(t["r"][L, s]), 1e-30) for L in (2, 4, 6, 9, 12, 18, 25)}
    res = endstopping_summary(m, ims, cfg)
    # inter-module correlation of the same unit (central vs left module), averaged over active units
    Rc, Rl = R[:, 32:64], R[:, 0:32]
    rho = [np.corrcoef(Rc[:, i], Rl[:, i])[0, 1] for i in range(32) if Rc[:, i].std() > 1e-6]
    return dict(rho=round(float(np.mean(rho)), 3), n_l1_active=int((ev1 > 1e-3 * ev1[0]).sum()), varR_top=float(ev[0]),
                n_l2=int((np.linalg.svd(m.Uh, compute_uv=False) ** 2 > cfg.alpha2).sum()),
                e_over_r={k: round(float(v), 3) for k, v in rel.items()},
                fb=res["n_endstopped_fb"], nofb=res["n_endstopped_nofb"],
                hist_fb=res["hist_fb"].tolist(), opt=round(res["mean_opt_len"], 2))

if __name__ == "__main__":
    cfg = parse_overrides(Config(n_train=12000), sys.argv[1:])
    print(" ".join(sys.argv[1:]), "->", diag(cfg), flush=True)
