"""Fig 6a with the centre/surround mask applied AFTER whitening (no filter spill into the centre) and several centre sizes.
python fig6_geom.py run1 run2 ...   Values: s*(r - r_td) of one centre-module unit; rule 'drive' = largest |r| to centre-only,
'err' = largest |r - r_td| to centre-only."""
import sys
import rb99  # noqa
import numpy as np
from rb99.fig6_model import Fig6Config, Fig6Images, Fig6Net
from rb99 import fig6_stimuli as S


def conditions(ims, contrast, lo, hi, period=4.0):
    m = np.zeros((14, 14), bool); m[lo:hi, lo:hi] = True
    thetas = np.arange(8) * np.pi / 8; phases = np.arange(4) * period / 4
    full = np.stack([S.grating(th, ph, period, contrast) for th in thetas for ph in phases], -1)      # (14,14,32)
    W = ims.preprocess_stimulus(full)
    Wo = W.reshape(14, 14, 8, 4)[:, :, (np.arange(8) + 4) % 8].reshape(14, 14, 32)                     # orthogonal, same phase idx
    mm = m[..., None]
    conds = dict(centre=W * mm, iso=W, surround=W * ~mm)
    for j in range(4):
        Wj = Wo.reshape(14, 14, 8, 4)[:, :, :, (np.arange(4) + j) % 4].reshape(14, 14, 32)
        conds[f"orth{j}"] = W * mm + Wj * ~mm
    return conds


def run(net, ims, contrast, lo, hi):
    conds = conditions(ims, contrast, lo, hi)
    keys = list(conds)
    out = net.infer(ims.split(np.concatenate([conds[k] for k in keys], -1)))
    r = out["r"][:, 4].reshape(-1, len(keys), 32); rtd = out["rtd"][:, 4].reshape(-1, len(keys), 32)
    en = np.linalg.norm(out["r"], axis=0).reshape(9, len(keys), 32)
    res = {}
    for rule in ("drive", "err"):
        sc = np.abs(r[:, 0]) if rule == "drive" else np.abs(r[:, 0] - rtd[:, 0])
        n, j = np.unravel_index(sc.argmax(), sc.shape)
        s = np.sign(r[n, 0, j] if rule == "drive" else r[n, 0, j] - rtd[n, 0, j]) or 1.0
        e = s * (r[n, :, j] - rtd[n, :, j])
        v = [e[0], e[1], np.mean(e[3:7]), e[2]]
        res[rule] = dict(v=v, r=s * r[n, 0, j], soc=float(np.sqrt(np.mean(np.delete(en[:, 0, j], 4) ** 2)) / en[4, 0, j]))
    return res


if __name__ == "__main__":
    runs = sys.argv[1:]
    nets = []
    for p in runs:
        cfg = Fig6Config.from_json(f"{p}/config.json"); nets.append((Fig6Net(cfg).load(f"{p}/model.npz"), Fig6Images(cfg)))
    print("paper: centre .76 iso .11 (sup 85%) orth .91 (+19%) surround .19")
    for lo, hi in ((2, 12), (3, 11), (4, 10), (5, 9)):
        for k in (0.25, 0.5, 1.0):
            for rule in ("drive", "err"):
                R = [run(n, i, k, lo, hi)[rule] for n, i in nets]
                V = np.array([x["v"] for x in R])
                sup = 100 * (1 - V[:, 1] / V[:, 0]); enh = 100 * (V[:, 2] / V[:, 0] - 1)
                print(f"centre {hi-lo:2d} k={k:4} {rule:5s} r={np.mean([x['r'] for x in R]):.2f} soc={np.mean([x['soc'] for x in R]):.2f} "
                      f"e_c={V[:,0].mean():.3f} sup med {np.median(sup):6.1f} {np.round(sup).astype(int).tolist()} "
                      f"orth med {np.median(enh):+6.1f} {np.round(enh).astype(int).tolist()} sur/c {np.median(V[:,3]/V[:,0]):+.2f}")
