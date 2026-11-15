"""Linearised level-2 predictor of the centre module (council r8): P = Uh (Uh^T Uh / s2 + a2 I)^-1 Uh^T / s2.
P55 = centre->centre block (self-prediction), P5s = sum over the other modules. Also the stimulus-level split:
r_td of the centre when level 2 is driven by the centre module only / the surround modules only (r fixed, r_h re-solved)."""
import sys
import rb99  # noqa
import numpy as np
from rb99.fig6_model import Fig6Config, Fig6Images, Fig6Net
from rb99 import fig6_stimuli as S


def p55(net):
    c = net.cfg; n1 = c.n1; Uh = net.Uh
    P = Uh @ np.linalg.solve(Uh.T @ Uh / c.sigma2_l2 + c.alpha2 * np.eye(c.n2), Uh.T) / c.sigma2_l2
    sl = slice(4 * n1, 5 * n1)
    self_ = np.trace(P[sl, sl]) / n1
    ev = np.linalg.eigvalsh((P[sl, sl] + P[sl, sl].T) / 2).max()
    sv = np.linalg.svd(Uh, compute_uv=False)
    erank = float(np.sum(sv ** 2) ** 2 / np.sum(sv ** 4))
    blocks = [np.linalg.norm(Uh[m * n1:(m + 1) * n1]) ** 2 for m in range(9)]
    # per level-2 unit: fraction of its weight energy in its strongest module (1/9 = global, 1 = local)
    e = np.array([np.sum(Uh[m * n1:(m + 1) * n1] ** 2, axis=0) for m in range(9)])
    conc = np.median(e.max(axis=0) / e.sum(axis=0))
    return dict(P55=round(float(self_), 3), P55max=round(float(ev), 3), erank=round(erank, 1), conc=round(float(conc), 2),
                colnorm=[round(float(x), 2) for x in np.percentile(np.linalg.norm(Uh, axis=0), [0, 50, 100])])


def stim(net, ims, contrast):
    c = net.cfg
    g = S.grating_set(0.0, 0.0, 4.0, contrast)
    out = net.infer(ims.split(ims.preprocess_stimulus(np.stack([g["centre"], g["iso"], g["orth"][0]], -1))))
    r = out["r"]                                                  # (n1, 9, 3)
    en = np.linalg.norm(r, axis=0)                                # (9, 3)
    n = int(np.argmax(np.abs(r[:, 4, 0])))
    return dict(surr_over_centre=[round(float(np.sqrt(np.mean(np.delete(en[:, k], 4) ** 2)) / en[4, k]), 2) for k in range(3)],
                r=[round(float(x), 2) for x in r[n, 4]], rtd=[round(float(x), 2) for x in out["rtd"][n, 4]],
                rmax=round(float(np.abs(r[:, 4]).max()), 2))


if __name__ == "__main__":
    for run in sys.argv[1:]:
        cfg = Fig6Config.from_json(f"{run}/config.json")
        ims = Fig6Images(cfg); net = Fig6Net(cfg).load(f"{run}/model.npz")
        print(run, p55(net))
        for k in (0.25, 1.0):
            print("   contrast", k, stim(net, ims, k))
