"""Fig 6a with a drive-based neuron selection, with/without whitening of the test stimuli.

python fig6_eval2.py run1 run2 ...
Neuron = centre-module unit with the largest |r| to the centre-only grating (over 8 orientations x 4 phases),
i.e. the unit best driven through its classical RF. Values are s*(r - r_td), s = sign of that r."""
import sys
import rb99  # noqa: F401
import numpy as np
from rb99.fig6_model import Fig6Config, Fig6Images, Fig6Net
from rb99 import fig6_experiments as X
X.USE_PANELS = False   # this tool sets geometry/contrast itself
from rb99 import fig6_stimuli as S


def fig6a(net, ims, cfg, rule="drive"):
    thetas = np.arange(8) * np.pi / 8
    phases = np.arange(4) * 1.0
    canv, keys = [], []
    for ti, th in enumerate(thetas):
        for pi, ph in enumerate(phases):
            g = S.grating_set(th, ph, 4.0, cfg.contrast)
            for k, c in (("centre", g["centre"]), ("iso", g["iso"]), ("surround", g["surround"])):
                keys.append((ti, pi, k)); canv.append(c)
            for j, o in enumerate(g["orth"]):
                keys.append((ti, pi, "orth%d" % j)); canv.append(o)
    out = X.run_stimuli(net, ims, canv, True)
    r, rtd = out["r"], out["rtd"]
    idx = {k: i for i, k in enumerate(keys)}
    cen = np.array([[idx[(ti, pi, "centre")] for pi in range(4)] for ti in range(8)]).ravel()
    score = np.abs(r[:, cen]) if rule == "drive" else np.abs(r[:, cen] - rtd[:, cen])
    n, j = np.unravel_index(score.argmax(), score.shape)
    ti, pi = divmod(j, 4)
    s = np.sign(r[n, idx[(ti, pi, "centre")]]) or 1.0
    e = lambda k: s * (r[n, idx[(ti, pi, k)]] - rtd[n, idx[(ti, pi, k)]])
    vals = [e("centre"), e("iso"), np.mean([e("orth%d" % q) for q in range(4)]), e("surround")]
    return np.array(vals), s * r[n, idx[(ti, pi, "centre")]]


if __name__ == "__main__":
    runs = sys.argv[1:]
    print("paper 6a: centre .76, iso .11 (-85.3%), orth .91 (+19.1%), surround-only .19 (=0.25 of centre)")
    grid = [(True, c) for c in (0.1, 0.25, 0.5, 1.0)] + [(False, c) for c in (0.01, 0.02, 0.04, 0.07, 0.1, 0.25)]
    if True:
        for whiten, contrast in grid:
            V, R = [], []
            for run in runs:
                cfg = Fig6Config.from_json(f"{run}/config.json")
                cfg.whiten_stimuli, cfg.contrast = whiten, contrast
                ims = Fig6Images(cfg)
                net = Fig6Net(cfg).load(f"{run}/model.npz")
                v, rr = fig6a(net, ims, cfg)
                V.append(v); R.append(rr)
            V = np.array(V)
            sup = 100 * (1 - V[:, 1] / V[:, 0]); enh = 100 * (V[:, 2] / V[:, 0] - 1); sur = np.abs(V[:, 3]) / V[:, 0]
            print(f"whiten={int(whiten)} contrast={contrast:4}: r={np.mean(R):.2f} e_centre={V[:,0].mean():.3f} | "
                  f"suppression {np.median(sup):6.1f}% {np.round(sup).astype(int).tolist()} | "
                  f"orth {np.median(enh):+6.1f}% {np.round(enh).astype(int).tolist()} (>0 in {(enh>0).sum()}/{len(runs)}) | "
                  f"|surround|/centre {np.median(sur):.2f}")
