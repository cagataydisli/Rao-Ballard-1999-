"""Causal decomposition of the Fig 6a conditions for the selected neuron (astra's diagnostic).

For each run: signed r, r_td, e = r - r_td of the selected centre-module unit (sign-aligned to its centre-only
response) for centre / iso / orth / surround, with feedback on and off, and with the centre module's own input
CLAMPED to its centre-only input ("clamp": only the other eight modules see the surround)."""
import sys
import rb99  # noqa: F401
import numpy as np
from rb99.fig6_model import Fig6Config, Fig6Images, Fig6Net
from rb99 import fig6_experiments as X
X.USE_PANELS = False   # this tool sets geometry/contrast itself
from rb99 import fig6_stimuli as S

CM = X.CENTRE_MODULE
rows = []
for run in sys.argv[1:]:
    cfg = Fig6Config.from_json(f"{run}/config.json")
    ims = Fig6Images(cfg)
    net = Fig6Net(cfg).load(f"{run}/model.npz")
    ga = X.gratings(net, ims, cfg)
    n = int(np.argmax(ga["centre"]))
    g = S.grating_set(np.radians(ga["theta"][n]), ga["phase"][n], 4.0, cfg.contrast)
    canv = [g["centre"], g["iso"], g["surround"]] + list(g["orth"])
    I = ims.split(ims.preprocess_stimulus(np.stack(canv, -1)))       # (64, 9, B)
    Ic = I.copy()
    Ic[:, CM, :] = I[:, CM, :1]                                       # clamp centre module to centre-only input
    Ic[:, CM, 2] = 0.0                                                # surround-only: blank centre input
    res = {}
    for name, inp in (("native", I), ("clamp", Ic)):
        for fb in (True, False):
            o = net.infer(inp, feedback=fb)
            res[(name, fb)] = (o["r"][n, CM], o["rtd"][n, CM])
    s = np.sign(res[("native", True)][0][0] - res[("native", True)][1][0]) or 1.0
    def cond(v):   # -> centre, iso, orth(mean of 4), surround
        return np.array([v[0], v[1], v[3:].mean(), v[2]]) * s
    print(f"\n## {run}  unit {n}   columns: centre, iso, orth, surround-only")
    for key in (("native", True), ("clamp", True), ("native", False)):
        r, td = res[key]
        r, td = cond(r), cond(td)
        print(f"  {key[0]:6} fb={int(key[1])}  r={np.round(r,3)}  r_td={np.round(td,3)}  e={np.round(r-td,3)}")
        if key == ("clamp", True):
            rows.append(np.concatenate([r, td]))
    din = np.abs(I[:, CM, 1:] - I[:, CM, :1]).mean() / np.abs(I[:, CM, 0]).mean()
    print(f"  centre-module INPUT change caused by surround (whitening spill), relative: {din:.2f}")
m = np.mean(rows, 0)
print("\nMEAN over runs, clamp+feedback:  r =", np.round(m[:4], 3), " r_td =", np.round(m[4:], 3), " e =", np.round(m[:4] - m[4:], 3))
