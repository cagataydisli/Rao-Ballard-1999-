"""All Fig 6 panels for saved runs under a given stimulus geometry.
python fig6_geo2.py "compose centre_lo centre_hi contrast readout" run1 run2 ..."""
import sys
import rb99  # noqa
import numpy as np
from rb99.fig6_model import Fig6Config, Fig6Images, Fig6Net
from rb99 import fig6_experiments as X
X.USE_PANELS = False   # this tool sets geometry/contrast itself
from rb99 import fig6_stimuli as S
from fig6_sweep import selected

comp, lo, hi, k, ro = sys.argv[1].split()
S.COMPOSE, S.CENTRE, X.READOUT = comp, (int(lo), int(hi)), ro
rows = []
for p in sys.argv[2:]:
    cfg = Fig6Config.from_json(f"{p}/config.json"); cfg.contrast = float(k)
    rows.append(selected(Fig6Net(cfg).load(f"{p}/model.npz"), Fig6Images(cfg), cfg))
f = lambda key: np.array([r[key] for r in rows])
A, B = f("a"), f("b")
print(f"[{sys.argv[1]}] a mean={np.round(A.mean(0),3).tolist()} sup {np.round(f('a_sup')).astype(int).tolist()} orth {np.round(f('a_orth')).astype(int).tolist()} "
      f"sur/c {np.round(A[:,3]/A[:,0],2).tolist()}\n    b mean={np.round(B.mean(0),3).tolist()} pop {np.round(f('b_pop')).astype(int).tolist()} hom {np.round(f('b_hom')).astype(int).tolist()} "
      f"sur/single {np.round(B[:,3]/B[:,0],2).tolist()}\n    c {np.round(f('c_diff')).astype(int).tolist()}  popmed sup {f('a_sup_pop').tolist()} orth {f('a_orth_pop').tolist()}", flush=True)
