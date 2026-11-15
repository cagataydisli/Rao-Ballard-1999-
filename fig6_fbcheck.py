"""Feedback on/off for every Fig 6 panel under given geometries (selected neuron chosen with feedback on).
python fig6_fbcheck.py run1 ..."""
import sys
import rb99  # noqa
import numpy as np
from dataclasses import replace
from rb99.fig6_model import Fig6Config, Fig6Images, Fig6Net
from rb99 import fig6_experiments as X
from rb99 import fig6_stimuli as S
X.USE_PANELS = False
S.COMPOSE = "post"
nets = []
for p in sys.argv[1:]:
    cfg = Fig6Config.from_json(f"{p}/config.json"); nets.append((Fig6Net(cfg).load(f"{p}/model.npz"), Fig6Images(cfg), cfg))
pc = lambda a, b: int(round(100 * (a / max(b, 1e-9) - 1)))
for cen in ((3, 11), (4, 10), (5, 9)):
    for k in (0.25, 0.5, 1.0, 1.5):
        S.CENTRE = cen
        rows = {True: [], False: []}
        for net, ims, cfg in nets:
            c2 = replace(cfg, contrast=k)
            sel = None
            for fb in (True, False):
                ga = X.gratings(net, ims, c2, feedback=fb); bt = X.bar_textures(net, ims, c2, feedback=fb)
                rt = X.random_textures(net, ims, c2, feedback=fb, n_inst=12)
                if fb:
                    sel = (int(np.argmax(ga["centre"])), int(np.argmax(bt["single"])), int(np.argmax(rt["centre"])))
                a, b, c = sel
                rows[fb].append((-pc(ga["iso"][a], ga["centre"][a]), pc(ga["orth"][a], ga["centre"][a]),
                                 pc(bt["popout"][b], bt["single"][b]), pc(bt["homogeneous"][b], bt["single"][b]),
                                 pc(rt["oc_tonic"][c], rt["homogeneous_tonic"][c])))
        for fb in (True, False):
            R = np.array(rows[fb])
            print(f"centre {cen} k={k:4} fb={int(fb)} | 6a sup {R[:,0].tolist()} orth {R[:,1].tolist()} | 6b pop {R[:,2].tolist()} hom {R[:,3].tolist()} | 6c {R[:,4].tolist()}", flush=True)
