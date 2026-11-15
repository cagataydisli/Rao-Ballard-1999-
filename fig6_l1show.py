"""Show level-1 bases saved by fig6_l1fast.py: python fig6_l1show.py out.png name1 name2 ..."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
names = sys.argv[2:]
fig, ax = plt.subplots(len(names) * 2, 16, figsize=(16, 2.3 * len(names)), squeeze=False)
for i, n in enumerate(names):
    U = np.load(n if n.endswith(".npz") else f"sweeps/l1/{n}.npz")["U"]
    p = int(np.sqrt(U.shape[0]))
    order = np.argsort(-np.linalg.norm(U, axis=0))[:32]
    for j in range(32):
        a = ax[2 * i + j // 16, j % 16]
        a.axis("off")
        if j < len(order):
            w = U[:, order[j]].reshape(p, p); m = np.abs(w).max()
            a.imshow(w, cmap="gray", vmin=-m, vmax=m, interpolation="nearest")
    ax[2 * i, 0].set_title(n, fontsize=9, loc="left")
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=70)
