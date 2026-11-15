"""data/photos.npz dosyasını scikit-image örnek görüntülerinden üretir.

Renkli görüntüler rgb2gray ile griye çevrilir, gri olanlar olduğu gibi alınır.
Varsayılan yapılandırma ilk beşini kullanır (rb99/config.py: image_ids).

    python make_photos.py
"""
import os

import numpy as np
import skimage.data as D
from skimage.color import rgb2gray

NAMES = ["camera", "astronaut", "coffee", "chelsea", "rocket", "horse", "grass", "brick", "gravel"]


def load(name):
    im = np.asarray(getattr(D, name)())
    if im.ndim == 3:
        im = rgb2gray(im[..., :3])
    return im.astype(np.float64)


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    np.savez("data/photos.npz", **{n: load(n) for n in NAMES})
    print("data/photos.npz yazıldı:", ", ".join(NAMES))
