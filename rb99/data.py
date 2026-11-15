"""Image loading, retina/LGN DoG filtering, Gaussian windowing and patch sampling."""
import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter


def dog(img, c, s, w=1.0, mode="reflect"):
    """Centre-surround difference of Gaussians (retina/LGN stage).
    w = integrated surround/centre weight (1 = balanced, zero DC; <1 keeps some low frequencies)."""
    return gaussian_filter(img, c, mode=mode) - w * gaussian_filter(img, s, mode=mode)


def gaussian_window(n, sigma):
    """Gaussian weighting profile modelling the dendritic arbor (peak 1, centred)."""
    x = np.arange(n) - (n - 1) / 2.0
    g = np.exp(-x ** 2 / (2 * sigma ** 2))
    return np.outer(g, g)


class ImageSet:
    """Holds DoG-filtered natural images scaled so that pixel std == cfg.input_std.

    The same scale factor (``self.gain``) is applied to test stimuli, so bar
    contrasts are expressed relative to natural-image contrast.
    """

    def __init__(self, cfg):
        if cfg.images.endswith(".npz"):        # dict of 2-D images of arbitrary size
            z = np.load(cfg.images)
            names = list(z.keys())
            raws = [np.rot90(np.asarray(z[names[i]], np.float64), cfg.image_rot90) for i in cfg.image_ids]
        else:                                   # Olshausen .mat: (H, W, N)
            m = sio.loadmat(cfg.images)
            key = [k for k in m if not k.startswith("__")][0]
            arr = np.asarray(m[key], dtype=np.float64)
            raws = [np.rot90(arr[:, :, i], cfg.image_rot90) for i in cfg.image_ids]
        # zero-mean, unit-variance raw intensities (defines "contrast" units)
        raws = [(r - r.mean()) / r.std() for r in raws]
        filt = [dog(r, cfg.dog_center, cfg.dog_surround, cfg.dog_weight) for r in raws]
        sd = np.sqrt(np.mean([f.var() for f in filt]))
        self.gain = cfg.input_std / sd
        self.images = [f * self.gain for f in filt]
        self.cfg = cfg
        self.win = gaussian_window(cfg.patch, cfg.window_sigma)

    def region_shape(self):
        c = self.cfg
        return c.patch, c.patch + (c.n_modules - 1) * c.offset

    def split(self, region):
        """Cut a 16x26 region into the windowed, vectorised 16x16 module inputs (list)."""
        c = self.cfg
        return [(region[:, m * c.offset: m * c.offset + c.patch] * self.win).ravel()
                for m in range(c.n_modules)]

    def sample(self, rng):
        h, w = self.region_shape()
        img = self.images[rng.integers(len(self.images))]
        e = self.cfg.edge_margin
        y = rng.integers(e, img.shape[0] - h - e)
        x = rng.integers(e, img.shape[1] - w - e)
        return self.split(img[y:y + h, x:x + w])

    def preprocess_stimulus(self, raw_canvas):
        """Apply the same retina/LGN filter + gain to a raw-contrast stimulus canvas.
        The canvas is a bar on a uniform (zero) background, so pad with zeros, not reflections."""
        c = self.cfg
        return dog(raw_canvas, c.dog_center, c.dog_surround, c.dog_weight, mode="constant") * self.gain
