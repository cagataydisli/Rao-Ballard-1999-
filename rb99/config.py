"""Configuration for the Rao & Ballard (1999) re-implementation.

Every field is tagged:
  [PAPER]    value stated explicitly in Rao & Ballard (1999), Nature Neurosci. 2:79-87
  [INFERRED] not stated in the paper; chosen by reasoning (see docs/ASSUMPTIONS.md)
"""
from dataclasses import dataclass, field, asdict
import json


@dataclass
class Config:
    # ---------------- architecture ----------------
    patch: int = 16              # [PAPER] level-1 RF is 16x16
    n_modules: int = 3           # [PAPER] three level-1 modules
    offset: int = 5              # [PAPER] patches offset by 5 px horizontally -> 16x26 level-2 RF
    n1: int = 32                 # [PAPER] 32 units per level-1 module (U^T is 32x256)
    n2: int = 128                # [PAPER] 128 level-2 units (U_h is 96x128)

    # ---------------- objective / dynamics ----------------
    k1: float = 0.5              # [PAPER] rate of descent for r (eq 7)
    sigma2: float = 1.0          # [PAPER] bottom-up noise variance
    sigma2_td: float = 10.0      # [PAPER] top-down noise variance
    alpha1: float = 1.0          # [PAPER] Gaussian prior on level-1 r
    alpha2: float = 0.05         # [PAPER] Gaussian prior on level-2 r_h
    lam: float = 0.02            # [PAPER] Gaussian prior on U (weight decay)
    sigma2_l2: float = 1.0       # [INFERRED] bottom-up noise variance used *inside* the level-2 module
                                 #   (its r_h dynamics and U_h learning). 1.0 = modular PE reading
                                 #   (Rao & Ballard 1997: every PE uses its own unit bottom-up variance;
                                 #   sigma2_td only weights the top-down term of level 1).
                                 #   10.0 (= sigma2_td) = single joint-energy reading; makes U_h collapse.
    prior1: str = "gaussian"     # [PAPER for Figs 3/5] prior on level-1 r: "gaussian" | "kurtotic" (eq 6)
    prior2: str = "gaussian"     # [PAPER for Figs 3/5] prior on level-2 r_h
    tie_U: bool = False          # [INFERRED] share U across the three level-1 modules

    # ---------------- learning ----------------
    k2_init: float = 1.0         # [PAPER] initial learning rate
    k2_div: float = 1.015        # [PAPER] k2 divided by 1.015 ...
    k2_every: int = 40           # [PAPER] ... after every 40 training inputs
    n_train: int = 5000          # [INFERRED] "several thousand" patches (k2 ~ 0.15 at the end)
    init_std: float = 0.1        # [INFERRED] std of the random initial U entries
    init_std_h: float = -1.0     # [INFERRED] std of the initial U_h entries (<0: same as init_std)
    l1_pretrain: int = 0         # [INFERRED] inputs used to train level 1 alone (no feedback) before
                                 #            joint training; k2 schedule restarts for the joint phase
    inference: str = "exact"     # [INFERRED] "exact" = fixed point of eq 7 (network "converges"),
                                 #            "euler" = iterate eq 7 for n_iter steps
    n_iter: int = 200            # [INFERRED] only used with inference="euler"

    # ---------------- preprocessing ----------------
    images: str = "data/photos.npz"  # [INFERRED] originals unavailable -> 5 object photos (scikit-image); alt: data/IMAGES_RAW.mat
    image_ids: tuple = (0, 1, 2, 3, 4)   # [PAPER: five images] which ones is inferred
    image_rot90: int = 0         # [INFERRED] rotate training images by k*90 deg (orientation content)
    dog_center: float = 1.0      # [INFERRED] DoG centre sigma (px)
    dog_surround: float = 4.0  # [INFERRED] DoG surround sigma (px): bar-scale suppression
    dog_weight: float = 0.5  # [INFERRED] surround/centre weight; <1 (unbalanced) keeps low frequencies -> inter-module correlation
    window_sigma: float = 3.44  # [INFERRED] Gaussian "dendritic arbor" window sigma (px)
    input_std: float = 0.14  # [INFERRED] std of DoG-filtered image pixels fed to the network
    edge_margin: int = 16        # [INFERRED] avoid image borders when sampling patches

    # ---------------- stimulus (bars) ----------------
    bar_width: float = 3.0  # [INFERRED] (Fig 3a bar looks ~3 px thick)
    bar_dy: float = 0.0          # [INFERRED] vertical offset of the bar from the module centre (px)
    bar_dx: float = 1.0  # [INFERRED] horizontal offset of bar centre (px); Fig 3c neuron 2 (odd RF) responds => bar not at symmetry centre
                                 #   odd-symmetric RF yet responds, so the bar was not at the exact symmetry centre
    bar_contrast: float = 1.0    # [INFERRED] in units of the raw image std (dark bar = negative)
    bar_lengths: tuple = tuple(range(0, 27))  # [PAPER: 0..25 px plotted]
    plateau_from: float = 18.0   # [PAPER] plateau = mean response for lengths > 18 px
    response: str = "rect"       # [INFERRED] "rect": sign-aligned (peak r positive), half-wave rectified error
                                 #            "abs": |r - r_td|;  "signed": sign-aligned, not rectified
    no_fb_mode: str = "remove"   # [INFERRED] "remove": drop the whole top-down term of eq 7;
                                 #            "zero_td": keep (r_td - r)/sigma2_td with r_td = 0

    seed: int = 0

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            d = json.load(f)
        for k in ("image_ids", "bar_lengths"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)
