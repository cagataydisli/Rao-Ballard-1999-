"""Stimuli for Fig 6 on the 14x14 level-2 field (raw-contrast units, white background = 0, black = -contrast).

Geometry read off the Fig 6 icons (all [INFERRED] from the drawings, the text gives no sizes):
  * classical "centre" = central 10x10 square (rows/cols 2..11), surround = the 2-px ring around it;
    the central level-1 module (rows/cols 3..10) lies entirely inside the centre square.
  * gratings: square wave, period 4 px (2 px black / 2 px white), phase 0 = black stripe centred on the field.
  * Knierim & Van Essen textures: 3x1 px bars; centre bar centred at (row 7, col 6); six surround bars
    centred at (1,4), (1,9), (7,1), (7,12), (12,4), (12,9) (Fig 6b pop-out icon).
  * Zipser random textures: 1-px-wide bars of random length 2..5 px dropped at random until ~40% of the
    pixels are black; centre square vs ring as for gratings.
Every canvas is then passed through ``Fig6Images.preprocess_stimulus`` (whitening + gain).
"""
import numpy as np

FIELD = 14
C0 = (FIELD - 1) / 2.0                     # 6.5, field centre in pixel coordinates
CENTRE = (2, 12)                           # centre square: rows/cols [2, 12)
BAR_CENTRE = (7, 6)
BAR_SURROUND = [(1, 4), (1, 9), (7, 1), (7, 12), (12, 4), (12, 9)]
COMPOSE = "pre"   # [INFERRED] "pre": centre/surround combined in the raw image, then whitened (filter spills across the border);
                  # "post": centre and surround fields are whitened separately and combined with the centre mask afterwards,
                  # so adding a surround never changes the input inside the centre square. In "post" mode every stimulus
                  # is a pair (centre field, surround field) of full 14x14 canvases.


def _t(v):
    """Transpose a canvas or a (centre, surround) pair."""
    return tuple(x.T.copy() for x in v) if isinstance(v, tuple) else v.T.copy()


def centre_mask():
    m = np.zeros((FIELD, FIELD), bool)
    m[CENTRE[0]:CENTRE[1], CENTRE[0]:CENTRE[1]] = True
    return m


def grating(theta, phase=0.0, period=4.0, contrast=1.0, ss=4):
    """Square-wave grating, stripes at orientation theta (rad, 0 = horizontal stripes), anti-aliased.
    Black (-contrast) where the stripe coordinate u - phase lies within +-period/4 of a stripe centre."""
    off = (np.arange(ss) + 0.5) / ss - 0.5
    yy, xx = np.mgrid[0:FIELD, 0:FIELD].astype(float)
    acc = np.zeros((FIELD, FIELD))
    for dy in off:
        for dx in off:
            u = -(xx + dx - C0) * np.sin(theta) + (yy + dy - C0) * np.cos(theta) - phase
            acc += np.mod(u + period / 4, period) < period / 2
    return -contrast * acc / ss ** 2


def grating_set(theta, phase, period=4.0, contrast=1.0, n_surround_phase=4):
    """Fig 6a conditions for one (orientation, phase). Returns dict of canvases;
    'orth' is a list over surround phases (the paper does not give the surround phase)."""
    m = centre_mask()
    g = grating(theta, phase, period, contrast)
    if COMPOSE == "post":
        z = np.zeros_like(g)
        out = dict(centre=(g, z), iso=(g, g), surround=(z, g))
        out["orth"] = [(g, grating(theta + np.pi / 2, phase + k * period / n_surround_phase, period, contrast))
                       for k in range(n_surround_phase)]
        return out
    out = dict(centre=np.where(m, g, 0.0), iso=g, surround=np.where(m, 0.0, g))
    out["orth"] = [np.where(m, g, grating(theta + np.pi / 2, phase + k * period / n_surround_phase,
                                          period, contrast))
                   for k in range(n_surround_phase)]
    return out


def _bar(canvas, cy, cx, vertical, length=3, contrast=1.0):
    """Draw a length x 1 bar centred on pixel (cy, cx); parts outside the field are clipped."""
    h = length // 2
    for k in range(-h, h + 1):
        y, x = (cy + k, cx) if vertical else (cy, cx + k)
        if 0 <= y < FIELD and 0 <= x < FIELD:
            canvas[y, x] = -contrast


def texture_set(vertical=True, shift=(0, 0), contrast=1.0):
    """Fig 6b conditions (Knierim & Van Essen 1992). vertical: orientation of the centre bar.
    shift: (dy, dx) displacement of the whole layout. The 'vertical=False' set is the transpose layout."""
    dy, dx = shift

    def make(centre, surround_vertical):
        c = np.zeros((FIELD, FIELD))
        if centre:
            _bar(c, BAR_CENTRE[0] + dy, BAR_CENTRE[1] + dx, True, contrast=contrast)
        if surround_vertical is not None:
            for (y, x) in BAR_SURROUND:
                _bar(c, y + dy, x + dx, surround_vertical, contrast=contrast)
        return c

    if COMPOSE == "post":
        c, z = make(True, None), np.zeros((FIELD, FIELD))
        out = dict(single=(c, z), homogeneous=(c, make(False, True)), popout=(c, make(False, False)),
                   surround=(z, make(False, True)))
    else:
        out = dict(single=make(True, None), homogeneous=make(True, True),
                   popout=make(True, False), surround=make(False, True))
    if not vertical:
        out = {k: _t(v) for k, v in out.items()}
    return out


def random_texture(rng, vertical=True, density=0.4, lmin=2, lmax=5, contrast=1.0):
    """Zipser et al. style random texture of 1-px bars over the whole field (vertical or horizontal)."""
    c = np.zeros((FIELD, FIELD))
    while np.mean(c < 0) < density:
        L = rng.integers(lmin, lmax + 1)
        y = rng.integers(-L + 1, FIELD)
        x = rng.integers(0, FIELD)
        c[max(y, 0):max(min(y + L, FIELD), 0), x] = -contrast
    return c if vertical else c.T.copy()


def random_texture_set(rng, vertical=True, density=0.4, contrast=1.0):
    """Fig 6c conditions (paired): the centre texture is identical in all three; the surround of
    'oc' is the exact transpose-orientation counterpart of the surround of 'homogeneous'."""
    m = centre_mask()
    a = random_texture(rng, True, density, contrast=contrast)
    b = random_texture(rng, True, density, contrast=contrast)
    if COMPOSE == "post":
        out = dict(centre=(a, np.zeros_like(a)), homogeneous=(a, b), oc=(a, b.T.copy()))
    else:
        hom = np.where(m, a, b)
        oc = np.where(m, a, b.T)                  # ring mask is transpose-symmetric
        out = dict(centre=np.where(m, a, 0.0), homogeneous=hom, oc=oc)
    if not vertical:
        out = {k: _t(v) for k, v in out.items()}
    return out
