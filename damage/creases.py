"""Crease / fold damage.

This is the hardest operator and the one the project's viability rests on.

A real crease is three things at once:
  1. GEOMETRIC  - the paper is physically bent, so printed content shifts
  2. PHOTOMETRIC - one side of the ridge catches light, the other is shadowed
  3. MATERIAL   - fibers break along the fold, leaving a lighter, fuzzy line

Draw only (3) and it reads as a pen mark. Draw only (2) and it reads as a
smudge. All three together is what makes it look like paper.

Real notes fold along predictable axes - in half, in thirds, or corner-to-
corner - so fold positions are sampled from those rather than uniformly.
"""
import cv2
import numpy as np

# Preferred fold positions as fractions along the axis. Notes are folded
# in half far more often than anywhere else, hence the weights.
_FOLD_POSITIONS = np.array([0.5, 0.333, 0.667, 0.25, 0.75])
_FOLD_WEIGHTS = np.array([0.42, 0.16, 0.16, 0.13, 0.13])


def _fold_line(h, w, rng):
    """Return (point on line, unit normal) for one plausible fold."""
    r = rng.random()
    if r < 0.55:                                   # vertical fold
        frac = rng.choice(_FOLD_POSITIONS, p=_FOLD_WEIGHTS)
        frac += rng.normal(0, 0.02)
        p = np.array([frac * w, h / 2], np.float32)
        n = np.array([1.0, 0.0], np.float32)
    elif r < 0.85:                                 # horizontal fold
        frac = rng.choice(_FOLD_POSITIONS, p=_FOLD_WEIGHTS)
        frac += rng.normal(0, 0.02)
        p = np.array([w / 2, frac * h], np.float32)
        n = np.array([0.0, 1.0], np.float32)
    else:                                          # diagonal / corner fold
        ang = rng.uniform(0, np.pi)
        p = np.array([rng.uniform(0.2, 0.8) * w,
                      rng.uniform(0.2, 0.8) * h], np.float32)
        n = np.array([np.cos(ang), np.sin(ang)], np.float32)

    # small angular wobble so folds are never perfectly axis-aligned
    theta = rng.normal(0, 0.035)
    c, s = np.cos(theta), np.sin(theta)
    n = np.array([c * n[0] - s * n[1], s * n[0] + c * n[1]], np.float32)
    return p, n / (np.linalg.norm(n) + 1e-8)


def _signed_distance(h, w, p, n):
    """Signed perpendicular distance from every pixel to the fold line."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return (xx - p[0]) * n[0] + (yy - p[1]) * n[1]


def apply_creases(img, severity, rng, n_creases=None):
    """Apply 1-5 creases. `severity` in [0, 1] scales all three components."""
    if severity <= 0:
        return img
    h, w = img.shape[:2]
    diag = np.hypot(h, w)

    if n_creases is None:
        n_creases = int(np.clip(round(1 + severity * 4 + rng.normal(0, 0.6)), 1, 5))

    # accumulate displacement and shading across all folds, then remap once
    disp_x = np.zeros((h, w), np.float32)
    disp_y = np.zeros((h, w), np.float32)
    shade = np.ones((h, w), np.float32)
    fiber = np.zeros((h, w), np.float32)

    for _ in range(n_creases):
        p, n = _fold_line(h, w, rng)
        d = _signed_distance(h, w, p, n)

        # Width of the bend region, in pixels. Sharper folds at high severity.
        # Narrowed from uniform(0.010, 0.030): at diag=572 that gave a ridge up
        # to ~21px wide, which reads as a soft gradient wash across the note
        # rather than a fold you could point at.
        sigma = diag * rng.uniform(0.006, 0.016) * (1.25 - 0.45 * severity)
        falloff = np.exp(-(d ** 2) / (2 * sigma ** 2))

        # --- 1. geometric: pull pixels toward the fold line ---------------
        mag = severity * diag * rng.uniform(0.0015, 0.0055)
        pull = -np.sign(d) * mag * falloff
        disp_x += pull * n[0]
        disp_y += pull * n[1]

        # --- 2. photometric: bright on one side, dark on the other --------
        # antisymmetric about the fold => a ridge, not a stripe
        amp = severity * rng.uniform(0.06, 0.15)
        lobe = np.sign(d) * falloff
        if rng.random() < 0.5:
            lobe = -lobe
        shade *= (1.0 + amp * lobe)
        # slight overall darkening in the valley of the fold
        shade *= (1.0 - severity * 0.06 * falloff)

        # --- 3. material: broken fibers, a thin lighter fuzzy line --------
        core = np.exp(-(d ** 2) / (2 * (sigma * 0.16) ** 2))
        fiber = np.maximum(fiber, core * severity * rng.uniform(0.25, 0.6))

    # `shade` is built MULTIPLICATIVELY across up to 5 folds. Unclamped, five
    # overlapping bright lobes compound to 1.15^5 ~= 2.0x and the note renders
    # bleached - this was the other half of the washed-out look at high
    # severity, alongside the fade operator lifting toward white. A fold can
    # brighten or darken the paper, but not by more than this.
    shade = np.clip(shade, 0.74, 1.16)

    # remap through the accumulated displacement field
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = np.clip(xx + disp_x, 0, w - 1)
    map_y = np.clip(yy + disp_y, 0, h - 1)
    out = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # apply shading, then blend the fiber line toward paper-white
    out = np.clip(out * shade[..., None], 0, 1)
    fiber_blur = cv2.GaussianBlur(fiber, (0, 0), max(0.8, diag * 0.0015))
    paper = float(np.percentile(out, 92))
    out = out * (1 - fiber_blur[..., None]) + paper * fiber_blur[..., None]

    return np.clip(out, 0, 1)
