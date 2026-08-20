import cv2
import numpy as np

_FOLD_POSITIONS = np.array([0.5, 0.333, 0.667, 0.25, 0.75])
_FOLD_WEIGHTS = np.array([0.42, 0.16, 0.16, 0.13, 0.13])


def _fold_line(h, w, rng):
    r = rng.random()
    if r < 0.55:
        frac = rng.choice(_FOLD_POSITIONS, p=_FOLD_WEIGHTS)
        frac += rng.normal(0, 0.02)
        p = np.array([frac * w, h / 2], np.float32)
        n = np.array([1.0, 0.0], np.float32)
    elif r < 0.85:
        frac = rng.choice(_FOLD_POSITIONS, p=_FOLD_WEIGHTS)
        frac += rng.normal(0, 0.02)
        p = np.array([w / 2, frac * h], np.float32)
        n = np.array([0.0, 1.0], np.float32)
    else:
        ang = rng.uniform(0, np.pi)
        p = np.array([rng.uniform(0.2, 0.8) * w,
                      rng.uniform(0.2, 0.8) * h], np.float32)
        n = np.array([np.cos(ang), np.sin(ang)], np.float32)

    theta = rng.normal(0, 0.035)
    c, s = np.cos(theta), np.sin(theta)
    n = np.array([c * n[0] - s * n[1], s * n[0] + c * n[1]], np.float32)
    return p, n / (np.linalg.norm(n) + 1e-8)


def _signed_distance(h, w, p, n):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return (xx - p[0]) * n[0] + (yy - p[1]) * n[1]


def apply_creases(img, severity, rng, n_creases=None):
    if severity <= 0:
        return img
    h, w = img.shape[:2]
    diag = np.hypot(h, w)

    if n_creases is None:
        n_creases = int(np.clip(round(1 + severity * 4 + rng.normal(0, 0.6)), 1, 5))

    disp_x = np.zeros((h, w), np.float32)
    disp_y = np.zeros((h, w), np.float32)
    shade = np.ones((h, w), np.float32)
    fiber = np.zeros((h, w), np.float32)

    for _ in range(n_creases):
        p, n = _fold_line(h, w, rng)
        d = _signed_distance(h, w, p, n)

        sigma = diag * rng.uniform(0.006, 0.016) * (1.25 - 0.45 * severity)
        falloff = np.exp(-(d ** 2) / (2 * sigma ** 2))

        mag = severity * diag * rng.uniform(0.0015, 0.0055)
        pull = -np.sign(d) * mag * falloff
        disp_x += pull * n[0]
        disp_y += pull * n[1]

        amp = severity * rng.uniform(0.06, 0.15)
        lobe = np.sign(d) * falloff
        if rng.random() < 0.5:
            lobe = -lobe
        shade *= (1.0 + amp * lobe)
        shade *= (1.0 - severity * 0.06 * falloff)

        core = np.exp(-(d ** 2) / (2 * (sigma * 0.16) ** 2))
        fiber = np.maximum(fiber, core * severity * rng.uniform(0.25, 0.6))

    shade = np.clip(shade, 0.74, 1.16)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = np.clip(xx + disp_x, 0, w - 1)
    map_y = np.clip(yy + disp_y, 0, h - 1)
    out = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    out = np.clip(out * shade[..., None], 0, 1)
    fiber_blur = cv2.GaussianBlur(fiber, (0, 0), max(0.8, diag * 0.0015))
    paper = float(np.percentile(out, 92))
    out = out * (1 - fiber_blur[..., None]) + paper * fiber_blur[..., None]

    return np.clip(out, 0, 1)
