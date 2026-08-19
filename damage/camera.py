"""Camera / capture simulation.

This layer matters MORE than the damage layer, and it is the part most
people skip.

Meshram's real images are phone photos taken in illuminated and dark
settings against cluttered backgrounds. Your synthetic base is flat-lit
scans. Without this layer the model learns "even lighting = clean note,
harsh shadow = damaged note" - a capture artifact that scores beautifully
on your eval and means nothing.

The damage layer teaches the model what wear looks like.
The camera layer stops it from learning shortcuts instead.

Applied AFTER damage, in physical order: geometry -> illumination ->
optics -> sensor -> compression.
"""
import cv2
import numpy as np

from .util import fbm


def _perspective(img, rng, strength=0.028):
    """Small random homography - shot slightly off-axis."""
    h, w = img.shape[:2]
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    jitter = strength * min(h, w)
    dst = src + rng.normal(0, jitter, src.shape).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    x, y, ww, hh = cv2.boundingRect(dst.astype(np.int32))
    M[0, 2] -= x
    M[1, 2] -= y
    out = cv2.warpPerspective(img, M, (ww, hh), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT_101)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)


def _illumination(img, rng):
    """Smooth brightness field - window light, overhead lamp, phone torch."""
    h, w = img.shape[:2]
    # A single smooth falloff from a random off-frame light source.
    # (fbm was used here originally and produced visible streak artifacts
    # from cubic upsampling of a tiny grid - a plain gradient is both
    # cheaper and more physically plausible for a single light source.)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lx = rng.uniform(-0.6, 1.6) * w
    ly = rng.uniform(-0.6, 1.6) * h
    d = np.sqrt((xx - lx) ** 2 + (yy - ly) ** 2)
    field = 1.0 - d / (d.max() + 1e-6)
    field = (field - field.min()) / (np.ptp(field) + 1e-6)

    overall = rng.uniform(0.78, 1.12)          # dark room .. bright daylight
    contrast = rng.uniform(0.08, 0.30)         # how uneven the light is
    gain = overall * (1 - contrast / 2 + contrast * field)
    return np.clip(img * gain[..., None], 0, 1)


def _cast_shadow(img, rng):
    """Soft-edged shadow from a hand or the phone itself."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)
    n_pts = rng.integers(3, 6)
    pts = np.stack([rng.uniform(-0.2, 1.2, n_pts) * w,
                    rng.uniform(-0.2, 1.2, n_pts) * h], axis=1).astype(np.int32)
    cv2.fillPoly(mask, [cv2.convexHull(pts)], 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), min(h, w) * rng.uniform(0.04, 0.14))
    depth = rng.uniform(0.08, 0.24)
    return np.clip(img * (1 - depth * mask[..., None]), 0, 1)


def _white_balance(img, rng):
    """Indoor tungsten vs daylight vs fluorescent."""
    gains = np.array([rng.uniform(0.945, 1.045),
                      rng.uniform(0.975, 1.025),
                      rng.uniform(0.950, 1.055)], np.float32)
    return np.clip(img * gains, 0, 1)


def _blur(img, rng):
    if rng.random() < 0.35:                     # defocus
        return cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.5))
    if rng.random() < 0.20:                     # motion
        k = int(rng.integers(3, 9))
        ang = rng.uniform(0, np.pi)
        kern = np.zeros((k, k), np.float32)
        cv2.line(kern, (0, k // 2), (k - 1, k // 2), 1.0, 1)
        M = cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), np.degrees(ang), 1)
        kern = cv2.warpAffine(kern, M, (k, k))
        kern /= kern.sum() + 1e-8
        return cv2.filter2D(img, -1, kern)
    return img


def _sensor_noise(img, rng):
    """Shot noise scales inversely with brightness - dark photos are grainier."""
    sigma = rng.uniform(0.003, 0.016)
    lum = img.mean(axis=2, keepdims=True)
    scale = sigma * (1.6 - lum)
    return np.clip(img + rng.normal(0, 1, img.shape).astype(np.float32) * scale, 0, 1)


def _jpeg(img, rng):
    """Every real photo has been through this at least once."""
    q = int(rng.integers(58, 96))
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        return img
    return cv2.imdecode(enc, cv2.IMREAD_COLOR).astype(np.float32) / 255.0


def apply_camera(img, rng, p_shadow=0.25):
    """Full capture simulation. Independent of damage severity by design -
    a pristine note and a destroyed one are photographed the same way, so
    lighting can never be a damage cue."""
    out = _perspective(img, rng)
    out = _illumination(out, rng)
    if rng.random() < p_shadow:
        out = _cast_shadow(out, rng)
    out = _white_balance(out, rng)
    out = _blur(out, rng)
    out = _sensor_noise(out, rng)
    out = _jpeg(out, rng)
    return out
