import cv2
import numpy as np


def fbm(shape, rng, octaves=4, base_scale=8, persistence=0.55):
    h, w = shape
    total = np.zeros((h, w), np.float32)
    amp, norm = 1.0, 0.0
    for o in range(octaves):
        gh = max(2, int(base_scale * (2 ** o)))
        gw = max(2, int(base_scale * (2 ** o) * w / h))
        grid = rng.random((gh, gw)).astype(np.float32)
        total += amp * cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        norm += amp
        amp *= persistence
    total /= norm
    return np.clip(total, 0, 1)


def edge_weight(shape, falloff=0.35):
    h, w = shape
    yy = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    d = np.maximum(np.abs(yy), np.abs(xx))
    return np.clip((d - (1 - falloff)) / falloff, 0, 1)


def center_band(shape, sigma=0.12):
    h, w = shape
    xx = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    band = np.exp(-(xx ** 2) / (2 * sigma ** 2))
    return np.repeat(band, h, axis=0)


def smooth_polygon(cx, cy, radius, rng, n_points=14, jitter=0.45):
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    radii = radius * (1 + jitter * (rng.random(n_points) - 0.5) * 2)
    k = np.array([0.25, 0.5, 0.25], np.float32)
    radii = np.convolve(np.r_[radii[-1], radii, radii[0]], k, mode="valid")
    pts = np.stack([cx + radii * np.cos(angles),
                    cy + radii * np.sin(angles)], axis=1)
    return pts.astype(np.int32)


def to_float(img_u8):
    return img_u8.astype(np.float32) / 255.0


def to_u8(img_f):
    return (np.clip(img_f, 0, 1) * 255).astype(np.uint8)
