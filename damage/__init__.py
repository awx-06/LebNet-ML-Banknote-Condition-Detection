import numpy as np

from .creases import apply_creases
from .operators import (apply_soiling, apply_tears, apply_stains, apply_fading,
                        reassert_tears)
from .camera import apply_camera
from .util import to_float, to_u8

OPERATORS = ["crease", "soil", "tear", "stain", "fade"]

_PRIOR = np.array([0.32, 0.28, 0.15, 0.09, 0.16])


def allocate(severity, rng, enabled=None):
    if enabled is None:
        enabled = OPERATORS
    mask = np.array([op in enabled for op in OPERATORS], dtype=float)
    if mask.sum() == 0:
        return {op: 0.0 for op in OPERATORS}

    alpha = np.maximum(_PRIOR * mask * 6.0, 1e-3)
    weights = rng.dirichlet(alpha)
    weights *= mask
    weights /= weights.sum() + 1e-9

    peak = weights.max()
    if peak > 1e-9:
        weights = weights / peak
    local = np.clip(weights * severity, 0, 1)
    return {op: float(v) for op, v in zip(OPERATORS, local)}


def damage_note(img_u8, severity, rng, enabled=None, bg_value=None,
                camera=True):
    img = to_float(img_u8)
    local = allocate(severity, rng, enabled)

    tear_mask = None
    if local["crease"] > 0:
        img = apply_creases(img, local["crease"], rng)
    if local["tear"] > 0:
        if bg_value is None:
            bg_value = float(rng.uniform(0.10, 0.45))
        img, tear_mask = apply_tears(img, local["tear"], rng,
                                     bg_value=bg_value, return_mask=True)
    if local["fade"] > 0:
        img = apply_fading(img, local["fade"], rng)
    if local["soil"] > 0:
        img = apply_soiling(img, local["soil"], rng)
    if local["stain"] > 0:
        img = apply_stains(img, local["stain"], rng)

    if tear_mask is not None:
        img = reassert_tears(img, tear_mask, bg_value)

    if camera:
        img = apply_camera(img, rng)

    return to_u8(img), local


__all__ = [
    "damage_note", "allocate", "OPERATORS",
    "apply_creases", "apply_soiling", "apply_tears",
    "apply_stains", "apply_fading", "apply_camera",
]
