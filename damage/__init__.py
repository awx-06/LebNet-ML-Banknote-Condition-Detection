"""Procedural banknote damage synthesis.

The core idea: sample a target overall severity S, distribute it randomly
across the five operators, apply them, and label the result S. This is why
synthesis beats collection - you get CONTINUOUS labels at zero annotation
cost, where a human labeller would give you three noisy buckets.

The random allocation matters. If every operator always got S/5, the model
would only ever see one combination per severity level and would learn that
specific recipe. Random allocation means it sees "0.6 total" as heavy
creasing alone, as moderate soiling plus a tear, as light everything - and
has to learn what those have in common.
"""
import numpy as np

from .creases import apply_creases
from .operators import (apply_soiling, apply_tears, apply_stains, apply_fading,
                        reassert_tears)
from .camera import apply_camera
from .util import to_float, to_u8

OPERATORS = ["crease", "soil", "tear", "stain", "fade"]

# Relative likelihood of each damage type carrying weight. Creasing and
# soiling dominate real circulation wear; holes and ink are rarer.
_PRIOR = np.array([0.32, 0.28, 0.15, 0.09, 0.16])


def allocate(severity, rng, enabled=None):
    """Split a target severity across the enabled operators.

    Returns a dict {operator_name: local_severity}.
    """
    if enabled is None:
        enabled = OPERATORS
    mask = np.array([op in enabled for op in OPERATORS], dtype=float)
    if mask.sum() == 0:
        return {op: 0.0 for op in OPERATORS}

    # Dirichlet gives a random split that sums to 1; alpha controls how
    # concentrated it is. Low alpha => often one dominant damage type,
    # which is what real notes look like.
    alpha = np.maximum(_PRIOR * mask * 6.0, 1e-3)
    weights = rng.dirichlet(alpha)
    weights *= mask
    weights /= weights.sum() + 1e-9

    # Normalise so the DOMINANT operator sits exactly at `severity` and the
    # others scale below it. Without this, a note labelled S=0.37 could carry
    # crease severity 0.73 - the label would not track what you actually see,
    # and the regression target would be miscalibrated against appearance.
    #
    # Interpretation of the label is therefore: "the worst single damage type
    # on this note is at level S." State this in the report - it is the
    # definition your Spearman correlation is implicitly tested against.
    peak = weights.max()
    if peak > 1e-9:
        weights = weights / peak
    local = np.clip(weights * severity, 0, 1)
    return {op: float(v) for op, v in zip(OPERATORS, local)}


def damage_note(img_u8, severity, rng, enabled=None, bg_value=None,
                camera=True):
    """Apply damage at `severity` and return (image_u8, per-operator dict).

    `enabled` restricts which operators run - this is the ablation hook.
    """
    img = to_float(img_u8)
    local = allocate(severity, rng, enabled)

    # Order matters physically: structural damage first, then surface
    # contamination, then ink wear. Creasing a note that already has a
    # hole is right; tearing a note after staining it is not.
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

    # Re-punch the missing region. Fading, soiling and staining all act on
    # PAPER; where the paper is gone they must not apply. Running them over a
    # torn hole was quietly filling it back in - fading in particular pulls
    # every pixel toward a mid tone, so a note generated at tear=0.99 came out
    # looking intact and the whole tear operator was invisible in the output.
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
