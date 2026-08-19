"""The four non-crease damage operators.

Each takes (img_float_bgr, severity, rng) and returns a modified image.
Kept independent so the ablation can disable any one of them.
"""
import cv2
import numpy as np

from .util import fbm, edge_weight, center_band, smooth_polygon


# ---------------------------------------------------------------------------
# SOILING - grime from handling
# ---------------------------------------------------------------------------
def apply_soiling(img, severity, rng):
    """Low-frequency grime, biased to edges and the centre fold.

    Cheapest realism per line of code. The key detail is the spatial bias:
    uniform noise looks like a filter, edge/centre-weighted noise looks
    like a note people have actually held.
    """
    if severity <= 0:
        return img
    h, w = img.shape[:2]

    dirt = fbm((h, w), rng, octaves=4, base_scale=rng.integers(3, 7))
    bias = 0.45 + 0.55 * np.maximum(edge_weight((h, w), falloff=0.42),
                                    center_band((h, w), sigma=0.10) * 0.8)
    dirt = np.clip(dirt * bias, 0, 1)
    # Push the grime field toward a blotchy distribution. Raw fbm is roughly
    # mid-grey everywhere, which darkens the note UNIFORMLY and reads as an
    # exposure change; real grime is patchy, with clean paper between dark
    # patches. The gamma buys that contrast for one multiply.
    dirt = np.clip(dirt ** 1.45 * 1.45, 0, 1)

    # darken. Raised from 0.32: against real Meshram notes, which are deep
    # brown across whole regions, the old ceiling left synthetic "heavily
    # soiled" notes looking merely dusty.
    darken = 1.0 - severity * 0.62 * dirt
    out = img * darken[..., None]

    # shift toward yellow-grey (B down, R slightly up) - aged paper
    tint = severity * 0.26 * dirt
    out[..., 0] *= (1 - tint * 1.15)   # blue
    out[..., 1] *= (1 - tint * 0.45)   # green
    out[..., 2] *= (1 - tint * 0.12)   # red

    # grime kills local contrast
    mean = out.mean()
    out = mean + (out - mean) * (1 - severity * 0.18)

    return np.clip(out, 0, 1)


# ---------------------------------------------------------------------------
# TEARS AND MISSING REGIONS
# ---------------------------------------------------------------------------
def apply_tears(img, severity, rng, bg_value=None, return_mask=False):
    """Edge-originating tears and missing corners.

    Tears propagate inward from the border; they essentially never appear
    as holes in the middle of a note. Missing corners are the single most
    common structural damage, so they get the highest weight.

    Removed material is filled with `bg_value` (the surface behind the
    note). At generation time this is set to the background the note is
    composited onto.

    With `return_mask=True` also returns the removal mask, so the caller can
    re-assert the hole after later operators have run. This matters: fading
    and soiling are processes that act on PAPER, and a region where the paper
    is gone must not be faded, soiled or blurred along with it. Without that,
    the ops downstream of tear quietly filled the holes back in - a note
    generated at tear=0.99 came out visibly intact.
    """
    if severity <= 0:
        return (img, np.zeros(img.shape[:2], np.float32)) if return_mask else img
    h, w = img.shape[:2]
    diag = np.hypot(h, w)
    if bg_value is None:
        bg_value = float(rng.uniform(0.10, 0.45))

    mask = np.zeros((h, w), np.float32)
    n_events = int(np.clip(round(severity * 4 + rng.normal(0, 0.7)), 1, 5))

    for _ in range(n_events):
        kind = rng.random()

        if kind < 0.55:
            # --- missing corner ---
            corner = rng.integers(0, 4)
            cx, cy = [(0, 0), (w, 0), (w, h), (0, h)][corner]
            # Widened from uniform(0.07, 0.20). Against the real Meshram notes
            # - which are routinely torn clean through or missing a third of
            # the bill - a "severe" synthetic corner loss of 40px on a 512x256
            # note read as a nick, not as damage.
            r = diag * (0.25 + 0.75 * severity) * rng.uniform(0.11, 0.32)
            poly = smooth_polygon(cx, cy, r, rng, n_points=10, jitter=0.55)
            cv2.fillPoly(mask, [poly], 1.0)

        elif kind < 0.90:
            # --- edge tear propagating inward ---
            side = rng.integers(0, 4)
            if side == 0:   start, direction = np.array([rng.uniform(0, w), 0.0]),  np.array([0.0, 1.0])
            elif side == 1: start, direction = np.array([rng.uniform(0, w), h]),    np.array([0.0, -1.0])
            elif side == 2: start, direction = np.array([0.0, rng.uniform(0, h)]),  np.array([1.0, 0.0])
            else:           start, direction = np.array([w, rng.uniform(0, h)]),    np.array([-1.0, 0.0])

            length = diag * (0.2 + 0.8 * severity) * rng.uniform(0.14, 0.38)
            n_seg = 9
            pts, pos = [start.copy()], start.copy()
            ang = np.arctan2(direction[1], direction[0])
            for i in range(n_seg):
                ang += rng.normal(0, 0.28)          # ragged wander
                pos = pos + (length / n_seg) * np.array([np.cos(ang), np.sin(ang)])
                pts.append(pos.copy())

            # widen toward the origin: tears are broad at the edge, sharp at the tip
            base_w = max(2.0, diag * (0.3 + 0.7 * severity) * rng.uniform(0.020, 0.048))
            for i in range(len(pts) - 1):
                t = 1.0 - i / (len(pts) - 1)
                thick = max(1, int(base_w * (0.10 + 1.90 * t)))
                cv2.line(mask, tuple(pts[i].astype(int)),
                         tuple(pts[i + 1].astype(int)), 1.0, thick)

        else:
            # --- small hole, only at high severity ---
            if severity < 0.55:
                continue
            cx = rng.uniform(0.15, 0.85) * w
            cy = rng.uniform(0.15, 0.85) * h
            r = diag * rng.uniform(0.008, 0.030) * severity
            poly = smooth_polygon(cx, cy, r, rng, n_points=9, jitter=0.6)
            cv2.fillPoly(mask, [poly], 1.0)

    mask = cv2.GaussianBlur(mask, (0, 0), 0.8)
    mask = np.clip(mask, 0, 1)

    out = img * (1 - mask[..., None]) + bg_value * mask[..., None]

    # thin darker rim where paper fibers are exposed at the tear edge
    rim = cv2.dilate(mask, np.ones((5, 5), np.uint8)) - mask
    rim = cv2.GaussianBlur(np.clip(rim, 0, 1), (0, 0), 1.0)
    out *= (1 - 0.42 * rim[..., None])

    out = np.clip(out, 0, 1)
    return (out, mask) if return_mask else out


def reassert_tears(img, mask, bg_value):
    """Punch the missing region back out after paper-acting operators ran."""
    if mask is None or not mask.any():
        return img
    m = mask[..., None]
    out = img * (1 - m) + bg_value * m
    rim = cv2.dilate(mask, np.ones((5, 5), np.uint8)) - mask
    rim = cv2.GaussianBlur(np.clip(rim, 0, 1), (0, 0), 1.0)
    out *= (1 - 0.42 * rim[..., None])
    return np.clip(out, 0, 1)


# ---------------------------------------------------------------------------
# STAINS AND INK MARKS
# ---------------------------------------------------------------------------
def apply_stains(img, severity, rng):
    """Liquid stains (soft blobs) and pen marks (thin strokes).

    Localised and high-contrast, which makes this the easiest damage type
    for a CNN to pick up. Expect it to contribute less to transfer than
    intuition suggests - check the ablation.
    """
    if severity <= 0:
        return img
    h, w = img.shape[:2]
    diag = np.hypot(h, w)
    out = img.copy()

    n = int(np.clip(round(severity * 3 + rng.normal(0, 0.8)), 1, 5))
    for _ in range(n):
        if rng.random() < 0.6:
            # --- liquid stain: soft, coloured, irregular ---
            layer = np.zeros((h, w), np.float32)
            cx = rng.uniform(0.1, 0.9) * w
            cy = rng.uniform(0.1, 0.9) * h
            r = min(diag * 0.16, diag * rng.uniform(0.06, 0.20) * (0.5 + severity))
            poly = smooth_polygon(cx, cy, r, rng, n_points=16, jitter=0.5)
            cv2.fillPoly(layer, [poly], 1.0)
            layer = cv2.GaussianBlur(layer, (0, 0), max(1.5, r * 0.35))

            # coffee / water / rust palette
            colour = np.array([
                rng.uniform(0.10, 0.28),
                rng.uniform(0.18, 0.42),
                rng.uniform(0.28, 0.55),
            ], np.float32)
            alpha = layer * severity * rng.uniform(0.35, 0.62)
            out = out * (1 - alpha[..., None]) + colour * alpha[..., None]

            # darker ring where liquid dried at the boundary
            ring = np.clip(cv2.GaussianBlur(layer, (0, 0), r * 0.12) - layer, 0, 1)
            out *= (1 - 0.25 * severity * ring[..., None])

        else:
            # --- pen stroke ---
            layer = np.zeros((h, w), np.float32)
            x, y = rng.uniform(0, w), rng.uniform(0, h)
            ang = rng.uniform(0, 2 * np.pi)
            thick = max(2, int(diag * rng.uniform(0.004, 0.010)))
            for _ in range(rng.integers(4, 12)):
                ang += rng.normal(0, 0.5)
                nx = x + diag * rng.uniform(0.03, 0.10) * np.cos(ang)
                ny = y + diag * rng.uniform(0.03, 0.10) * np.sin(ang)
                cv2.line(layer, (int(x), int(y)), (int(nx), int(ny)), 1.0, thick)
                x, y = nx, ny
            layer = cv2.GaussianBlur(layer, (0, 0), 0.7)

            ink = np.array([rng.uniform(0.05, 0.35),
                            rng.uniform(0.05, 0.25),
                            rng.uniform(0.05, 0.25)], np.float32)
            alpha = layer * severity * rng.uniform(0.5, 0.9)
            out = out * (1 - alpha[..., None]) + ink * alpha[..., None]

    return np.clip(out, 0, 1)


# ---------------------------------------------------------------------------
# FADING - the hard one
# ---------------------------------------------------------------------------
def apply_fading(img, severity, rng):
    """Ink wear: desaturation, contrast loss, edge softening.

    No localised cue at all - it is a global, low-frequency change. This
    makes it the damage type least likely to survive synthetic-to-real
    transfer, which is exactly what makes it interesting in the ablation.
    """
    if severity <= 0:
        return img
    h, w = img.shape[:2]

    # uneven wear: some regions fade more than others
    wear = fbm((h, w), rng, octaves=3, base_scale=2)
    wear = 0.55 + 0.45 * wear
    wear = wear * (0.6 + 0.4 * edge_weight((h, w), falloff=0.55))
    local = severity * wear

    hsv = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_BGR2HSV)
    hsv[..., 1] *= (1 - 0.55 * local)                    # desaturate
    # Pull VALUE toward a mid paper tone, i.e. compress contrast from BOTH
    # ends. The previous version was `v*(1-0.10*local) + 0.10*local`, which
    # lifts every pixel toward 1.0 - a bright pixel at 0.9 came out at 0.91
    # and a dark one at 0.2 came out at 0.28. Everything got brighter, so high
    # severities rendered as a bleached, washed-out note. Real circulated
    # paper does the opposite: it loses contrast while getting DARKER and
    # yellower. PAPER_TONE is the fixed point it decays toward.
    PAPER_TONE = 0.55
    k = 0.30 * local
    hsv[..., 2] = hsv[..., 2] * (1 - k) + PAPER_TONE * k
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # aged paper yellows: blue channel drops fastest
    out[..., 0] *= (1 - 0.12 * local)
    out[..., 1] *= (1 - 0.04 * local)

    # small residual global contrast loss on top of the per-pixel decay above
    mean = out.mean()
    out = mean + (out - mean) * (1 - severity * 0.12)

    # printed detail softens as ink wears off the fibers
    if severity > 0.15:
        sigma = severity * 1.2
        out = cv2.GaussianBlur(out, (0, 0), max(0.35, sigma))

    return np.clip(out, 0, 1)
