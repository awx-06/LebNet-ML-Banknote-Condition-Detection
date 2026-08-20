import cv2
import numpy as np

WORK_W = 512


def _masks(small):
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    g = cv2.bilateralFilter(g, 7, 60, 60)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    out = []
    for tag, ch in (("gray", g), ("sat", s), ("val", v)):
        _, t = cv2.threshold(ch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        out += [(tag + "+", t), (tag + "-", cv2.bitwise_not(t))]
    out.append(("paper", ((s < 110) & (v > 60)).astype(np.uint8) * 255))
    edges = cv2.Canny(g, 40, 120)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    out.append(("canny", cv2.morphologyEx(edges, cv2.MORPH_CLOSE,
                                          np.ones((15, 15), np.uint8))))
    return out


def _score(c, shape, hsv):
    H, W = shape
    rect = cv2.minAreaRect(c)
    (cx, cy), (rw, rh), _ = rect
    if rw < 20 or rh < 20:
        return None
    af = (rw * rh) / (H * W)
    if not (0.03 < af < 0.88):
        return None
    aspect = max(rw, rh) / max(1e-6, min(rw, rh))
    if not (1.02 < aspect < 4.5):
        return None
    fill = cv2.contourArea(c) / (rw * rh + 1e-6)
    if fill < 0.55:
        return None

    m = np.zeros((H, W), np.uint8)
    cv2.drawContours(m, [c], -1, 255, -1)
    sel = m > 0
    if sel.sum() < 50:
        return None
    sat_in = float(hsv[..., 1][sel].mean())
    val_in = float(hsv[..., 2][sel].mean())
    sat_out = float(hsv[..., 1][~sel].mean()) if (~sel).any() else sat_in

    x, y, bw, bh = cv2.boundingRect(c)
    touch = (x <= 2) + (y <= 2) + (x + bw >= W - 2) + (y + bh >= H - 2)
    dc = np.hypot(cx - W / 2, cy - H / 2) / (np.hypot(W, H) / 2)

    sc = (fill * 2.0
          + np.clip((sat_out - sat_in) / 60.0, -1, 1.5) * 1.0
          + np.clip((val_in - 70) / 120.0, 0, 1) * 0.6
          - max(0.0, (sat_in - 85) / 70.0) * 1.4
          - abs(aspect - 2.0) * 0.35
          - dc * 1.2
          - touch * 0.7
          + (0.5 if 0.08 < af < 0.65 else 0.0))
    return float(sc), rect


def propose(img):
    h, w = img.shape[:2]
    sc = WORK_W / w
    small = cv2.resize(img, (WORK_W, max(2, int(h * sc))))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    best = None
    for _, m in _masks(small):
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:4]:
            r = _score(c, small.shape[:2], hsv)
            if r and (best is None or r[0] > best[0]):
                best = r
    if best is None:
        return None
    return (cv2.boxPoints(best[1]) / sc).astype(np.float32)


def order_quad(pts):
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    start = int(np.argmin(pts.sum(1)))
    pts = np.roll(pts, -start, axis=0)
    e01 = np.linalg.norm(pts[1] - pts[0])
    e12 = np.linalg.norm(pts[2] - pts[1])
    if e01 < e12:
        pts = np.roll(pts, -1, axis=0)
    return pts.astype(np.float32)


def warp(img, quad, out_w, out_h):
    q = order_quad(quad)
    tgt = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, tgt), (out_w, out_h))
