import sys, json
from pathlib import Path
from multiprocessing import Pool
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CROPS, SPLIT_MANIFEST, NOTE_W, NOTE_H, FIGS
from capture_norm import normalise_capture

WORK_W = 512
ASPECT_TARGET = NOTE_W / NOTE_H
N_WORKERS = 6

TIGHT_LO, TIGHT_HI = 1.9, 2.8


def order_corners(pts):
    s = pts.sum(1); d = np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()],
                     pts[s.argmax()], pts[d.argmax()]], np.float32)


def find_note(small):
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    H, W = small.shape[:2]
    best = None
    for mask in (th, cv2.bitwise_not(th)):
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        rect = cv2.minAreaRect(c)
        rw, rh = rect[1]
        if rw < 8 or rh < 8:
            continue
        area_frac = (rw * rh) / (H * W)
        aspect = max(rw, rh) / min(rw, rh)
        fill = cv2.contourArea(c) / (rw * rh + 1e-6)
        score = (-abs(aspect - ASPECT_TARGET) * 1.2
                 - (0 if area_frac > 0.12 else 6)
                 + fill * 1.5)
        if best is None or score > best[0]:
            best = (score, rect, area_frac, aspect, fill)
    return best


def process(args):
    src, dst = args
    img = cv2.imread(str(src))
    if img is None:
        return {"src": str(src), "status": "unreadable"}
    h, w = img.shape[:2]

    src_aspect = max(h, w) / max(1, min(h, w))
    if TIGHT_LO <= src_aspect <= TIGHT_HI:
        warped = img if w >= h else cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        warped = cv2.resize(warped, (NOTE_W, NOTE_H))
        warped = normalise_capture(warped)
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), warped, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return {"src": str(src), "status": "ok", "dst": str(dst), "path": "tight",
                "area_frac": 1.0, "aspect": round(float(src_aspect), 2), "fill": 1.0}

    scale = WORK_W / w
    small = cv2.resize(img, (WORK_W, max(2, int(h * scale))))

    best = find_note(small)
    if best is None or best[0] < -2.5:
        return {"src": str(src), "status": "no_note"}
    _, rect, area_frac, aspect, fill = best

    box = cv2.boxPoints(rect) / scale
    quad = order_corners(box.astype(np.float32))
    target = np.array([[0, 0], [NOTE_W, 0], [NOTE_W, NOTE_H], [0, NOTE_H]], np.float32)
    warped = cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad, target),
                                 (NOTE_W, NOTE_H))

    if rect[1][0] < rect[1][1]:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
        warped = cv2.resize(warped, (NOTE_W, NOTE_H))

    warped = normalise_capture(warped)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), warped, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {"src": str(src), "status": "ok", "dst": str(dst), "path": "segment",
            "area_frac": round(float(area_frac), 3),
            "aspect": round(float(aspect), 2), "fill": round(float(fill), 3)}


def run_split(name, paths):
    out_dir = CROPS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(p, out_dir / f"{i:06d}.jpg") for i, p in enumerate(paths)]
    with Pool(processes=N_WORKERS) as pool:
        res = pool.map(process, jobs, chunksize=8)
    ok = [r for r in res if r["status"] == "ok"]
    fail_rate = 100 * (1 - len(ok) / max(1, len(res)))
    n_tight = sum(1 for r in ok if r.get("path") == "tight")
    why = {}
    for r in res:
        if r["status"] != "ok":
            why[r["status"]] = why.get(r["status"], 0) + 1
    detail = f"  [tight {n_tight}, segmented {len(ok)-n_tight}]"
    if why:
        detail += "  fails=" + ",".join(f"{k}:{v}" for k, v in sorted(why.items()))
    print(f"{name:24s} {len(ok):5d}/{len(res):5d} ok   ({fail_rate:.1f}% failed){detail}")
    (out_dir / "_log.json").write_text(json.dumps(res, indent=1))
    return name, len(res), len(ok), fail_rate


def sheet(name, n=30):
    files = sorted((CROPS / name).glob("*.jpg"))[:n]
    if not files:
        return
    ims = [cv2.imread(str(f)) for f in files]
    cols = 5
    rows = (len(ims) + cols - 1) // cols
    tw, th = NOTE_W // 2, NOTE_H // 2
    sh = np.full((rows * th, cols * tw, 3), 255, np.uint8)
    for i, im in enumerate(ims):
        r, c = divmod(i, cols)
        sh[r*th:(r+1)*th, c*tw:(c+1)*tw] = cv2.resize(im, (tw, th))
    cv2.imwrite(str(FIGS / f"crops_{name}.jpg"), sh)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=None,
                    help="only these splits (default: all in the manifest). "
                         "The INR splits are cropped by crop_and_label.py "
                         "instead, since Otsu cannot isolate a note from a "
                         "scene containing hands and furniture.")
    args = ap.parse_args()

    manifest = json.loads(SPLIT_MANIFEST.read_text())
    if args.splits:
        manifest = {k: v for k, v in manifest.items() if k in args.splits}
        if not manifest:
            raise SystemExit(f"no split matched {args.splits}")
    summary = []
    for name, paths in manifest.items():
        summary.append(run_split(name, paths))
        sheet(name)
    (CROPS / "_summary.json").write_text(json.dumps(
        [{"split": s, "n": n, "ok": o, "fail_pct": round(f, 2)} for s, n, o, f in summary],
        indent=1))
