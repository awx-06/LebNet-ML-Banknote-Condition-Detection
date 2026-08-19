"""Phase 1c - crop and label in ONE pass.

WHY THIS REPLACED AUTOMATIC SEGMENTATION
----------------------------------------
Otsu cannot isolate a banknote from a photo that also contains hands, a desk,
grass and a laptop. Measured on your data it returned the WHOLE FRAME for the
median clean-INR image (area_frac 0.99) while cheerfully reporting "100% ok".
Two hand-tuned replacements plateaued near 50-70%, and their failures were
correlated with damage - a note crumpled into a ball has no straight edges, so
the most damaged notes were exactly the ones being dropped. Silently losing
those biases the test set toward less-damaged examples, which is the confound
this whole project exists to measure.

The fix costs almost nothing, because we only need as many cropped damaged
notes as we were going to hand-label anyway (~200, not 5,125). The detector
proposes a quad, you accept it with a single keypress, and the crop and the
severity label come out of the same pass.

CONTROLS
--------
  1..5     score the note and SAVE the crop, then advance
  s        skip this image (note not visible / unusable) - no crop written
  click x4 set your own corners, in order around the note, then press 1..5
  r        clear your clicks and go back to the detector's proposal
  b        back one image
  q        quit and save

SEVERITY SCALE - use these anchors, they are what Spearman is measured against
  1  pristine     crisp, flat, no folds, no soiling
  2  light        soft folds, slight limpness, still clean
  3  moderate     clear creases, visible soiling or edge wear
  4  heavy        deep creases, heavy soil/stains, small tears or lost corners
  5  severe       torn through, pieces missing, crumpled, barely intact

Scores map to severity (score-1)/4 in [0,1] to match the synthetic label.
The clean synthesis base is drawn from notes you score 1 or 2.
"""
import sys, csv, json, argparse, hashlib
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CROPS, SPLIT_MANIFEST, NOTE_W, NOTE_H, ROOT
from detect import propose, warp, order_quad
from imgnorm import normalise_capture

LABELS = ROOT / "hand_labels.csv"
DISP_W, DISP_H = 1150, 720
FIELDS = ["split", "src", "dst", "score", "quad", "mode"]


def load_rows():
    if not LABELS.exists():
        return {}
    with LABELS.open(newline="", encoding="utf-8") as f:
        return {r["src"]: r for r in csv.DictReader(f)}


def save_rows(rows):
    tmp = LABELS.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for r in rows.values():
            w.writerow(r)
    tmp.replace(LABELS)


def imread_fast(path, max_w=1600):
    """Decode at reduced scale. The crop is warped to 512x256 and then squeezed
    through a 256x128 bottleneck by normalise_capture, so decoding a 4160px
    original at full resolution buys nothing and costs a second per image on a
    OneDrive-backed folder - which is the difference between a tool that feels
    instant and one that is painful to sit through for 400 images."""
    for flag, div in ((cv2.IMREAD_REDUCED_COLOR_8, 8), (cv2.IMREAD_REDUCED_COLOR_4, 4),
                      (cv2.IMREAD_REDUCED_COLOR_2, 2)):
        probe = cv2.imread(path, flag)
        if probe is not None and probe.shape[1] >= max_w:
            return probe
    return cv2.imread(path)


def dst_name(src, split):
    """Stable across sessions. Using the loop index would collide on resume,
    because `todo` shrinks and the index restarts at zero."""
    h = hashlib.md5(src.encode("utf-8")).hexdigest()[:8]
    return f"{Path(src).stem}_{h}.jpg"


class Clicker:
    def __init__(self):
        self.pts = []

    def cb(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.pts) < 4:
            self.pts.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and self.pts:
            self.pts.pop()


def fit(img):
    h, w = img.shape[:2]
    s = min(DISP_W / w, DISP_H / h, 1.0)
    return cv2.resize(img, (int(w * s), int(h * s))), s


def draw(disp, quad_d, pts, info, warn=None):
    v = disp.copy()
    if len(pts) >= 2:
        cv2.polylines(v, [np.array(pts, np.int32)], len(pts) == 4, (0, 200, 255), 2)
    for p in pts:
        cv2.circle(v, p, 5, (0, 200, 255), -1)
    if not pts and quad_d is not None:
        cv2.polylines(v, [quad_d.astype(np.int32)], True, (0, 230, 0), 2)

    bar = np.zeros((64, v.shape[1], 3), np.uint8)
    cv2.putText(bar, info, (10, 24), 0, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    hint = "1-5 score+save   s skip   click x4 = own corners   r reset   b back   q quit"
    cv2.putText(bar, hint, (10, 50), 0, 0.52, (170, 170, 170), 1, cv2.LINE_AA)
    if warn:
        cv2.putText(bar, warn, (v.shape[1] - 330, 24), 0, 0.62, (0, 165, 255), 2, cv2.LINE_AA)
    return np.vstack([v, bar])


def main(split, limit):
    man = json.loads(SPLIT_MANIFEST.read_text())
    if split not in man:
        raise SystemExit(f"unknown split {split}; have {list(man)}")
    paths = man[split][:limit]
    out_dir = CROPS / split
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows()
    todo = [p for p in paths if p not in rows]
    done_already = len(paths) - len(todo)
    if not todo:
        print(f"{split}: all {len(paths)} already done -> {LABELS}")
        return
    print(f"{split}: {done_already} done, {len(todo)} to go")

    cv2.namedWindow("crop+label", cv2.WINDOW_AUTOSIZE)
    clk = Clicker()
    cv2.setMouseCallback("crop+label", clk.cb)

    i = 0
    while 0 <= i < len(todo):
        src = todo[i]
        img = imread_fast(src)
        if img is None:
            rows[src] = dict(split=split, src=src, dst="", score="", quad="", mode="unreadable")
            save_rows(rows); i += 1; continue

        disp, s = fit(img)
        quad = propose(img)
        quad_d = quad * s if quad is not None else None
        clk.pts = []
        warn = None if quad is not None else "no proposal - click 4"

        while True:
            info = (f"[{split}]  {done_already + i + 1}/{done_already + len(todo)}  "
                    f"{Path(src).name}")
            cv2.imshow("crop+label", draw(disp, quad_d, clk.pts, info, warn))
            k = cv2.waitKey(20) & 0xFF

            if k == ord("q"):
                save_rows(rows); cv2.destroyAllWindows()
                print(f"saved {len(rows)} rows -> {LABELS}")
                return
            if k == ord("r"):
                clk.pts = []
                continue
            if k == ord("b"):
                if i > 0:
                    prev = todo[i - 1]
                    rows.pop(prev, None)
                    save_rows(rows)
                    i -= 1
                break
            if k == ord("s"):
                rows[src] = dict(split=split, src=src, dst="", score="",
                                 quad="", mode="skip")
                save_rows(rows); i += 1
                break
            if k in [ord(str(n)) for n in range(1, 6)]:
                score = int(chr(k))
                if len(clk.pts) == 4:
                    q = np.array(clk.pts, np.float32) / s
                    mode = "manual"
                elif quad is not None:
                    q = quad
                    mode = "proposal"
                else:
                    warn = "click 4 corners first"
                    continue
                crop = warp(img, q, NOTE_W, NOTE_H)
                crop = normalise_capture(crop)
                dst = out_dir / dst_name(src, split)
                cv2.imwrite(str(dst), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows[src] = dict(split=split, src=src, dst=str(dst), score=score,
                                 quad=json.dumps(order_quad(q).tolist()), mode=mode)
                save_rows(rows); i += 1
                break

    save_rows(rows)
    cv2.destroyAllWindows()
    scored = [r for r in rows.values() if r["split"] == split and r["score"]]
    print(f"\n{split}: {len(scored)} scored, "
          f"{sum(1 for r in rows.values() if r['split']==split and r['mode']=='skip')} skipped")
    if scored:
        import collections
        c = collections.Counter(int(r["score"]) for r in scored)
        print("  score histogram: " + "  ".join(f"{k}:{c.get(k,0)}" for k in range(1, 6)))
        acc = sum(1 for r in scored if r["mode"] == "proposal")
        print(f"  detector proposal accepted on {acc}/{len(scored)} "
              f"({100*acc/len(scored):.0f}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("--limit", type=int, default=250)
    a = ap.parse_args()
    main(a.split, a.limit)
