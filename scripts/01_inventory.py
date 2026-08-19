"""Phase 0 - audit. Answers two questions that determine the whole pipeline:
   (1) are notes cropped tight or shot in a scene?  -> do we need segmentation?
   (2) is the 'clean' set actually clean?           -> is the synthesis base sound?
Run this FIRST and actually look at the contact sheets."""
import sys, random
from collections import Counter
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import RAW, FIGS, IMG_EXTS, SEED


def list_images(root):
    root = Path(root)
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS)


def inventory(root, name):
    files = list_images(root)
    print(f"\n=== {name} ===")
    print(f"root  : {root}")
    print(f"images: {len(files)}")
    if not files:
        print("  !! nothing found - check the path in config.py")
        return files

    folders = Counter(p.parent.relative_to(Path(root)).as_posix() for p in files)
    print(f"folders: {len(folders)}")
    for f, c in sorted(folders.items(), key=lambda kv: -kv[1])[:12]:
        print(f"  {c:6d}  {f or '.'}")

    rng = random.Random(SEED)
    sample = rng.sample(files, min(150, len(files)))
    dims, bad = Counter(), 0
    for p in sample:
        im = cv2.imread(str(p))
        if im is None:
            bad += 1
            continue
        dims[im.shape[:2]] += 1
    print(f"dimensions (n={len(sample)}, unreadable={bad}):")
    for (h, w), c in dims.most_common(6):
        print(f"  {c:5d}  {w}x{h}  (aspect {w/h:.2f})")
    return files


def contact_sheet(files, out, n=30, cols=6, thumb=240):
    if not files:
        return
    rng = random.Random(SEED)
    picks = rng.sample(files, min(n, len(files)))
    rows = (len(picks) + cols - 1) // cols
    sheet = np.full((rows * thumb, cols * thumb, 3), 255, np.uint8)
    for i, p in enumerate(picks):
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        s = thumb / max(h, w)
        im = cv2.resize(im, (int(w * s), int(h * s)))
        r, c = divmod(i, cols)
        y = r * thumb + (thumb - im.shape[0]) // 2
        x = c * thumb + (thumb - im.shape[1]) // 2
        sheet[y:y + im.shape[0], x:x + im.shape[1]] = im
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"  -> {out}")


if __name__ == "__main__":
    for key, path in RAW.items():
        files = inventory(path, key)
        contact_sheet(files, FIGS / f"sheet_{key}.jpg")
    print("\nNow OPEN the contact sheets in figs/ and answer:")
    print("  1. cropped tight, or note-in-a-scene?")
    print("  2. does the 'clean' set contain visibly worn notes?")
