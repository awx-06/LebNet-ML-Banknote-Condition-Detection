"""Phase 0b - the disjoint split. RUN THIS BEFORE GENERATING ANYTHING.

The clean sets do double duty: synthesis base AND the clean half of the
AUROC eval. If synthetic damage is applied to image #47 and image #47 also
appears in evaluation, the AUROC is fiction and you will not notice.

This writes a manifest and never touches it again."""
import sys, json, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import RAW, SPLIT_MANIFEST, IMG_EXTS, SEED, MAX_BASE_IMAGES, MAX_TEST_IMAGES

BASE_FRACTION = 0.70   # 70% become synthesis bases, 30% are held out clean


def list_images(root):
    root = Path(root)
    return sorted(str(p) for p in root.rglob("*")
                  if p.suffix.lower() in IMG_EXTS) if root.exists() else []


def main():
    rng = random.Random(SEED)
    manifest = {}

    for key in ("clean_inr", "clean_usd"):
        files = list_images(RAW[key])
        if not files:
            print(f"[skip] {key}: no images")
            continue
        rng.shuffle(files)
        cut = int(len(files) * BASE_FRACTION)
        base, held = files[:cut], files[cut:]
        manifest[f"{key}_base"] = base[:MAX_BASE_IMAGES]
        manifest[f"{key}_eval_clean"] = held[:MAX_TEST_IMAGES]
        print(f"{key:12s} {len(files):5d} -> base {len(manifest[f'{key}_base']):4d} "
              f"| eval_clean {len(manifest[f'{key}_eval_clean']):4d}")

    for key in ("damaged_inr", "damaged_usd"):
        files = list_images(RAW[key])
        if not files:
            print(f"[skip] {key}: no images")
            continue
        rng.shuffle(files)
        manifest[f"{key}_eval"] = files[:MAX_TEST_IMAGES]
        print(f"{key:12s} {len(files):5d} -> eval {len(manifest[f'{key}_eval']):4d}")

    # hard assertion: no file may appear in more than one split
    seen = {}
    for split, paths in manifest.items():
        for p in paths:
            if p in seen:
                raise SystemExit(f"LEAK: {p} in both {seen[p]} and {split}")
            seen[p] = split

    SPLIT_MANIFEST.write_text(json.dumps(manifest, indent=1))
    print(f"\nno leakage. manifest -> {SPLIT_MANIFEST}")


if __name__ == "__main__":
    main()
