"""Phase 1b - measure how separable the two REAL sets are for reasons that
have nothing to do with damage.

WHY THIS EXISTS
---------------
The damaged INR set (Meshram) is uniformly 1280x768. The clean INR set runs
from 593x1280 up to 4160x2340. A classifier can therefore tell the two apart
perfectly by looking at capture metadata alone, never once looking at a crease.
If we do not measure that, our headline AUROC is unfalsifiable: a 0.95 could be
damage detection or it could be "this file came from the other folder".

TWO PROBES, AND THEY MEAN DIFFERENT THINGS
------------------------------------------
Probe A - SOURCE METADATA ONLY. Width, height, aspect, megapixels, file size,
    bytes-per-pixel, container format. Damage cannot influence ANY of these: a
    torn note does not change the resolution the photographer shot at. So every
    point of AUROC above 0.5 here is pure confound. This is the honest number
    and it belongs in the report verbatim.

Probe B - CROP PIXELS, heavily downsampled colour statistics. This is an UPPER
    BOUND, not a confound measurement, because soiling and fading genuinely do
    shift colour - a real signal lives in here alongside the artefact. Its
    value is the BEFORE/AFTER when NORMALISE_CAPTURE is toggled: a large drop
    means the normalisation removed capture-specific information rather than
    damage information.

WHAT AN EARLIER VERSION GOT WRONG
---------------------------------
v1 of this probe computed laplacian variance and high-pass energy on the
full-resolution image and called it a confound measurement. It is not. A torn,
creased note genuinely carries more high-frequency energy than a flat one, so
that probe conflated the artefact it was hunting with the signal it was
supposed to protect. It reported 0.895 -> 0.971 and made normalisation look
actively harmful. Only features damage cannot produce may be used for Probe A.
"""
import sys, json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CROPS, SPLIT_MANIFEST, FIGS, SEED, NORMALISE_CAPTURE

MAX_PER_CLASS = 700


# ------------------------------------------------------------------ probe A
def source_features(path):
    """Only things a camera/pipeline decides. Damage cannot move these.

    Dimensions come from the file HEADER via PIL - no pixels are decoded, so
    this is exact (not rounded to a multiple of 8 like a reduced-scale read)
    and it runs in milliseconds over thousands of files."""
    p = Path(path)
    try:
        kb = p.stat().st_size / 1024.0
        with Image.open(p) as im:
            w, h = im.size
    except Exception:
        return None
    mp = (w * h) / 1e6
    return [w, h, max(w, h) / max(1, min(w, h)), mp, kb,
            kb * 1024 / max(1.0, w * h), 1.0 if p.suffix.lower() == ".png" else 0.0]


SRC_NAMES = ["width", "height", "aspect", "megapixels", "file_kb",
             "bytes_per_pixel", "is_png"]


# ------------------------------------------------------------------ probe B
def crop_features(path):
    """Downsampled colour statistics of the RECTIFIED crop. Upper bound only -
    soiling really does change colour, so this number is not purely confound."""
    img = cv2.imread(str(path))
    if img is None:
        return None
    t = cv2.resize(img, (24, 12), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    lab = cv2.cvtColor(cv2.resize(img, (48, 24), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2LAB).astype(np.float32)
    return (list(t.reshape(-1))
            + [float(lab[..., c].mean()) for c in range(3)]
            + [float(lab[..., c].std()) for c in range(3)])


# ------------------------------------------------------------------ scoring
def auroc(X, y, name, feat_names=None):
    X = np.asarray(X, np.float64)
    y = np.asarray(y, np.int32)
    if len(np.unique(y)) < 2:
        print(f"  {name}: only one class present, skipped")
        return None
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    out = {}
    for tag, clf in (("linear", make_pipeline(StandardScaler(),
                                              LogisticRegression(max_iter=2000))),
                     ("boosted", GradientBoostingClassifier(random_state=SEED))):
        try:
            pr = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
            out[tag] = float(roc_auc_score(y, pr))
        except Exception as e:                      # tiny/degenerate splits
            print(f"  {name}/{tag}: failed ({type(e).__name__})")
    best = max(out.values()) if out else None
    txt = "  ".join(f"{k}={v:.3f}" for k, v in out.items())
    print(f"  {name}: {txt}   -> worst case {best:.3f}" if best else f"  {name}: n/a")

    if feat_names is not None and best is not None:
        # which single feature does the damage? one-feature AUROCs, sorted
        singles = []
        for i, fn in enumerate(feat_names):
            col = X[:, i]
            if np.ptp(col) == 0:
                continue
            a = roc_auc_score(y, col)
            singles.append((max(a, 1 - a), fn))
        singles.sort(reverse=True)
        top = ", ".join(f"{fn} {a:.3f}" for a, fn in singles[:4])
        print(f"      strongest single features: {top}")
    return best


def collect(paths, fn, limit=MAX_PER_CLASS):
    rows = []
    for p in paths[:limit]:
        f = fn(p)
        if f is not None:
            rows.append(f)
    return rows


def main():
    manifest = json.loads(SPLIT_MANIFEST.read_text())
    report = {"normalise_capture": NORMALISE_CAPTURE}

    pairs = [("INR", "clean_inr_eval_clean", "damaged_inr_eval"),
             ("USD", "clean_usd_eval_clean", "damaged_usd_eval")]

    for cur, clean_key, dmg_key in pairs:
        if clean_key not in manifest or dmg_key not in manifest:
            print(f"\n[{cur}] missing a split, skipped")
            continue
        print(f"\n=== {cur}: {clean_key}  vs  {dmg_key} ===")

        # ---- Probe A: source files, before anything we did to them ----
        c = collect(manifest[clean_key], source_features)
        d = collect(manifest[dmg_key], source_features)
        if c and d:
            X = c + d
            y = [0] * len(c) + [1] * len(d)
            print(f"  [A] source metadata only  (n={len(c)} clean / {len(d)} damaged)")
            a = auroc(X, y, "PROBE A", SRC_NAMES)
            report[f"{cur}_probe_A"] = a

        # ---- Probe B: our rectified + normalised crops ----
        cc = sorted((CROPS / clean_key).glob("*.jpg"))
        dd = sorted((CROPS / dmg_key).glob("*.jpg"))
        if cc and dd:
            c2 = collect([str(p) for p in cc], crop_features)
            d2 = collect([str(p) for p in dd], crop_features)
            if c2 and d2:
                X = c2 + d2
                y = [0] * len(c2) + [1] * len(d2)
                print(f"  [B] crop colour stats  (n={len(c2)} clean / {len(d2)} damaged)"
                      f"   NORMALISE_CAPTURE={NORMALISE_CAPTURE}")
                b = auroc(X, y, "PROBE B")
                report[f"{cur}_probe_B"] = b
        else:
            print("  [B] crops not found - run 03_segment.py first")

    (FIGS / "confound_probe.json").write_text(json.dumps(report, indent=1))
    print("\n" + "=" * 70)
    print("HOW TO READ THIS")
    print("  PROBE A is the honest confound number. Damage cannot change the")
    print("  resolution a photo was taken at, so everything above 0.500 is the")
    print("  dataset betraying its own origin. Report it in the limitations")
    print("  section WITH the value, do not paraphrase it away.")
    print("  PROBE B is an upper bound, not a confound - soiling genuinely")
    print("  changes colour. Toggle NORMALISE_CAPTURE in config.py and re-run")
    print("  to see how much capture-specific information it removes.")
    print(f"\n  written -> {FIGS / 'confound_probe.json'}")


if __name__ == "__main__":
    main()
