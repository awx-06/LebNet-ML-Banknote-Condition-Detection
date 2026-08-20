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


def source_features(path):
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


def crop_features(path):
    img = cv2.imread(str(path))
    if img is None:
        return None
    t = cv2.resize(img, (24, 12), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    lab = cv2.cvtColor(cv2.resize(img, (48, 24), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2LAB).astype(np.float32)
    return (list(t.reshape(-1))
            + [float(lab[..., c].mean()) for c in range(3)]
            + [float(lab[..., c].std()) for c in range(3)])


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
        except Exception as e:
            print(f"  {name}/{tag}: failed ({type(e).__name__})")
    best = max(out.values()) if out else None
    txt = "  ".join(f"{k}={v:.3f}" for k, v in out.items())
    print(f"  {name}: {txt}   -> worst case {best:.3f}" if best else f"  {name}: n/a")

    if feat_names is not None and best is not None:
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

        c = collect(manifest[clean_key], source_features)
        d = collect(manifest[dmg_key], source_features)
        if c and d:
            X = c + d
            y = [0] * len(c) + [1] * len(d)
            print(f"  [A] source metadata only  (n={len(c)} clean / {len(d)} damaged)")
            a = auroc(X, y, "PROBE A", SRC_NAMES)
            report[f"{cur}_probe_A"] = a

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
            print("  [B] crops not found - run segment_notes.py first")

    (FIGS / "confound_probe.json").write_text(json.dumps(report, indent=1))
    print(f"\nwritten -> {FIGS / 'confound_probe.json'}")


if __name__ == "__main__":
    main()
