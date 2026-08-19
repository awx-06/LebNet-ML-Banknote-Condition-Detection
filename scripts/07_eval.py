"""Phase 7 - evaluation harness and the transfer matrix.

WHY THE PRIMARY METRIC CHANGED
------------------------------
The original design made AUROC(real clean vs real damaged) primary. On this
data that metric is not trustworthy, and 03b_confound_probe.py says so with a
number: the damaged INR set is uniformly 1280x768 while the clean INR set runs
to 4160x2340, so the two are separable from FILE METADATA ALONE, without ever
looking at a crease. A cross-set AUROC therefore cannot distinguish "detects
damage" from "recognises which folder this came from".

The fix is to evaluate ENTIRELY WITHIN the Meshram damaged set. That set spans
the full range on its own - from notes with one soft fold to notes torn clean
in half - and every image in it is 1280x768 from the same collection. Any
ranking signal measured inside it cannot be capture confound, because there is
no capture difference left to exploit.

PRIMARY    Spearman rho between predicted severity and hand severity, over the
           hand-labelled Meshram crops. Measures DEGREE, which is what the
           model claims to predict.

SECONDARY  AUROC within the same set: positives are notes hand-scored 4-5,
           negatives are notes hand-scored 1-2. Same images, same camera, same
           resolution - so this is a clean detection number.

REPORTED BUT NOT TRUSTED
           Cross-set AUROC (clean_inr crops vs damaged_inr crops). Printed for
           continuity with the original design and because hiding it would be
           worse than showing it, but it must be quoted next to the Probe A
           confound value, never on its own.
"""
import sys, csv, json, argparse
from pathlib import Path
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CROPS, RUNS, FIGS, TRAIN_W, TRAIN_H, ROOT

TF = T.Compose([T.Resize((TRAIN_H, TRAIN_W)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def _build():
    import torch.nn as nn
    from torchvision.models import resnet18
    m = resnet18(weights=None)
    m.fc = nn.Sequential(nn.Linear(m.fc.in_features, 1), nn.Sigmoid())
    return m


def load(run_tag, dev):
    m = _build()
    m.load_state_dict(torch.load(RUNS / run_tag / "best.pt", map_location=dev))
    return m.to(dev).eval()


@torch.no_grad()
def score_files(model, files, dev, bs=64):
    out = []
    for i in range(0, len(files), bs):
        batch = files[i:i + bs]
        x = torch.stack([TF(Image.open(f).convert("RGB")) for f in batch]).to(dev)
        out.extend(model(x).cpu().numpy().ravel().tolist())
    return np.array(out)


def score_dir(model, d, dev, limit=None):
    files = sorted(Path(d).glob("*.jpg"))
    if limit:
        files = files[:limit]
    if not files:
        return [], np.array([])
    return files, score_files(model, files, dev)


def read_hand_labels(path):
    """-> {split: [(Path(dst), severity_0_1, score_1_5), ...]}"""
    p = Path(path)
    if not p.exists():
        return {}
    by_split = {}
    with p.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("score") or not r.get("dst"):
                continue
            dst = Path(r["dst"])
            if not dst.exists():
                continue
            s = int(r["score"])
            by_split.setdefault(r["split"], []).append((dst, (s - 1) / 4.0, s))
    return by_split


def within_set(model, items, dev, name):
    """Spearman + within-set AUROC over hand-labelled crops from ONE source."""
    if len(items) < 20:
        return None
    files = [i[0] for i in items]
    truth = np.array([i[1] for i in items])
    score5 = np.array([i[2] for i in items])
    pred = score_files(model, files, dev)

    rho, pv = spearmanr(pred, truth)
    res = {"n": len(items), "spearman": float(rho), "p": float(pv),
           "mean_pred": float(pred.mean())}

    hi, lo = score5 >= 4, score5 <= 2
    if hi.sum() >= 5 and lo.sum() >= 5:
        y = np.r_[np.zeros(lo.sum()), np.ones(hi.sum())]
        s = np.r_[pred[lo], pred[hi]]
        res.update({"auroc_within": float(roc_auc_score(y, s)),
                    "n_low": int(lo.sum()), "n_high": int(hi.sum())})
    # per-bucket mean prediction: shows monotonicity at a glance
    res["by_score"] = {int(k): round(float(pred[score5 == k].mean()), 4)
                       for k in sorted(set(score5.tolist())) if (score5 == k).any()}
    return res


def cross_set_auroc(model, clean_split, damaged_split, dev, base_dir=None):
    """Cross-set AUROC, DECOMPOSED into leaked / held-out / all.

    This decomposition is a headline result, not bookkeeping. Measured on this
    data the naive number is 0.901, which reads as a strong success. Split it
    apart and it evaporates:

        vs clean notes the model TRAINED on   0.976   <- memorisation
        vs held-out clean notes               0.677   <- still confounded
        within one collection (see above)     0.494   <- chance, the truth

    The control is that a model trained only on USD, which never saw a single
    Indian note, scores 0.518 on the same comparison. So the 0.901 is leakage
    plus provenance, and contains no damage signal at all.

    The leak exists because the clean INR crops do double duty as synthesis
    bases AND as the clean half of this comparison - exactly the overlap that
    02_split.py was written to forbid. `base_dir` lets us subtract it out.
    """
    cd, dd = CROPS / clean_split, CROPS / damaged_split
    if not cd.exists() or not dd.exists():
        return None
    cf, sc = score_dir(model, cd, dev)
    _, sd = score_dir(model, dd, dev)
    if len(sc) == 0 or len(sd) == 0:
        return None

    def au(mask):
        if mask.sum() < 5:
            return None
        s = np.r_[sc[mask], sd]
        y = np.r_[np.zeros(int(mask.sum())), np.ones(len(sd))]
        return float(roc_auc_score(y, s))

    allm = np.ones(len(sc), bool)
    out = {"auroc_all": au(allm), "n_clean": len(sc), "n_damaged": len(sd),
           "CAVEAT": "confounded by capture AND by base leakage; "
                     "never quote auroc_all on its own"}

    if base_dir is not None and Path(base_dir).exists():
        names = {p.name for p in Path(base_dir).glob("*.jpg")}
        seen = np.array([f.name in names for f in cf])
        out["auroc_seen_LEAKED"] = au(seen)
        out["auroc_unseen"] = au(~seen)
        out["n_seen"] = int(seen.sum())
        out["n_unseen"] = int((~seen).sum())
    return out


def fmt(v, w=7):
    return f"{v:.3f}".rjust(w) if isinstance(v, float) else "-".rjust(w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+",
                    default=["clean_usd_base", "clean_inr_base"])
    ap.add_argument("--labels", default=str(ROOT / "hand_labels.csv"))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    hand = read_hand_labels(a.labels)
    if not hand:
        print(f"no usable rows in {a.labels} - run 03c_crop_label.py first")
    for k, v in hand.items():
        print(f"hand labels: {k:24s} n={len(v)}")

    # which hand-labelled split is the real test set for each currency
    real_sets = [("INR", "damaged_inr_eval"), ("USD", "damaged_usd_eval")]

    matrix = {}
    for run in a.runs:
        w = RUNS / run / "best.pt"
        if not w.exists():
            print(f"[skip] no weights for {run}")
            continue
        model = load(run, dev)
        matrix[run] = {}
        print(f"\n=== model trained on synth({run}) ===")

        for cur, split in real_sets:
            items = hand.get(split, [])
            r = within_set(model, items, dev, split)
            if r is None:
                print(f"  real {cur}: fewer than 20 hand labels, skipped")
                continue
            matrix[run][cur] = r
            line = (f"  real {cur}:  Spearman rho {r['spearman']:+.3f} "
                    f"(n={r['n']}, p={r['p']:.2g})")
            if "auroc_within" in r:
                line += (f"   within-set AUROC {r['auroc_within']:.3f}"
                         f" [{r['n_low']} good vs {r['n_high']} bad]")
            print(line)
            print(f"     mean prediction by hand score: {r['by_score']}")

        x = cross_set_auroc(model, "clean_inr_base", "damaged_inr_eval", dev,
                            base_dir=CROPS / "clean_inr_base_curated")
        if x:
            matrix[run]["cross_inr_CONFOUNDED"] = x
            parts = [f"all {x['auroc_all']:.3f}"]
            if x.get("auroc_seen_LEAKED") is not None:
                parts.append(f"trained-on {x['auroc_seen_LEAKED']:.3f} (LEAKED)")
            if x.get("auroc_unseen") is not None:
                parts.append(f"held-out {x['auroc_unseen']:.3f}")
            print(f"  [confounded] cross-set AUROC INR: " + "   ".join(parts))
            print("     ^ compare against the within-set number above. The gap "
                  "between them IS the finding.")

    (FIGS / "results_matrix.json").write_text(json.dumps(matrix, indent=1))

    print("\n" + "=" * 68)
    print("TRANSFER MATRIX - Spearman rho on real notes (primary metric)")
    print(f"{'trained on':<26s}{'real INR':>12s}{'real USD':>12s}")
    for run in matrix:
        i = matrix[run].get("INR", {}).get("spearman")
        u = matrix[run].get("USD", {}).get("spearman")
        print(f"{'synth ' + run:<26s}{fmt(i, 12)}{fmt(u, 12)}")
    print("""
Diagonal   in-currency: does synthetic damage transfer to real photos at all?
Off-diag   cross-currency: a model that never saw this note design still ranks
           its wear correctly => it learned damage physics, not a template.

Both numbers above are measured WITHIN one collection, so neither can be
explained by resolution or collector artefacts. State that in the report - it
is the reason to believe the result.""")
    print(f"\nwritten -> {FIGS / 'results_matrix.json'}")


if __name__ == "__main__":
    main()
