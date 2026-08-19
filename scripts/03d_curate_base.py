"""Phase 1d - build a synthesis base from the notes a human judged clean.

WHY THIS EXISTS
---------------
`data/currency` is not a clean set. It is an Indian denomination-recognition
dataset of mixed condition: soiled 10s with pen marks and faded 20s sit
alongside crisp 100s. That matters because synthesis paints damage of KNOWN
severity onto a base and labels the result with that severity. If the base note
is already worn, then an image labelled S=0.0 in fact shows real damage, and
every label above it is offset by an unknown amount. The regression target
decouples from what is actually on screen.

There is no automatic test for "is this note clean" that is not just the damage
model we are trying to validate, so the filter is the human score from
03c_crop_label.py. Notes scored 1-2 become bases; everything else is dropped.

Report the surviving count. Going from 200 reviewed to ~107 usable is part of
the method, not an embarrassment - it is why the S=0.0 label means something.
"""
import sys, csv, shutil, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CROPS, ROOT


def main(split, max_score, suffix):
    labels = ROOT / "hand_labels.csv"
    if not labels.exists():
        raise SystemExit(f"no {labels} - run 03c_crop_label.py first")

    rows = [r for r in csv.DictReader(labels.open(newline="", encoding="utf-8"))
            if r["split"] == split and r["score"] and r["dst"]]
    if not rows:
        raise SystemExit(f"no scored rows for split '{split}' in {labels}")

    keep = [r for r in rows if int(r["score"]) <= max_score]
    out = CROPS / f"{split}{suffix}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    n = 0
    for r in keep:
        src = Path(r["dst"])
        if src.exists():
            shutil.copy2(src, out / src.name)
            n += 1

    hist = {}
    for r in rows:
        hist[int(r["score"])] = hist.get(int(r["score"]), 0) + 1
    print(f"{split}: reviewed {len(rows)}   score histogram "
          + "  ".join(f"{k}:{hist.get(k,0)}" for k in range(1, 6)))
    print(f"kept score <= {max_score}  ->  {n} synthesis bases in {out}")
    if n < 50:
        print("WARNING: fewer than 50 bases. Synthesis will repeat each note "
              "many times and the model may memorise note identity.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="clean_inr_base")
    ap.add_argument("--max-score", type=int, default=2,
                    help="1 = pristine only, 2 = also light wear (default)")
    ap.add_argument("--suffix", default="_curated")
    a = ap.parse_args()
    main(a.split, a.max_score, a.suffix)
