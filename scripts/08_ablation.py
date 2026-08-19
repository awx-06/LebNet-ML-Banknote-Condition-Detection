"""Phase 8 - leave-one-out ablation. THIS IS YOUR NOVEL FINDING.

Everything upstream establishes THAT synthetic transfer works. This tells
you WHAT MAKES it work, and nobody has published that for banknotes.

Train five extra models, each missing one damage operator. The AUROC drop
when operator X is removed is X's contribution to transfer.

Expect: localised high-contrast damage (tears, ink) is easy for a CNN and
probably transfers well. Diffuse low-frequency damage (fading, soiling) is
harder. If fading contributes ~nothing, that is a real result - synthetic
fading does not resemble real fading, and here is the evidence.
"""
import sys, json, subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import FIGS, RUNS, SYNTH
from damage import OPERATORS

HERE = Path(__file__).parent


def sh(cmd):
    print(f"  $ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main(BASE, N, EPOCHS, CURRENCY):
    for op in OPERATORS:
        tag = f"{BASE}_no_{op}"
        if not (SYNTH / tag / "labels.json").exists():
            sh([sys.executable, str(HERE/"05_generate.py"),
                "--base", BASE, "--disable", op, "--n", str(N)])
        if not (RUNS / tag / "best.pt").exists():
            sh([sys.executable, str(HERE/"06_train.py"), tag, "--epochs", str(EPOCHS)])

    runs = [BASE] + [f"{BASE}_no_{op}" for op in OPERATORS]
    sh([sys.executable, str(HERE/"07_eval.py"), "--runs", *runs])

    m = json.loads((FIGS/"results_matrix.json").read_text())
    # Spearman, not AUROC: the ablation asks which operators let the model rank
    # real wear by DEGREE, and 07_eval.py no longer treats cross-set AUROC as
    # trustworthy on this data (see the confound note there).
    full = m.get(BASE, {}).get(CURRENCY, {}).get("spearman")
    if full is None:
        raise SystemExit(f"no baseline Spearman for {BASE}/{CURRENCY} - "
                         f"run 06_train.py and 07_eval.py on the full set first")

    print(f"\n=== ABLATION (baseline Spearman {full:+.3f} on real {CURRENCY}) ===")
    drops = []
    for op in OPERATORS:
        r = m.get(f"{BASE}_no_{op}", {}).get(CURRENCY)
        if not r:
            print(f"  without {op:8s}  (no result)")
            continue
        d = full - r["spearman"]
        drops.append((op, r["spearman"], d))
        print(f"  without {op:8s}  rho {r['spearman']:+.3f}   drop {d:+.3f}")

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        drops.sort(key=lambda t: -t[2])
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar([d[0] for d in drops], [d[2] for d in drops], color="#3b6ea5")
        ax.axhline(0, color="k", lw=.8)
        ax.set_ylabel("Spearman drop when removed")
        ax.set_title("Contribution of each damage operator to synth->real transfer")
        fig.tight_layout(); fig.savefig(FIGS/"ablation.png", dpi=160)
        print(f"\n-> {FIGS/'ablation.png'}  (put this in the video)")
    except Exception as e:
        print(f"(plot skipped: {e})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="clean_usd_base")
    ap.add_argument("--currency", default="INR",
                    help="which real test set to measure the drop on")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    main(a.base, a.n, a.epochs, a.currency)
