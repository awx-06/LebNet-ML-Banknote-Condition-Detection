"""Phase 9 - the two report figures.

FIG 1  Does predicted severity track real severity? Three panels: the two
       synth-trained models, and an upper-bound control fitted directly on the
       real crops. The control is what turns "our model failed" into "the
       signal is present and synthesis cannot reach it".

FIG 2  The AUROC decomposition. The naive cross-set number looks like success;
       splitting it into leaked / held-out / within-collection shows where it
       comes from. A USD-trained model that never saw an Indian note is the
       control.
"""
import sys, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
import torchvision.transforms as T
from torchvision.models import resnet18, ResNet18_Weights
import torch.nn as nn
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CROPS, RUNS, FIGS, ROOT, TRAIN_W, TRAIN_H

# ---- palette (validated: see dataviz skill, all-pairs light mode) ----------
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#b8b7b0"
SURFACE = "#fcfcfb"

TF = T.Compose([T.Resize((TRAIN_H, TRAIN_W)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def build():
    m = resnet18(weights=None)
    m.fc = nn.Sequential(nn.Linear(m.fc.in_features, 1), nn.Sigmoid())
    return m


@torch.no_grad()
def score(model, files, dev="cuda"):
    out = []
    for i in range(0, len(files), 64):
        x = torch.stack([TF(Image.open(f).convert("RGB")) for f in files[i:i + 64]]).to(dev)
        out.extend(model(x).cpu().numpy().ravel().tolist())
    return np.array(out)


def load_rows(split):
    p = ROOT / "hand_labels.csv"
    return [r for r in csv.DictReader(p.open(newline="", encoding="utf-8"))
            if r["split"] == split and r["score"] and r["dst"] and Path(r["dst"]).exists()]


def upper_bound(files, y, dev="cuda"):
    """ImageNet features + ridge, 5-fold CV, fitted ON the real crops."""
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Identity()
    m = m.to(dev).eval()
    X = []
    with torch.no_grad():
        for i in range(0, len(files), 64):
            x = torch.stack([TF(Image.open(f).convert("RGB")) for f in files[i:i + 64]]).to(dev)
            X.append(m(x).cpu().numpy())
    X = np.vstack(X)
    pred = np.zeros(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        pred[te] = RidgeCV(alphas=np.logspace(-1, 4, 20)).fit(X[tr], y[tr]).predict(X[te])
    return pred


def panel(ax, s5, pred, title, sub, colour, rng):
    """Jittered strip per hand score + the bin mean. Raw scatter would overplot
    220 points into an unreadable blob; the bin-mean line is the thing the eye
    should follow - flat means no transfer."""
    for k in range(1, 6):
        v = pred[s5 == k]
        if not len(v):
            continue
        x = k + rng.uniform(-0.17, 0.17, len(v))
        ax.scatter(x, v, s=13, color=colour, alpha=0.42, linewidths=0, zorder=2)
    means = [pred[s5 == k].mean() if (s5 == k).any() else np.nan for k in range(1, 6)]
    ax.plot(range(1, 6), means, color=colour, lw=2.0, zorder=4,
            marker="o", ms=8, mfc=colour, mec=SURFACE, mew=2)
    ax.set_xlim(0.5, 5.5); ax.set_ylim(0, 1)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("human severity score", color=INK2, fontsize=9)
    ax.grid(axis="y", color=MUTED, lw=0.6, alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8.5)
    # title sits above the subtitle, which sits clear of the top gridline -
    # at pad=9 the subtitle collided with the "1.0" tick label
    ax.set_title(title, color=INK, fontsize=10.5, fontweight="bold", pad=24, loc="left")
    ax.text(0, 1.035, sub, transform=ax.transAxes, color=INK2, fontsize=8.8)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = load_rows("damaged_inr_eval")
    files = [Path(r["dst"]) for r in rows]
    s5 = np.array([int(r["score"]) for r in rows])
    y = (s5 - 1) / 4.0
    rng = np.random.default_rng(0)

    models = {}
    for tag in ("clean_usd_base", "clean_inr_base_curated"):
        w = RUNS / tag / "best.pt"
        if w.exists():
            m = build(); m.load_state_dict(torch.load(w, map_location=dev))
            models[tag] = score(m.to(dev).eval(), files, dev)

    ub = upper_bound(files, y, dev)

    # ---------------------------------------------------------------- FIG 1
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.5), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    specs = [
        ("clean_usd_base", BLUE, "A.  Trained on synthetic USD",
         "cross-currency transfer"),
        ("clean_inr_base_curated", ORANGE, "B.  Trained on synthetic INR",
         "in-currency transfer"),
    ]
    for ax, (tag, col, title, sub) in zip(axes, specs):
        if tag not in models:
            continue
        p = models[tag]
        rho = spearmanr(p, y).statistic
        panel(ax, s5, p, title, f"{sub}   —   ρ = {rho:+.3f}", col, rng)
    panel(axes[2], s5, ub, "C.  Upper bound (control)",
          f"fitted ON real crops, 5-fold CV   —   ρ = {spearmanr(ub, y).statistic:+.3f}",
          AQUA, rng)
    axes[0].set_ylabel("predicted severity", color=INK2, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.845])
    fig.suptitle("Synthetic-to-real transfer fails; the signal is nonetheless present",
                 color=INK, fontsize=12.5, fontweight="bold", x=0.008, ha="left", y=0.985)
    fig.text(0.008, 0.915,
             "Each point is one real Indian banknote (n=220). Flat line = prediction "
             "independent of true severity.",
             color=INK2, fontsize=9, ha="left")
    fig.savefig(FIGS / "fig1_transfer.png", dpi=200, facecolor=SURFACE)
    print(f"-> {FIGS/'fig1_transfer.png'}")

    # ---------------------------------------------------------------- FIG 2
    res = json.loads((FIGS / "results_matrix.json").read_text())

    def grab(run):
        x = res.get(run, {}).get("cross_inr_CONFOUNDED", {})
        w = res.get(run, {}).get("INR", {})
        return [x.get("auroc_seen_LEAKED"), x.get("auroc_unseen"), w.get("auroc_within")]

    inr, usd = grab("clean_inr_base_curated"), grab("clean_usd_base")
    labels = ["vs clean notes the\nmodel TRAINED on", "vs HELD-OUT\nclean notes",
              "WITHIN one\ncollection"]
    sublab = ["leakage", "still confounded", "the honest number"]

    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    fig.patch.set_facecolor(SURFACE)
    xs = np.arange(3); w = 0.36
    b1 = ax.bar(xs - w/2 - 0.01, inr, w, color=ORANGE, zorder=3,
                label="model trained on synthetic INR")
    b2 = ax.bar(xs + w/2 + 0.01, usd, w, color=BLUE, zorder=3,
                label="control: trained on USD only (never saw an Indian note)")
    for bars, vals in ((b1, inr), (b2, usd)):
        for b, v in zip(bars, vals):
            if v is None:
                continue
            ax.text(b.get_x() + b.get_width()/2, v + 0.018, f"{v:.3f}",
                    ha="center", color=INK, fontsize=9.5, fontweight="bold")
    ax.axhline(0.5, color=INK2, lw=1.4, ls=(0, (5, 4)), zorder=4)
    ax.set_xlim(-0.62, 2.78)          # explicit, so the label below cannot clip
    ax.text(2.74, 0.515, "chance", color=INK2, fontsize=9, ha="right")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, color=INK2, fontsize=9.5)
    for i, s in enumerate(sublab):
        ax.text(i, -0.145, s, ha="center", color=MUTED, fontsize=8.6,
                style="italic", transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 1.06)
    ax.set_ylabel("AUROC  (clean vs damaged)", color=INK2, fontsize=9.5)
    ax.grid(axis="y", color=MUTED, lw=0.6, alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.set_title("The same model looks excellent or useless depending on the split",
                 color=INK, fontsize=12.5, fontweight="bold", loc="left", pad=26)
    ax.text(0, 1.075, "Naive evaluation reports 0.90 and declares success. "
                      "Only the right-hand pair is free of leakage and provenance.",
            transform=ax.transAxes, color=INK2, fontsize=9)
    leg = ax.legend(frameon=False, fontsize=9, loc="upper right",
                    bbox_to_anchor=(1.0, 0.97))
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.tight_layout()
    fig.savefig(FIGS / "fig2_auroc_decomposition.png", dpi=200, facecolor=SURFACE)
    print(f"-> {FIGS/'fig2_auroc_decomposition.png'}")


if __name__ == "__main__":
    main()
