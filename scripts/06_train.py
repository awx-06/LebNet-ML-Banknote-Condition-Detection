"""Phase 6 - train the severity regressor.

ResNet18 + sigmoid head + MSE. DO NOT TUNE THIS. The contribution is the
transfer measurement, not the architecture. A tuned ResNet50 moves your
numbers a point or two and costs six hours you need for the 2x2.

Write that choice into the report explicitly - "we deliberately did not
optimise the architecture, as the object of study is the transfer gap" -
which converts a shortcut into a stated methodological decision.
"""
import sys, json, argparse, time, os
from pathlib import Path

# Must be set before the CUDA allocator initialises. Lets the caching allocator
# grow a segment instead of demanding one contiguous block, which is what makes
# an 8 GB laptop card fail a 216 MB request while reporting 6 GB free.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SYNTH, RUNS, TRAIN_W, TRAIN_H, SEED


class SynthSet(Dataset):
    def __init__(self, tag, split="train", val_frac=0.1, train_aug=True, heavy=False):
        d = SYNTH / tag
        meta = json.loads((d / "labels.json").read_text())
        recs = meta["records"]
        rng = np.random.default_rng(SEED)
        idx = rng.permutation(len(recs))
        cut = int(len(recs) * (1 - val_frac))
        keep = idx[:cut] if split == "train" else idx[cut:]
        self.items = [(d / recs[i]["file"], recs[i]["severity"]) for i in keep]

        base = [T.Resize((TRAIN_H, TRAIN_W))]
        if train_aug and split == "train":
            if heavy:
                # The synthetic domain is flat, evenly-lit scans where the note
                # fills the frame. The real test crops are phone photos with
                # background bleeding in at the edges, partial notes, hard
                # shadows and wild white balance. This augmentation attacks
                # exactly those axes - framing, geometry, colour - so the model
                # is forced to key on damage rather than on capture conditions.
                aug = [T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                       T.RandomApply([T.RandomRotation(12)], p=0.6),
                       T.RandomResizedCrop((TRAIN_H, TRAIN_W), scale=(0.55, 1.0),
                                           ratio=(1.6, 2.4)),
                       T.ColorJitter(brightness=0.35, contrast=0.35,
                                     saturation=0.35, hue=0.05),
                       T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.3)]
            else:
                aug = [T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                       T.RandomApply([T.RandomRotation(4)], p=0.3)]
        else:
            aug = []
        self.tf = T.Compose(base + aug + [
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), torch.tensor([y], dtype=torch.float32)


def build():
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Sequential(nn.Linear(m.fc.in_features, 1), nn.Sigmoid())
    return m


def main(tag, epochs=10, bs=32, lr=1e-4, out=None, heavy=False):
    torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # On Windows every DataLoader worker is a fresh process that re-imports
    # torch, which is expensive in both time and committed memory - the same
    # pressure that killed the segmentation pass with "paging file is too
    # small". On CPU the main process also wants the cores for the actual
    # convolutions, so fewer loader workers is faster, not slower.
    # num_workers=0 ON PURPOSE. This machine has a small Windows pagefile, and
    # DataLoader workers pass collated batches through shared file mappings;
    # at any worker count > 0 that dies with
    #   RuntimeError: Couldn't open shared file mapping ... error code 1455
    # (ERROR_COMMITMENT_LIMIT) - the same commit-limit ceiling that killed the
    # segmentation pass at 20 processes. It costs almost nothing to load in the
    # main process here: the crops are 512x256 JPEGs, so a batch decodes in
    # ~150 ms against a GPU step of comparable length.
    nw = int(os.environ.get("BANKNOTE_WORKERS", "0"))
    pin = dev == "cuda"
    tr = DataLoader(SynthSet(tag, "train", heavy=heavy), bs, shuffle=True,
                    num_workers=nw, pin_memory=pin, persistent_workers=nw > 0)
    va = DataLoader(SynthSet(tag, "val", train_aug=False), bs,
                    num_workers=nw, persistent_workers=nw > 0)
    amp = dev == "cuda"
    gpu = torch.cuda.get_device_name(0) if amp else "-"
    print(f"device={dev} {gpu}  train={len(tr.dataset)}  val={len(va.dataset)}  "
          f"bs={bs}  workers={nw}  amp={amp}")

    model = build().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.MSELoss()
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    out = Path(out or RUNS / tag)
    out.mkdir(parents=True, exist_ok=True)
    history, best = [], 1e9

    for ep in range(epochs):
        model.train(); tl = n = 0; t0 = time.time()
        for x, y in tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                loss = lossf(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tl += loss.item() * len(x); n += len(x)
        sched.step()

        model.eval(); vl = vn = 0; maes = []
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=amp):
                    p = model(x)
                p = p.float()
                vl += lossf(p, y).item() * len(x); vn += len(x)
                maes.append((p - y).abs().mean().item())
        rec = {"epoch": ep, "train_mse": tl/n, "val_mse": vl/vn,
               "val_mae": float(np.mean(maes)), "sec": round(time.time()-t0, 1)}
        history.append(rec)
        print(f"ep{ep:02d}  train {rec['train_mse']:.4f}  val {rec['val_mse']:.4f} "
              f" mae {rec['val_mae']:.4f}  ({rec['sec']}s)")
        if rec["val_mse"] < best:
            best = rec["val_mse"]
            torch.save(model.state_dict(), out / "best.pt")

    (out / "history.json").write_text(json.dumps(history, indent=1))
    print(f"\nbest val MSE {best:.4f} -> {out/'best.pt'}")
    print("""SANITY: judge this run by val SPEARMAN on synthetic data, not MAE.
  MAE plateaus near 0.10 by construction and that is not a bug: the label is
  "the worst single damage type is at level S", and two notes sharing an S can
  look very different depending on which operator dominates. MSE with a sigmoid
  head also regresses to the mean at both ends. Expect Spearman > 0.85 and
  monotonic mean-prediction-per-bin; if RANKING is broken the bug is in the
  labels, and no amount of transfer analysis will survive it.""")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int,
                    default=96 if torch.cuda.is_available() else 32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--heavy-aug", action="store_true",
                    help="aggressive framing/colour/geometry augmentation, "
                         "aimed at closing the scan-to-phone-photo gap")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(a.tag, a.epochs, a.bs, a.lr, a.out, a.heavy_aug)
