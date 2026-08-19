"""Phase 5 - generate the synthetic training set.

Labels come free by construction: sample a target severity S, allocate it
randomly across operators, apply, label the result S. This is the entire
reason synthesis beats collection - CONTINUOUS labels at zero annotation
cost, where a human labeller would give you three noisy buckets.

`--disable OP` is the ablation hook: generates a set with one operator
switched off so 08_ablation.py can measure that operator's contribution.
"""
import sys, json, argparse
from pathlib import Path
from multiprocessing import Pool
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CROPS, SYNTH, N_SYNTH_TRAIN, CLEAN_FRACTION, SEED
from damage import damage_note, OPERATORS


def worker(job):
    idx, src, sev, enabled, out_dir, seed = job
    img = cv2.imread(str(src))
    if img is None:
        return None
    rng = np.random.default_rng(seed)
    bg = float(rng.uniform(0.08, 0.55))
    out, local = damage_note(img, sev, rng, enabled=enabled, bg_value=bg)
    name = f"{idx:06d}.jpg"
    cv2.imwrite(str(Path(out_dir) / name), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return {"file": name, "severity": round(float(sev), 4),
            "src": Path(src).name, **{f"sev_{k}": round(v, 4) for k, v in local.items()}}


def generate(base_split, tag, n, disable=None):
    enabled = [o for o in OPERATORS if o != disable] if disable else list(OPERATORS)
    out_dir = SYNTH / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    bases = sorted((CROPS / base_split).glob("*.jpg"))
    if not bases:
        raise SystemExit(f"no crops in {CROPS/base_split} - run 03_segment.py")

    rng = np.random.default_rng(SEED)
    n_clean = int(n * CLEAN_FRACTION)
    sevs = np.concatenate([np.zeros(n_clean), rng.uniform(0.05, 1.0, n - n_clean)])
    rng.shuffle(sevs)

    jobs = [(i, bases[int(rng.integers(len(bases)))], float(sevs[i]),
             enabled, str(out_dir), SEED + i * 7919) for i in range(n)]

    # capped, not Pool(). Every Windows worker re-imports OpenCV and commits a
    # large slab of virtual memory; the default worker count killed the
    # segmentation pass with "paging file is too small".
    with Pool(processes=6) as pool:
        recs = [r for r in pool.map(worker, jobs, chunksize=24) if r]

    (out_dir / "labels.json").write_text(json.dumps(
        {"enabled": enabled, "disabled": disable, "base_split": base_split,
         "n": len(recs), "records": recs}, indent=1))
    print(f"{tag:28s} {len(recs):6d} images   enabled={enabled}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="clean_inr_base")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--n", type=int, default=N_SYNTH_TRAIN)
    ap.add_argument("--disable", default=None, choices=OPERATORS)
    a = ap.parse_args()
    tag = a.tag or (f"{a.base}_no_{a.disable}" if a.disable else a.base)
    generate(a.base, tag, a.n, a.disable)
