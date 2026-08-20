import sys, random
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CROPS, FIGS, SEED
from damage import damage_note

N = 12


def main(base_split="clean_usd_base", real_split="damaged_inr_eval"):
    rng = np.random.default_rng(SEED)
    base = sorted((CROPS / base_split).glob("*.jpg"))
    real = sorted((CROPS / real_split).glob("*.jpg"))
    if not base:
        raise SystemExit(f"no crops in {CROPS/base_split} - run segment_notes.py "
                         f"(USD) or crop_and_label.py (INR) first")
    if not real:
        raise SystemExit(f"no crops in {CROPS/real_split} - run "
                         f"crop_and_label.py {real_split} first")

    py = random.Random(SEED)
    synth = []
    for p in py.sample(base, min(N, len(base))):
        im = cv2.imread(str(p))
        s = rng.uniform(0.45, 0.95)
        out, _ = damage_note(im, s, rng, bg_value=float(rng.uniform(0.08, 0.55)))
        synth.append((out, "SYNTH"))

    reals = [(cv2.imread(str(p)), "REAL") for p in py.sample(real, min(N, len(real)))]

    cards = synth + reals
    py.shuffle(cards)

    cols = 6
    rows = (len(cards) + cols - 1) // cols
    h, w = cards[0][0].shape[:2]
    tw, th = w // 2, h // 2
    sheet = np.full((rows * th, cols * tw, 3), 255, np.uint8)
    key = []
    for i, (im, lab) in enumerate(cards):
        r, c = divmod(i, cols)
        sheet[r*th:(r+1)*th, c*tw:(c+1)*tw] = cv2.resize(im, (tw, th))
        cv2.putText(sheet, str(i), (c*tw + 6, r*th + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        key.append((i, lab))

    out = FIGS / "synth_vs_real.jpg"
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"-> {out}\n")
    print("Write down which tiles look synthetic before revealing the key.")
    print("Better still, show it to someone who does not know the task.\n")
    input("press enter to reveal the answer key...")
    print(" ".join(f"{i}:{l}" for i, l in key))
    print("\nIf the two are indistinguishable, continue. If the synthetic ones")
    print("are obvious, transfer will not work and the approach needs changing.")


if __name__ == "__main__":
    main(*sys.argv[1:])
