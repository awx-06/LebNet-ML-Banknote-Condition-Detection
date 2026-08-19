"""Central configuration. Edit the paths at the top, nothing else needs changing."""
from pathlib import Path

# ---------------------------------------------------------------- EDIT THESE
RAW = {
    "damaged_inr": "data/Spoilt Indian Banknotes",       # Meshram damaged INR  -> TEST ONLY
    "clean_inr":   "data/currency",     # Mendeley/Kaggle INR  -> synth base + eval
    "clean_usd":   "data/USA currency",    # Kaggle USD           -> synth base
    "damaged_usd": "data/damaged_usd", # your own photos      -> TEST ONLY (optional)
}
# ---------------------------------------------------------------------------

ROOT = Path(__file__).parent
CROPS = ROOT / "crops"
SYNTH = ROOT / "synth"
RUNS = ROOT / "runs"
FIGS = ROOT / "figs"
for d in (CROPS, SYNTH, RUNS, FIGS):
    d.mkdir(exist_ok=True)

NOTE_W, NOTE_H = 512, 256      # canonical rectified note size
TRAIN_W, TRAIN_H = 384, 192    # model input

# how many real images to crop per split (test sets don't need to be huge)
MAX_TEST_IMAGES = 1200
MAX_BASE_IMAGES = 600          # clean notes used as synthesis bases

N_SYNTH_TRAIN = 6000
CLEAN_FRACTION = 0.12          # share of synthetic set with severity == 0

SEED = 1337
SPLIT_MANIFEST = ROOT / "split_manifest.json"

# ---- capture normalisation -------------------------------------------------
# The damaged INR set is uniformly 1280x768; the clean INR set runs up to
# 4160x2340. Those two sets are separable on RESIZE HISTORY ALONE, without ever
# looking at damage. After rectifying to NOTE_W x NOTE_H we push every crop
# through the same lossy bottleneck (downsample -> upsample -> fixed-quality
# JPEG) so that a 4160px source and a 1280px source arrive at the model having
# survived the same information loss. This does NOT remove the confound, it
# only narrows it. Measure what is left with 03b_confound_probe.py and REPORT
# the number.
NORMALISE_CAPTURE = True
NORM_BOTTLENECK = (256, 128)   # everything is squeezed through this, then back up
NORM_JPEG_Q = 80               # single fixed quality for every crop

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
