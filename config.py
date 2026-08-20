from pathlib import Path

RAW = {
    "damaged_inr": "data/Spoilt Indian Banknotes",
    "clean_inr":   "data/currency",
    "clean_usd":   "data/USA currency",
    "damaged_usd": "data/damaged_usd",
}

ROOT = Path(__file__).parent
CROPS = ROOT / "crops"
SYNTH = ROOT / "synth"
RUNS = ROOT / "runs"
FIGS = ROOT / "figs"
for d in (CROPS, SYNTH, RUNS, FIGS):
    d.mkdir(exist_ok=True)

NOTE_W, NOTE_H = 512, 256
TRAIN_W, TRAIN_H = 384, 192

MAX_TEST_IMAGES = 1200
MAX_BASE_IMAGES = 600

N_SYNTH_TRAIN = 6000
CLEAN_FRACTION = 0.12

SEED = 1337
SPLIT_MANIFEST = ROOT / "split_manifest.json"

NORMALISE_CAPTURE = True
NORM_BOTTLENECK = (256, 128)
NORM_JPEG_Q = 80

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
