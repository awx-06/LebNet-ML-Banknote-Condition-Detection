# Synthetic-to-Real Transfer for Banknote Condition Assessment

Train a damage-severity regressor entirely on **procedurally generated** wear,
then measure how well it transfers to **real photographs** it has never seen.

**Result: it does not transfer.** See [`REPORT.md`](REPORT.md).

| Trained on | → real INR (Spearman ρ) | p |
|---|---|---|
| synthetic USD (cross-currency) | −0.046 | 0.50 |
| synthetic INR (in-currency) | +0.063 | 0.35 |

The in-currency cell fails too, so this is not about currency-specific
templates. Two controls make the null result interpretable rather than merely
disappointing:

- **The signal is present.** ImageNet features + ridge, fitted on the same real
  crops (5-fold CV), reach ρ = **0.582**. The model can't see what is there.
- **The obvious evaluation would have claimed success.** Cross-set AUROC for the
  INR model is **0.901**. Decomposed: 0.976 against notes it trained on
  (leakage), 0.677 against held-out clean notes (provenance), **0.494 within one
  collection** — chance. A confound probe on file metadata alone separates the
  two INR sets at AUROC **1.000**; image height by itself gives 0.981.

That decomposition is the real contribution.

---

## Setup

```bash
pip install torch torchvision opencv-python numpy scipy scikit-learn matplotlib pillow
```

Edit the four paths at the top of `config.py`.

## Run order

```bash
python scripts/01_inventory.py                              # audit — LOOK at figs/sheet_*.jpg
python scripts/02_split.py                                  # disjoint manifest (leakage guard)
python scripts/03_segment.py --splits clean_usd_base clean_usd_eval_clean
python scripts/03b_confound_probe.py                        # measure the confound, then report it
python scripts/03c_crop_label.py damaged_inr_eval --limit 220   # crop + label in one pass
python scripts/03c_crop_label.py clean_inr_base   --limit 200
python scripts/04_gate.py                                   # ⚠️ GO/NO-GO — look before continuing
python scripts/05_generate.py --base clean_usd_base
python scripts/06_train.py clean_usd_base
python scripts/03d_curate_base.py --split clean_inr_base --max-score 2
python scripts/05_generate.py --base clean_inr_base_curated
python scripts/06_train.py clean_inr_base_curated
python scripts/07_eval.py --runs clean_usd_base clean_inr_base_curated
python scripts/09_figures.py                                # the two report figures
```

`08_ablation.py` is **not reportable on this data.** Leave-one-out measures each
operator's contribution *to transfer*; with transfer at zero the differences are
noise about zero. It is left in the repo because it runs, not because its output
means anything here.

### Why 03 splits into three scripts

`03_segment.py` is **only** for sources that are already tight crops of the note
(the Kaggle USD set: 1774/1774, 0% failure). Otsu cannot isolate a banknote from
a photo that also contains hands, a desk and a laptop — measured on the clean INR
set it returned the *whole frame* for the median image (`area_frac` 0.99) while
reporting "100% ok".

Two hand-tuned replacements plateaued at 50–70%, and their failures were
**correlated with damage**: a note crumpled into a ball has no straight edges and
no 2:1 aspect, so the most damaged notes were exactly the ones being dropped.
That biases the test set toward less-damaged examples — the confound this project
exists to measure. So `03c_crop_label.py` has the detector *propose* a quad and a
human accept it with one keypress. It costs almost nothing, because we only need
as many cropped damaged notes as we were going to hand-label anyway (~200, not
5,125).

---

## Three things that are easy to get wrong

**1. Leakage.** The clean sets do double duty — synthesis base *and* the clean
half of the AUROC eval. `02_split.py` enforces a disjoint split and asserts no
file appears twice. Run it before generating anything.

**2. The camera layer matters more than the damage layer.** Real test images are
phone photos in dark, cluttered rooms; your synthesis base is flat-lit scans.
Skip the perspective warp, lighting gradients and JPEG artifacts and the model
learns "even lighting = clean note" — a capture artifact that scores beautifully
and means nothing. Camera simulation is applied independently of severity by
design, so lighting can never become a damage cue.

**3. The gate is real.** `04_gate.py` renders synthetic creases beside real
damaged notes, shuffled. If you can tell which is which, transfer will not work.
Switch to a paper reproduction while you still have time.

---

## Metrics — and why the primary one changed

**Primary: Spearman ρ**, predicted severity vs hand severity, measured *entirely
within* the Meshram damaged set.
**Secondary: within-set AUROC**, hand-score 4–5 as positives against 1–2 as
negatives — same images, same camera, same resolution.

The original design made cross-set AUROC (real clean vs real damaged) primary.
On this data that is not trustworthy, and `03b_confound_probe.py` puts a number
on it: damaged INR is uniformly 1280×768 while clean INR runs to 4160×2340, so
the two sets are separable **from file metadata alone**, never looking at a
crease. Probe A uses only features damage cannot influence — width, height,
file size, bytes-per-pixel — so anything above 0.5 there is pure artifact.

Evaluating inside one collection removes the problem rather than mitigating it:
the Meshram set spans one soft fold through torn-clean-in-half on its own, and
there is no capture difference left inside it to exploit. Cross-set AUROC is
still printed, but never quoted without the Probe A value beside it.

## Label semantics

Severity `S ∈ [0,1]` means **the worst single damage type on this note is at
level S**. Operators are allocated via a Dirichlet draw normalised so the
dominant one equals `S` exactly. State this definition in the report — it is
what your Spearman correlation is implicitly tested against.

Hand labels use 1–5 (`1` pristine … `5` torn through), mapped to `(score−1)/4`.

## Damage operators

| Operator | Character | Transfer expectation |
|---|---|---|
| `crease` | geometric + photometric + fiber-break, three components | hardest to fake, most common in reality |
| `soil`   | low-frequency grime, edge/centre-fold weighted | cheap realism |
| `tear`   | edge-originating, missing corners | localised, high contrast → likely transfers |
| `stain`  | liquid blobs + pen strokes | easiest to detect, may contribute less than expected |
| `fade`   | desaturation, contrast loss, edge softening | no localised cue → likely *hardest* to transfer |

That last column is a prediction, not a result. The ablation tests it.

## What to disclaim in the report

- **The resolution confound, with the measured Probe A number.** Clean and
  damaged INR were collected by different people at different resolutions.
  Capture normalisation narrows this; evaluating within a single set is what
  actually removes it from the headline metric. Say both.
- **`data/currency` is not a clean set.** It is a denomination-recognition
  dataset of mixed condition — soiled ₹10s with pen marks and faded ₹20s
  alongside crisp ₹100s. The synthesis base is the hand-curated subset scored
  1–2, not the folder as shipped. A base note that is already worn makes its
  `S=0.0` label a lie, so this had to be filtered by eye.
- **Automatic segmentation was abandoned for the INR scenes, and why.** Otsu
  returned the whole frame for the median clean-INR image while reporting
  success; the replacements failed in a damage-correlated way. Crops are
  human-confirmed. Report the fraction where the detector's proposal was
  accepted unchanged (`03c` prints it) — that is the honest automation rate.
- The hand labels are single-annotator with no measured inter-rater agreement,
  so Spearman ρ is against *one* person's ordering of severity.
- Two currencies is evidence, not proof — INR and USD are both cotton-substrate.
  Polymer notes (AUD, CAD, GBP) do not soften or fuzz; they crease permanently
  and delaminate. The recipe likely does not transfer there.
- No acceptance data. Whether a merchant *accepts* a note is a social
  equilibrium, not a physical property. That remains untested future work.
