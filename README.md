# Synthetic-to-Real Transfer for Banknote Condition Assessment

Can a model learn to score how damaged a banknote is from **synthetic** wear alone,
and still work on **real photos**?

Short answer: no. The full write-up is in [`report_latex.pdf`](report_latex.pdf).

## Result

| Trained on | Spearman rho on real notes | p |
|---|---|---|
| synthetic USD (cross-currency) | -0.046 | 0.50 |
| synthetic INR (in-currency) | +0.063 | 0.35 |

Both are indistinguishable from zero. The in-currency row fails too, so this
isn't about currency-specific templates.

Two controls make that result readable:

**The signal is there.** ImageNet features plus ridge regression, fitted on the
same 220 real crops, reach rho = 0.582. The model just can't see it.

**A naive evaluation would have looked like a success.** Cross-set AUROC for the
INR model is 0.901. Split apart, it's 0.976 against notes the model trained on
(leakage), 0.677 against held-out clean notes (provenance), and 0.494 within a
single collection, which is chance.

That last decomposition is the main contribution.

## Setup

```bash
pip install torch torchvision opencv-python numpy scipy scikit-learn matplotlib pillow
```

### Data

The datasets aren't in this repo. Download them, put them under `data/`, and
point the four paths at the top of `config.py` at them.

| Key in `config.py` | Dataset | Used for |
|---|---|---|
| `damaged_inr` | Meshram, *Spoilt Indian Banknotes* | the real test set |
| `clean_inr` | Indian denomination-recognition set (mixed condition) | synthesis base, after curation |
| `clean_usd` | Kaggle US banknote set | synthesis base |
| `damaged_usd` | your own photos | optional second test set |

A GPU is optional. Training falls back to CPU, just slower.

## Reproducing the results

Each step uses the previous step's output, so run them in order. This is the
whole path from raw datasets to the numbers in the report.

```bash
python scripts/audit_datasets.py                                 # optional: look at figs/sheet_*.jpg
python scripts/build_splits.py                                   # disjoint split, guards against leakage
python scripts/segment_notes.py --splits clean_usd_base clean_usd_eval_clean
python scripts/measure_confound.py                               # how separable are the sets, ignoring damage?
python scripts/crop_and_label.py damaged_inr_eval --limit 220    # manual: crop and score by hand
python scripts/crop_and_label.py clean_inr_base   --limit 200    # manual
python scripts/realism_check.py                                  # optional: do the fakes look real?
python scripts/generate_synthetic.py --base clean_usd_base
python scripts/train_model.py clean_usd_base
python scripts/curate_bases.py --split clean_inr_base --max-score 2
python scripts/generate_synthetic.py --base clean_inr_base_curated
python scripts/train_model.py clean_inr_base_curated
python scripts/evaluate_model.py --runs clean_usd_base clean_inr_base_curated
python scripts/make_figures.py
```

The two steps marked *manual* need a person. `crop_and_label.py` shows each
photo with a proposed crop; you accept it with one keypress and score the note
1-5. That is 420 images and it is the bulk of the time. Everything else runs
unattended. The steps marked *optional* only produce things to look at, and
skipping them changes no reported number.

`hand_labels.csv` is committed, so the 420 scores behind the reported numbers
(220 damaged, 143 clean) are on record. You cannot reuse it directly though: the
crop paths in it are absolute paths from the machine it was made on, and
`crop_and_label.py` skips any image it already has a row for. To re-run the
manual steps, move that file aside first.

### What you should get

| Where | Value |
|---|---|
| `evaluate_model.py` output, and `figs/results_matrix.json` | rho = -0.046 (USD), +0.063 (INR) |
| `measure_confound.py` output, and `figs/confound_probe.json` | Probe A = 1.000 |
| `figs/fig1_transfer.png` | flat lines in panels A and B, a rising line in C |

Your exact numbers will differ, because severity scoring is a judgement call and
the labels will be yours. What should hold is the shape: both transfer values
sit at zero while the panel C control stays high.

`run_ablation.py` also exists but isn't reportable here. It measures what each
damage operator contributes *to transfer*, and with transfer at zero the numbers
are just noise.

## Layout

| Path | What it is |
|---|---|
| `config.py` | dataset paths and all constants |
| `damage/` | the five damage operators plus the camera simulation |
| `note_detector.py` | proposes a crop for a human to confirm |
| `capture_norm.py` | pushes every crop through one lossy bottleneck |
| `scripts/` | the pipeline, in the order above |

## Three things that are easy to get wrong

**Leakage.** The clean sets do double duty: synthesis base *and* the clean half
of the evaluation. `build_splits.py` keeps them disjoint. Run it first.

**The camera layer matters more than the damage layer.** Real test images are
phone photos in dim, cluttered rooms. The synthesis base is flat-lit scans. Skip
the perspective warp, lighting and JPEG artifacts, and the model happily learns
"even lighting = clean note" instead of learning damage.

**Resolution gives the answer away.** The damaged set is uniformly 1280x768; the
clean set runs to 4160x2340. A classifier can separate them from file metadata
alone, without ever looking at a crease, which is why the headline metric is
measured *within* one collection. `measure_confound.py` puts a number on it.

## Damage operators

| Operator | What it does | Expected to transfer? |
|---|---|---|
| `crease` | geometry, shading and fiber-break together | hardest to fake, most common in reality |
| `soil` | low-frequency grime, worst at edges and folds | cheap realism |
| `tear` | tears from the edge inward, missing corners | localised and high contrast, probably |
| `stain` | liquid blobs and pen strokes | easy to spot, may matter less than expected |
| `fade` | desaturation, contrast loss, softening | no local cue, probably the hardest |

The last column is a prediction, not a result.

## Labels

Severity `S` runs 0 to 1 and means: *the worst single damage type on this note is
at level S.* Hand labels use a 1-5 scale (1 pristine, 5 torn through), mapped to
`(score - 1) / 4` so they line up with the synthetic labels.

## Data

The datasets, generated images, crops and model weights are all gitignored. They
are reproducible from the scripts above, apart from `hand_labels.csv` and
`split_manifest.json`, which are kept because they aren't.
