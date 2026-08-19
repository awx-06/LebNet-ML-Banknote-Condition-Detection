# Synthetic-to-Real Transfer for Banknote Condition Assessment

**A negative result, and an accounting of why the obvious evaluation would have reported success.**

LebNet Tech Fellows final project (Option 2: AI for Lebanon) · Abdullah Alqebly

---

## 1. Motivation and question

In dollarized Lebanon, visibly worn US banknotes are routinely refused or accepted only at a
discount. Whether a merchant *accepts* a note is a social equilibrium, not a property of the
paper, and it is explicitly out of scope here. The tractable question underneath it is physical:
**can a model estimate how damaged a banknote is?**

No public dataset maps banknote images to a condition score. Rather than collect one, this
project asks whether the labels can be manufactured: apply procedurally generated wear of known
severity to clean notes, train a regressor entirely on that synthetic data, and measure zero-shot
transfer to real photographs. If it works, the recipe extends to any currency using only the
clean scans central banks publish for free — no labelled damage data, ever.

The intended contribution was a 2×2 transfer matrix over two currencies. The diagonal asks
whether synthetic→real transfer works at all; the off-diagonal asks whether the model learned
*damage physics* (which should transfer across currencies) or *a note template* (which should
not).

**The answer is that it does not transfer, in either direction.** The remainder of this report
is that measurement and, more usefully, an account of how nearly it produced a false positive.

## 2. Method

**Damage synthesis.** Five operators — crease, soil, tear, stain, fade — applied in physical
order (structural, then surface contamination, then ink wear). A target severity `S ∈ [0,1]` is
sampled, allocated across operators by a Dirichlet draw, and peak-normalised so that
`max(local) == S` exactly. The label therefore means *"the worst single damage type on this note
is at level S"* — the definition Spearman ρ is implicitly tested against. Verified: 0 / 6000
records violate this invariant.

Creases are modelled as three simultaneous effects, because any one alone is unconvincing:
geometric displacement (paper is bent, so print shifts), antisymmetric photometric shading (a
ridge, not a stripe), and a fiber-break line. A camera layer (perspective, directional
illumination, white balance, blur, sensor noise, JPEG) is applied **independently of severity**
by construction, so capture conditions can never become a damage cue.

**Model.** ImageNet-pretrained ResNet18, sigmoid head, MSE, Adam 1e-4, cosine schedule, 10
epochs. We deliberately did not optimise the architecture: the object of study is the transfer
gap, and a tuned backbone moves the numbers a point or two while costing the experiments that
actually answer the question.

**Data.** Synthesis bases: 600 pre-cropped US notes (Kaggle) and 107 curated Indian notes.
Real test set: 220 hand-cropped, hand-scored notes from the Meshram *Spoilt Indian Banknotes*
collection (1–5 severity, mapped to `(score−1)/4`). 6000 synthetic images per model, 12% clean.

**Evaluation.** Primary metric is Spearman ρ between predicted and human severity, computed
**entirely within the Meshram collection**. Section 4 explains why that restriction is the single
most important design decision in the project.

## 3. Results

The models learn the synthetic task well. On held-out synthetic data the USD model reaches
**ρ = 0.907**, R² = 0.825, with strictly monotonic mean prediction across severity bins. Whatever
fails later, it is not optimisation.

Zero-shot transfer to real photographs fails completely:

| Trained on | → real INR, Spearman ρ | p | within-set AUROC |
|---|---|---|---|
| synthetic USD (cross-currency) | **−0.046** | 0.50 | 0.406 |
| synthetic INR (in-currency) | **+0.063** | 0.35 | 0.494 |

Neither is distinguishable from zero. Critically, the **in-currency** cell fails too, so this is
not a story about currency-specific templates — procedural damage synthesis of this kind does not
cross the synthetic-to-real gap at all.

![Transfer](figs/fig1_transfer.png)

**The failure is not the data.** Generic ImageNet features plus ridge regression, fitted directly
on the same 220 real crops under 5-fold cross-validation, reach **ρ = 0.582** (panel C). The
severity signal is present and learnable in these images. The synthetically-trained model simply
cannot see it. Without this control the result would be indistinguishable from bad crops, bad
labels, or a bug.

Qualitatively, the synth-trained models output approximately their training prior (≈0.35) for
every real note regardless of condition — the signature of an out-of-distribution input, not of a
miscalibrated one.

We also tested whether the gap is merely one of capture conditions. A second USD model trained
with aggressive framing, geometry and colour augmentation (random resized crop, ±12° rotation,
colour jitter, blur) — chosen to attack the flat-scan-versus-phone-photo difference directly —
transferred no better: **ρ = −0.063**. The gap is not a photometric one that augmentation can
close.

## 4. The finding that matters: how this nearly became a false positive

The original design made cross-set AUROC — real clean notes vs real damaged notes — the primary
metric. Run that on the INR model and it returns **0.901**, which reads as a clear success and
would have been reported as one.

It decomposes as follows:

![AUROC decomposition](figs/fig2_auroc_decomposition.png)

| Evaluation | AUROC | What it actually measures |
|---|---|---|
| vs clean notes the model **trained on** | 0.976 | memorisation — leakage |
| vs **held-out** clean notes | 0.677 | dataset provenance |
| **within** one collection | **0.494** | damage — i.e. chance |

Two independent controls confirm the reading. First, a model trained only on USD, which never
saw a single Indian note, scores 0.572 / 0.358 / 0.406 on the same three splits — it cannot
memorise what it never saw. Second, a **confound probe** trained on source-file metadata *alone*
(width, height, file size, bytes-per-pixel — quantities damage cannot possibly influence)
separates the clean and damaged INR sets at **AUROC 1.000**; image height by itself gives 0.981.
The damaged set is uniformly 1280×768, the clean set runs to 4160×2340.

So the apparent 0.901 is leakage plus provenance, containing no damage signal whatsoever. The
only defence is to evaluate inside a single collection, where there is no capture difference left
to exploit. That is why the headline metric moved, and it is the most transferable lesson here:
**in synthetic-to-real work, a cross-set metric can be satisfied entirely by knowing which folder
an image came from.**

## 5. Limitations

- **The confound is real and quantified.** Probe A = 1.000. Capture normalisation (a common lossy
  bottleneck applied to every crop) narrows it; only within-collection evaluation removes it from
  the headline number.
- **Automatic segmentation was abandoned, and the reason is itself a bias risk.** Otsu returned
  the *whole frame* for the median clean-INR image (`area_frac` 0.99) while reporting "100% ok".
  Two hand-tuned replacements plateaued at 50–70%, and their failures correlated with damage — a
  note crumpled into a ball has no straight edges — which would have silently biased the test set
  toward *less* damaged notes. Crops are therefore human-confirmed; the detector's proposal was
  accepted unchanged on only **49/220 (22%)** of damaged notes.
- **`data/currency` is not a clean set.** It is a denomination-recognition dataset of mixed
  condition. Bases are the 107 notes a human scored 1–2 out of 143 reviewed; a base note that is
  already worn makes its own `S=0.0` label false.
- **Labels are single-annotator** with no measured inter-rater agreement, and were assigned
  *relative to a set in which every note is damaged* — so "1" means least destroyed, not
  pristine. ρ is against one person's ordering.
- **The planned ablation is not reportable.** Leave-one-out over the five operators measures each
  operator's contribution *to transfer*; with transfer at zero, the differences are noise about
  zero. Five ablation models were trained before this became clear.
- **Two currencies is evidence, not proof** — INR and USD are both cotton substrate. Polymer notes
  (AUD, CAD, GBP) do not soften or fuzz; they crease permanently and delaminate, so the recipe
  likely fails differently there.
- **No acceptance data.** Merchant acceptance remains untested and is a social question.

## 6. Reflection

Three things went wrong in instructive ways.

The first confound probe measured the wrong thing. It computed sharpness and high-frequency
energy on full-resolution images — but a torn, creased note genuinely *has* more high-frequency
energy, so the probe conflated the artifact it was hunting with the signal it was meant to
protect. It reported that normalisation made things worse (0.895 → 0.971). Rewriting it to use
only features damage cannot produce is what made the 1.000 interpretable.

The second is that a pipeline can report success while failing completely. Segmentation wrote
359/359 "ok" files that were photographs of desks and hands. The status field was true and
meaningless. Looking at the images was the only thing that caught it.

The third is that the leakage in Section 4 was introduced *by a simplification I made mid-project*
— reusing the clean crops as both synthesis bases and the clean half of the evaluation, which is
exactly the overlap the original disjoint-split guard existed to forbid. It was caught only
because the decomposition was run at all.

If continuing: the honest next step is not a better regressor but a better *generator*. The real
notes are three-dimensionally crumpled, with self-shadowing and genuine fiber disruption; the
synthetic ones are flat scans with a displacement field and an fbm grime layer. Closing that gap —
or measuring transfer against a small amount of real supervision, where ρ = 0.582 says the ceiling
sits — is where the remaining signal is.

---

### Reproduction

```bash
python scripts/02_split.py
python scripts/03_segment.py --splits clean_usd_base clean_usd_eval_clean
python scripts/03b_confound_probe.py
python scripts/03c_crop_label.py damaged_inr_eval --limit 220
python scripts/03c_crop_label.py clean_inr_base   --limit 200
python scripts/03d_curate_base.py --split clean_inr_base --max-score 2
python scripts/05_generate.py --base clean_usd_base           && python scripts/06_train.py clean_usd_base
python scripts/05_generate.py --base clean_inr_base_curated   && python scripts/06_train.py clean_inr_base_curated
python scripts/07_eval.py --runs clean_usd_base clean_inr_base_curated
python scripts/09_figures.py
```
