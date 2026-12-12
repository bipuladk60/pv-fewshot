# Few-shot detection of defective solar cells in electroluminescence images

> Pilot project (Dec 2026). Every number below was produced by the code in this repo; the raw tables are in `results/metrics/`.

## Problem

Electroluminescence (EL) imaging shows cracks and other defects in photovoltaic (PV) cells that are invisible to the eye. Labelling defective cells takes experts, so labelled defect examples are scarce. This project asks:

**When only a few labelled defective cells are available (K = 5, 10, 20), how well can a neural network separate defective from functional cells, and how does this compare with training on all labels and with a non-neural baseline?**

## Data

- **ELPV dataset**: 2,624 grayscale solar-cell images (300×300 px) taken from 44 PV modules, each with an expert defect probability (0, 1/3, 2/3, 1) and a cell type (mono or poly).
- Source: https://github.com/zae-bayern/elpv-dataset (images under CC BY-NC-SA 4.0).
- Not included in this repo. See "How to run" for the download step.
- Label rule used here: defective if probability ≥ 0.5.

Citations:
- Buerhop-Lutz, C. et al. "A Benchmark for Visual Identification of Defective Solar Cells in Electroluminescence Imagery." EU PVSEC, 2018. doi:10.4229/35thEUPVSEC20182018-5CV.3.15
- Deitsch, S. et al. "Automatic classification of defective photovoltaic module cells in electroluminescence images." Solar Energy 185 (2019): 455–468. doi:10.1016/j.solener.2019.02.067
- Deitsch, S. et al. "Segmentation of photovoltaic module cells in uncalibrated electroluminescence images." Machine Vision and Applications 32(4), 2021. doi:10.1007/s00138-021-01191-9

## Method

### Data split (`src/data.py`, `splits/`)

ELPV has no module IDs, but files are stored module by module: the cell type changes only in runs of 60, 300, 180, 360, 714, 530, 72, 180, 48 and 180 cells. Cells of one module share wafer type, lighting and camera set-up, so letting one module's cells land in both train and test would inflate test scores (data leakage).

- The file order is cut into **blocks of about one module** (60 cells; never crossing a mono/poly boundary; leftovers under 30 cells merge into the previous block). This gives **44 blocks, the same number of modules the dataset authors report**.
- Blocks are dealt into **5 folds** with scikit-learn's `StratifiedGroupKFold` (group = block, strata = defective × cell type). Out of 1,000 random fold assignments the most balanced one is kept (seed 5; the choice uses only labels and cell types, never model results). Fold defect rates range from 0.288 to 0.346 (overall 0.313), mono shares from 0.375 to 0.465 (overall 0.409).
- For test fold *k*: fold *k* = test, fold *k*+1 = validation, the other three = train (≈60/20/20). All reported block-split results rotate *k* over 0–4 (5-fold cross-validation).
- A cell-level **random split** (stratified by label and type) is kept only to measure how much leakage would inflate the scores.

### Evaluation (`src/metrics.py`, `src/evaluation.py`)

- Main metric: **ROC AUC** (how well the score ranks defective above functional cells; 0.5 = guessing, 1.0 = perfect). Also PR AUC, balanced accuracy (mean of sensitivity and specificity, fair when classes are unequal) and F1.
- Full-data models choose their decision threshold on the validation fold (the one with the best balanced accuracy), never on the test fold.
- Block-split numbers are the **mean ± standard deviation over the 5 test folds**.

### Models

| Group | What it is | Code |
|---|---|---|
| Non-neural baselines | brightness (1 number), intensity statistics, multi-scale LBP texture histogram, HOG edge features; logistic regression or RBF SVM, regularisation tuned on validation AUC | `src/features_classic.py`, `src/run_baselines.py` |
| Linear probe | frozen ImageNet ResNet-18 / ResNet-50 features (and a random-weight ResNet-18 as a control) + logistic regression | `src/extract_features.py`, `src/run_linear_probe.py` |
| Full fine-tuning | ImageNet ResNet-18, all layers trained 15 epochs (AdamW, cosine schedule, flips + brightness/contrast jitter, class-weighted loss, best epoch by validation AUC); 3 seeds | `src/finetune.py` |
| Few-shot, frozen | K defective + K functional training cells per episode, 200 episodes per fold; prototype (nearest class mean), prototype with CL2N centring (SimpleShot), logistic regression | `src/fewshot.py` |
| Few-shot, fine-tuned | same support sets, ResNet-18 fine-tuned 60 steps on them, 10 episodes per fold | `src/fewshot_finetune.py` |
| "Brightness removed" variant | every image rescaled to the same mean and contrast before the network, so "darker = defective" cannot be used | `src/torch_data.py` (`--per-image-norm`) |
| Grad-CAM | heatmap of which image regions drove the fine-tuned model's score | `src/gradcam.py` |
| Foundation backbones | frozen DINOv2 ViT-S/14 and ViT-B/14 (self-supervised, 142M images) and CLIP ViT-B/16, loaded as weights only via `timm` / `open_clip` | `src/backbones.py` |
| Self-supervised pretraining | SimCLR on the unlabelled training images of each fold (never the test fold), starting from ImageNet ResNet-18 | `src/ssl_pretrain.py` |
| New-cell-type transfer | learn on one cell type with all labels, adapt to the other with K labels; MAP prototypes, distribution calibration, MAP logistic regression, median prototypes, triplet head | `src/cross_type.py` |
| Significance tests | two-level bootstrap over folds and paired episodes | `src/stats.py`, `src/cross_type_stats.py` |

Few-shot support sets are drawn from the train + validation folds; the whole test fold is the query set. All methods see the same draws (seeded by fold and K), so they are compared on identical episodes.

## Results

### 1. All labels (about 1,000 training cells per fold)

![Block split vs random split](results/figures/leakage_gap.png)

| Method | ROC AUC, block split | ROC AUC, random split | PR AUC (block) | Balanced acc. (block) |
|---|---|---|---|---|
| Brightness only + logistic regression | 0.753 ± 0.085 | 0.787 | 0.625 | 0.666 |
| LBP + logistic regression | 0.763 ± 0.039 | 0.837 | 0.636 | 0.690 |
| LBP+HOG + RBF SVM | 0.772 ± 0.134 | 0.906 | 0.657 | 0.700 |
| Random-weight ResNet-18 features + log. reg. | 0.740 ± 0.094 | 0.844 | 0.633 | 0.686 |
| ImageNet ResNet-50 features + log. reg. | 0.813 ± 0.096 | 0.918 | 0.717 | 0.732 |
| ImageNet ResNet-18 features + log. reg. | 0.818 ± 0.097 | 0.923 | 0.724 | 0.729 |
| **Fine-tuned ResNet-18 (3 seeds)** | **0.850 ± 0.099** | 0.943 | 0.779 | 0.766 |
| Fine-tuned ResNet-18, brightness removed (3 seeds) | 0.844 ± 0.111 | 0.944 | 0.759 | 0.748 |

What this shows:
- **Leakage is large.** Every method scores higher on the random cell split, by +0.035 (brightness) up to +0.134 (LBP+HOG SVM). On the random split LBP+HOG SVM (0.906) looks almost as good as the CNN; on the honest split it is close to brightness alone. Random-split numbers in the literature should be read with this in mind.
- **Pretraining helps.** ImageNet features (0.818) beat the same network with random weights (0.740) and the hand-crafted features. Fine-tuning adds a little more (0.850).
- **The fine-tuned CNN is not just a brightness detector.** With brightness and contrast removed it still reaches 0.844.
- **Folds differ a lot** (std ≈ 0.10). Seeds matter much less: the average seed-to-seed std within a fold is 0.009. Which modules are in the test fold matters more than training randomness.

### 2. Few labels (K labelled cells per class)

![Few-shot curve](results/figures/fewshot_curve.png)

ROC AUC on the block split (mean over 5 folds; full table in `results/metrics/fewshot_table.csv`):

| Method | K=1 | K=2 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|
| Brightness only + log. reg. | 0.624 | 0.651 | 0.724 | 0.740 | 0.752 | 0.753 |
| Intensity statistics + log. reg. | 0.622 | 0.659 | 0.718 | 0.744 | 0.757 | 0.766 |
| LBP+HOG + log. reg. | 0.520 | 0.534 | 0.565 | 0.595 | 0.633 | 0.665 |
| ImageNet ResNet-18 + prototypes (CL2N) | 0.544 | 0.558 | 0.602 | 0.622 | 0.655 | 0.693 |
| ImageNet ResNet-18 + log. reg. | 0.544 | 0.561 | 0.620 | 0.662 | 0.716 | 0.767 |
| ImageNet ResNet-18, brightness removed + log. reg. | 0.555 | 0.578 | 0.646 | 0.697 | 0.753 | 0.800 |
| Random-weight ResNet-18 + log. reg. | 0.580 | 0.605 | 0.657 | 0.690 | 0.712 | 0.725 |
| Fine-tuned ResNet-18 | – | – | 0.683 | 0.720 | 0.752 | 0.781 |

What this shows:
- **With very few labels, one number (mean brightness) beats every neural method.** Defective cells are darker on average, and a 1-feature model can learn that from 5 examples. The 512- or 2,048-dimensional CNN features need more examples before they catch up.
- The fine-tuned ResNet-18 reaches the brightness baseline at K = 20 and passes it at K = 50 (0.781 vs 0.753), but the difference is smaller than the fold-to-fold spread (std 0.09), so with 5 folds this is **not a clear win**.
- At K = 50 every few-shot method is still well below the same model trained on all labels (0.850).
- Prototype classifiers (the standard few-shot method) were worse than logistic regression on the same features from K = 10 on.
- Random-weight features beat ImageNet features for K ≤ 10 (they keep more raw intensity information), but ImageNet features win at K = 50 and with all labels.
- **Removing overall brightness before the network helps few-shot learning**: giving every image the same mean and spread (`src/torch_data.normalize_per_image`) raises ResNet-18 + logistic regression by +0.011 (K = 1) to +0.037 (K = 20), significant at every K (`results/metrics/fewshot_significance.csv`). With few labels, differences in overall brightness between cells act as noise that hides the defect patterns. With all labels it makes no difference (0.812 vs 0.818). For ResNet-50 the gain is small (+0.002 to +0.007).

### 3. Where the model fails

**Borderline labels.** Share of cells the fine-tuned model flags as defective, by the expert's defect probability (block split, 3 seeds; `results/metrics/label_levels.csv`):

| Expert probability | Meaning (dataset paper) | Mono flagged | Poly flagged |
|---|---|---|---|
| 0 | functional | 25% | 19% |
| 1/3 | abnormal but not a defect | 25% | 18% |
| 2/3 | probably a small defect | 32% | 37% |
| 1 | defective | 77% | 82% |

The model treats 1/3 cells like functional cells (as intended) but misses most 2/3 cells, which count as defective under the ≥ 0.5 rule. The uncertain small defects are the hardest cases.

**One unusual module (fold 0).** Fold 0 is the worst fold for every method (fine-tuned AUC ≈ 0.70 for all 3 seeds). It contains a 72-cell mono module (block 36) with a different cell design: no visible busbars and contact pads at the cell edges. The model gives almost every cell of this module a score near 1.0, including the 66 functional ones, and Grad-CAM shows the heat on those edge pads (`results/figures/gradcam_false_alarms.png`). Removing block 36 *after the fact* raises fold-0 AUC from 0.70 to about 0.80 (`results/metrics/fold0_diagnostic.csv`). This is a post-hoc explanation, not a corrected result; the reported numbers keep the module in. It is an example of **domain shift**: a cell design not seen in training.

**What the model looks at.** On correctly found defects, Grad-CAM focuses on cracks and dark inactive areas (`results/figures/gradcam_true_positives.png`). Missed defects are mostly faint or small (4 of the 6 shown have probability 2/3) and get nearly blank heatmaps (`results/figures/gradcam_missed_defects.png`).

### 4. Stronger pretrained features (all labels)

Linear probe (frozen features + logistic regression), block split, mean ± std over 5 folds (`results/metrics/linear_probe_summary.csv`):

| Features | ROC AUC, block split | Random split |
|---|---|---|
| ImageNet ResNet-18 | 0.818 ± 0.097 | 0.923 |
| SimCLR on our EL images (from ImageNet ResNet-18) | 0.789 ± 0.099 | – |
| CLIP ViT-B/16 | 0.882 ± 0.068 | 0.942 |
| DINOv2 ViT-S/14 | 0.870 ± 0.082 | 0.936 |
| **DINOv2 ViT-B/14** | **0.888 ± 0.058** | 0.947 |
| (for reference) fine-tuned ResNet-18 | 0.850 ± 0.099 | 0.943 |

- **Frozen DINOv2 with a linear classifier beats the fully fine-tuned ResNet-18**, and varies less between folds.
- **Self-supervised pretraining on our own ~2,000 images did not help** (0.789, below plain ImageNet features). Too few images for SimCLR; DINOv2 learned the same way from 142 million.
- In few-shot episodes DINOv2 + logistic regression reaches 0.801 (K = 20) and 0.844 (K = 50), clearly above brightness (0.753), but **with K ≤ 2 brightness still wins significantly** (K = 5: no significant difference; K = 50: DINOv2 better by +0.09, significant) (`results/metrics/fewshot_table.csv`).

### 5. A new cell type with few labels (the few-shot setting of the Waseda papers)

One cell type is the "base" (all training labels); the other is "new" (only K labelled cells per class). Both directions, 5 folds, 100 paired episodes per fold and K (`results/metrics/cross_type_summary.csv`; significance in `cross_type_significance.csv`).

![New cell type](results/figures/cross_type_dinov2.png)

ROC AUC on the new type, DINOv2 ViT-B features:

| Method | poly → mono, K=1 | K=5 | K=20 | mono → poly, K=1 | K=5 | K=20 |
|---|---|---|---|---|---|---|
| Brightness only (K new labels) | 0.637 | 0.714 | 0.745 | 0.626 | 0.728 | 0.758 |
| Prototypes, K new labels only | 0.676 | 0.800 | 0.847 | 0.615 | 0.706 | 0.774 |
| MAP prototypes (prior = base-type class means) | 0.812 | 0.829 | 0.851 | 0.737 | 0.764 | 0.793 |
| Base-type classifier, **0 new labels** | 0.905 | 0.905 | 0.905 | 0.820 | 0.820 | 0.820 |
| MAP logistic regression, λ = 1 (setting fixed in advance) | 0.905 | 0.905 | 0.905 | 0.822 | 0.822 | 0.822 |
| MAP logistic regression, λ = 0.1 (sensitivity check) | 0.901 | 0.903 | 0.906 | 0.823 | 0.833 | 0.838 |

What this shows:
- **Borrowing from the known cell type (the MAP idea) helps a lot when labels are scarce.** MAP prototypes beat plain prototypes by up to +0.14 (DINOv2, poly → mono, K = 1). The same holds on ResNet-18 features fine-tuned on the base type (+0.12 at K = 1, all 5 folds; bootstrap 95% CI excludes 0). As MAP theory predicts, the gain shrinks as K grows.
- **With strong features, the classifier learned on the other cell type, with zero new labels, beats every few-shot method that only uses the new labels** (+0.21 to +0.23 AUC over prototypes at K = 1, significant in both directions) and the brightness rule (+0.19 to +0.27 at K = 1).
- **A few new labels then add only a little**: MAP logistic regression (λ = 0.1) improves the transferred classifier by +0.009 to +0.018 for mono → poly (K = 2–20, significant; on CLIP features +0.010 to +0.016 at K = 5–20), and not at all for poly → mono.
- The result depends on the features: with ImageNet ResNet-18 the transferred classifier is weak (0.62–0.68), and the MAP prior helps only through prototypes.

**Ideas that did not help, or helped only sometimes** (reported because negative results matter):
- **Triplet-loss projection head** (Hu's IET CV 2022 idea, trained on the base type): **it depends on the features.**
  - On ResNet-18 features (ImageNet, base-trained, SimCLR) it is *worse* than plain prototypes; on base-trained features significantly so at every K in both directions (−0.04 to −0.19).
  - On DINOv2 it *helps* for poly → mono: +0.11 at K = 1–2 (5 of 5 folds, significant). DINOv2 mono → poly shows no significant change.
  - On CLIP it does not help: no significant change for mono → poly, and significantly *worse* for poly → mono at K ≥ 2 (−0.06 to −0.07). (An earlier version reported a CLIP gain; that came from CLIP features computed with the wrong activation function, see the progress log for 2026-12-12.)
  - It still stays below simply transferring the base-type classifier (DINOv2: −0.12 at K = 1 for poly → mono, −0.10 to −0.21 for mono → poly). It fits the base type too closely and does not transfer.
- **Median prototypes** instead of means: no gain (−0.002 to −0.007). The support sets apparently contain no strong outliers.
- **MAP logistic regression strength:** λ = 1 (fixed in advance) is almost identical to the base classifier alone; λ = 0.1 lets the new labels matter a little. λ was not tuned on test results; both are reported.

### 6. Words as a prior: CLIP class names (`src/name_prior.py`)

CLIP places images and sentences in the same space, so a sentence such as "an electroluminescence image of a cracked solar cell" gives a guess of where defective cells lie before any image is labelled. This is the simplest form of the class-name prior in PMCE (arXiv 2601.14111, with Prof. Hu). Five prompts per class were fixed before running and averaged. Setting: all cells, same folds and support sets as section 2 (`results/metrics/name_prior_summary.csv`, `name_prior_significance.csv`).

| CLIP ViT-B/16, ROC AUC | K = 0 | K = 1 | K = 2 | K = 5 | K = 10 | K = 20 |
|---|---|---|---|---|---|---|
| Zero-shot: text only, no labels | 0.704 | | | | | |
| Prototypes, K labels only | | 0.609 | 0.648 | 0.705 | 0.744 | 0.776 |
| **MAP prototypes, text as prior** | | **0.668** | **0.686** | 0.723 | 0.753 | 0.780 |
| Prototypes + text score | | 0.625 | 0.666 | 0.723 | 0.760 | 0.787 |
| (reference) "darker = defective", no labels | 0.753 | | | | | |

- **The text prior helps when labels are scarce**: +0.058 at K = 1 and +0.038 at K = 2 over plain prototypes, better in 5 of 5 folds (bootstrap CI excludes 0). As with the cell-type prior, the gain shrinks as K grows (+0.004 at K = 20).
- **CLIP with no labels at all (0.704) beats prototypes until about K = 5.** It works better on mono cells (0.84) than on poly cells (0.72).
- **But it is fragile and not better than a simple rule.** Each of the 25 single prompt pairs scores below the 5-prompt average (median 0.62); one pair scores 0.43, *worse than chance*. The label-free rule "darker cell = defective" averages 0.753. That is higher than zero-shot CLIP, though not significantly (−0.049, 95% CI −0.143 to +0.030; CLIP wins in 3 of 5 folds). The CLIP score is only weakly related to darkness (Spearman 0.21), so it uses other cues. The darkness reference was added after seeing the zero-shot result, as a sanity check.
- Takeaway: language gives a useful prior even for an unusual image type like EL, but the words have to be chosen without looking at test results. A dataset with named defect types (PVEL-AD) is the natural next test.

### 7. Reproducing a lab method on a standard benchmark (PT+MAP on CIFAR-FS)

To check that our implementation of the lab's ideas is correct, we reproduced **PT+MAP** (Hu, Gripon & Pateux, ICANN 2021) on **CIFAR-FS**, a standard few-shot benchmark: 100 CIFAR classes split 64 / 16 / 20 into base, validation and test classes (Bertinetto et al., 2019). `src/ptmap.py` follows the official code (github.com/yhu01/PT-MAP) step by step, with its hyperparameters (β = 0.5, λ = 10, α = 0.2, 20 steps).

- **Backbone (smaller than the paper's):** ResNet-12 trained by us for 200 epochs on the 64 base classes, with cross-entropy plus rotation prediction (`src/cifarfs_train.py`, about 1 hour). The checkpoint was chosen on the 16 validation classes only; test classes were never used before the final run.
- **Protocol:** 5-way episodes, 15 queries per class, 10,000 episodes per setting, mean accuracy ± 95% interval. All methods are scored on the same episodes (`results/metrics/cifarfs_ptmap_summary.csv`, `cifarfs_ptmap_differences.csv`).

| 5-way accuracy (%) | 1-shot | 5-shot |
|---|---|---|
| Nearest class mean | 70.09 ± 0.22 | 83.71 ± 0.16 |
| SimpleShot CL2N + nearest mean | 68.47 ± 0.22 | 82.90 ± 0.16 |
| Power transform (PT) + nearest mean | 69.35 ± 0.22 | 83.88 ± 0.16 |
| **PT+MAP, our implementation and backbone** | **82.47 ± 0.25** | **87.54 ± 0.16** |
| PT+MAP as published (WRN-28-10 S2M2_R backbone) | 87.69 ± 0.23 | 90.68 ± 0.15 |

- **The method's main effect reproduces:** on the same features, PT+MAP adds **+13.1 points at 1-shot** and **+3.7 at 5-shot** over the inductive PT baseline (better in 93% and 79% of episodes). Our absolute numbers are lower than the paper's because our backbone is smaller and trained more simply (no Manifold Mixup stage), not because of the method.
- **The power transform alone did not help our features** (−0.7 points at 1-shot). Most of PT+MAP's gain comes from the transductive MAP step.
- **Stress test: unequal classes.** PT+MAP assumes every class has the same number of query images (15 each). We drew the per-class counts at random instead (Dirichlet, concentration 2, 75 queries in total), as in Veilleux et al. (NeurIPS 2021), who studied this weakness of transductive methods:

| Imbalanced queries, 5-way accuracy (%) | 1-shot | 5-shot |
|---|---|---|
| PT + nearest mean (does not assume balance) | 69.65 | 83.76 |
| PT+MAP as published (assumes balance) | 64.17 | 69.04 |
| PT+MAP told the true counts (not possible in practice) | 85.04 | 89.16 |

  PT+MAP falls **below the simple baseline** (−5.5 and −14.7 points). Given the true class sizes, it recovers (+20.9 and +20.1), so the loss comes entirely from the balance assumption. This matters for defect inspection, where defective cells are always the minority (about 1 in 4 in ELPV). That is why we did not apply transductive PT+MAP to ELPV, and estimating class proportions is an open problem for this application.

### Interactive demo (`demo/`)

Live page: https://bipuladk60.github.io/pv-fewshot-demo/ (built from this folder and published from the public repo `bipuladk60/pv-fewshot-demo`; the page asks search engines not to list it).

`python -m demo.build_demo` builds the site into `demo/build/`: a small `index.html` that shows at once, plus the data it loads (labels and base-type weights as JSON, int8 features, a WebP sprite of all cell thumbnails; file names carry a content hash so browsers can cache them). The page runs the new-cell-type experiment of section 5 live in the browser with the real DINOv2 features. You pick a test fold, a direction and K, draw K labelled cells, and see the ROC AUC of the base-type classifier, prototypes and MAP prototypes, plus the test cells ranked by suspicion. The page reimplements the same steps in JavaScript. Features are stored at 8-bit precision, which changes the base-only AUC by at most 0.0003 (checked by the build script). Red ticks show the 100-episode averages, so a lucky single draw is not mistaken for the typical result. The settings are kept in the link (for example `#d=mono-poly&f=0&k=20&s=7&r=proto`), so a view can be shared. The page embeds ELPV thumbnails, so it carries the dataset's CC BY-NC-SA 4.0 licence.

To publish: copy the contents of `demo/build/` into the `pv-fewshot-demo` repository (replacing its old files) and push; GitHub Pages serves it.

## Limitations

- **Module boundaries are inferred.** ELPV has no module IDs; blocks of 60 cells in file order are an approximation (they reproduce the 18 mono + 26 poly module count, but a block may still cut across two modules).
- **Small test set per fold** (480–588 cells, 8–10 modules). One unusual module can move a fold's AUC by 0.1, so differences under about 0.05 between methods are not reliable.
- **One annotator.** Labels come from a single expert, and the 1/3 and 2/3 levels are explicitly uncertain. The ≥ 0.5 rule is a choice; other choices would change the numbers.
- **No hyperparameter search for the CNN.** Fine-tuning settings were fixed in advance and not tuned per fold; better settings may exist.
- **Few-shot fine-tuning used 10 episodes per fold** (frozen methods used 200), so its curve is noisier, and it was not run for K = 1, 2.
- **Few-shot support sets come from the same dataset** (same labs, cameras, and module types); this is not a test on a new factory or camera.
- **The brightness-removed variant** was run for full fine-tuning, the linear probe and frozen few-shot episodes, but not for few-shot fine-tuning.
- **The new-cell-type setting has only two types** (mono, poly), so "base" is one class pair, not many classes as in benchmark few-shot learning. A dataset with many defect types (PVEL-AD, access requested) is needed for that.
- **Self-supervised pretraining used only ~2,000 images** and one recipe (SimCLR, 100 epochs); a longer or different recipe might do better.
- **The CIFAR-FS reproduction used one backbone, trained once** (one seed) and smaller than the paper's, so it checks the method's effect, not the published absolute accuracy.

## How to run

1. Create the environment (Linux or WSL2 Ubuntu 24.04, Python 3.12; an NVIDIA GPU is needed for the CNN steps):
   ```
   python3 -m venv ~/venvs/pv-fewshot
   ~/venvs/pv-fewshot/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
   ```
   On Windows this project is run through WSL2, because Windows Smart App Control blocks some of scikit-learn's compiled files.
2. Download the dataset (version used: commit `9fbc5dab1232d19c65aa2d541eefd08b7683157d`):
   ```
   git clone https://github.com/zae-bayern/elpv-dataset.git data/raw/elpv-dataset
   git -C data/raw/elpv-dataset checkout 9fbc5dab1232d19c65aa2d541eefd08b7683157d
   ```
3. Run everything from the project root (`PY=~/venvs/pv-fewshot/bin/python`). Times are for one RTX 5060 laptop GPU.
   ```
   $PY -m src.make_splits                         # splits/block.csv, splits/random.csv
   $PY -m pytest                                  # 70 tests
   $PY -m src.run_baselines                       # hand-crafted baselines (minutes)
   $PY -m src.extract_features                    # frozen CNN features (< 1 min)
   $PY -m src.run_linear_probe                    # linear probe
   bash scripts/finetune_seeds.sh resnet18 "" 0 1 2                   # full fine-tuning, ~7 min per seed
   bash scripts/finetune_seeds.sh resnet18 --per-image-norm 0 1 2     # brightness removed
   $PY -m src.fewshot                             # frozen few-shot (about 1 hour, CPU)
   $PY -m src.fewshot_finetune                    # few-shot fine-tuning (GPU)
   $PY -m src.gradcam                             # Grad-CAM figures
   $PY -m src.extract_features --backbones dinov2_vits14 dinov2_vitb14 clip_vitb16   # downloads weights
   $PY -m src.ssl_pretrain --epochs 100           # SimCLR per fold, ~10 min per fold
   $PY -m src.cross_type --features imagenet basetrained ssl dinov2_vitb14 clip_vitb16
   $PY -m src.fewshot_stats                       # bootstrap tests for few-shot comparisons
   $PY -m src.cross_type_stats                    # bootstrap significance tests
   $PY -m src.name_prior                          # CLIP class-name prior (minutes)
   $PY -m src.analysis                            # tables and figures in results/
   $PY -m demo.build_demo                         # interactive site: demo/build/
   # Benchmark reproduction (CIFAR-FS; images from the archive learn2learn uses, Zenodo record 7978538):
   #   curl -L -o data/raw/cifarfs_zenodo/cifar100.zip https://zenodo.org/record/7978538/files/cifar100.zip
   #   unzip -q data/raw/cifarfs_zenodo/cifar100.zip -d data/raw/cifarfs_zenodo
   $PY -m src.cifarfs_train --epochs 200          # ResNet-12 on 64 base classes, ~1 hour
   $PY -m src.cifarfs_eval                        # PT+MAP and baselines, 10,000 episodes
   ```

## Repository layout

```
data/raw/        downloaded dataset (git-ignored)
data/processed/  cached images and features (git-ignored)
splits/          fold assignment of every cell (block and random)
src/             project code
scripts/         shell helpers (multi-seed fine-tuning)
demo/            builder and template of the interactive demo page
tests/           pytest tests
docs/            paper notes and reading list
results/         metric tables, per-cell predictions and figures
```
