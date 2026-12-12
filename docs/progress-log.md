# Progress log

A dated record of how this project developed: what was tried, what changed, and why.
Dates are real (US Central time). Code changes are in the git history and pull requests; this log records the reasoning.

## 2026-12-10: choosing a project

- Goal: a small but complete neural-network project, finished by 2026-12-21, with honest evaluation, a baseline, and documented failures.
- Looked at six candidate projects linked to the research at Waseda IPS (Prof. Jinglu Hu's lab and related labs). Wind-power forecasting looked safest at first.
- Reading the lab's publication list showed that Prof. Hu's own recent line of work (as last author) is **few-shot image classification**: MAP-based feature hallucination (KBS 2021), triplet-network feature spaces (ICPR 2022, IET CV 2022), contribution-aware MAP (PRCV 2026). The wind and power-quality papers were collaborations.
- Decision: **few-shot classification of defective solar cells** in electroluminescence (EL) images. It connects the lab's method focus to an energy application, and it also fits computer-vision / data-engineering programmes.

## 2026-12-11: setup, honest split, baselines, first models

- **Environment.** Windows Smart App Control blocked scikit-learn's compiled files. Kept the security setting on and moved Python to WSL2 Ubuntu 24.04 with a pinned GPU PyTorch build.
- **Data.** ELPV (2,624 cells, 44 modules), pinned to a fixed commit. Exploration showed that defective cells are darker on average and that the defect rate changes a lot along the file order.
- **Leakage problem found.** ELPV has no module IDs, but cells of one module look alike. A random cell-level split would put cells of the same module in train and test. Built a **module-level block split** (44 blocks, matching the 44 modules the dataset authors report) with 5-fold cross-validation. The first version had unbalanced folds; a test caught it, and the split was redone with stratified group folds. (PR #1)
- **Reading.** Detailed notes on every paper in the reading list, with a simple example for each idea. (PR #2)
- **Baselines.** Brightness, intensity statistics, LBP texture and HOG edges with logistic regression / SVM. Surprise: **brightness alone reaches 0.753 ROC AUC** on the honest split. (PR #3)
- **Neural models.** ImageNet ResNet features (0.818), full fine-tuning with 3 seeds (0.850), few-shot episodes, Grad-CAM. (PR #4)
- **Findings that changed the plan:**
  - The leaky random split inflates every method by +0.03 to +0.13 AUC.
  - With 1–10 labels per class, brightness beats every neural few-shot method.
  - Fold 0 is hard because of one module with a different cell design (no busbars). Grad-CAM shows that the model reacts to its edge contacts. Domain shift.
  - The model misses most cells the expert marked "probably defective" (p = 2/3).
- README written with only measured numbers. (PR #5)

## 2026-12-12: from benchmark to research question

- **Self-critique.** The first version is a solid benchmark, but it is not few-shot learning in the lab's sense. The lab's methods learn many "base" classes and then a **new** class from a few examples; ELPV only has defective vs functional.
- **Redesign:**
  - **New-cell-type setting:** base = one cell type (mono) with all labels, novel = the other type (poly) with only K labels, and the reverse.
  - Test the lab's ideas on it: MAP prior from the base type, a triplet-loss feature space, and robust (median) prototypes.
  - Self-supervised pretraining on EL images, to replace ImageNet features.
  - Hierarchical bootstrap tests, so that "A beats B" is checked against fold and episode luck.
- **Better data.** Requested access to **PVEL-AD** (36,543 EL images, 12 defect types, some with fewer than 10 examples). Its rare defect types are a natural few-shot problem. A signed request form was sent from the university email; waiting for approval.

## 2026-12-12 (later): results of the redesign

- **New-cell-type experiment** run in both directions on 5 folds with paired episodes and bootstrap significance tests.
- **MAP prior works** (the lab's core idea): borrowing class means from the known cell type raises AUC by up to +0.12 to +0.14 at K = 1, and the gain shrinks as K grows, as theory predicts.
- **Foundation models change the picture.** DINOv2 and CLIP were added after explicit approval (weights loaded via timm/open_clip, no downloaded code executed). Frozen DINOv2 ViT-B + a linear classifier (0.888) beats the fine-tuned ResNet-18 (0.850). With these features, a classifier trained on the *other* cell type with zero new labels (0.905 / 0.820) beats every method that learns only from K new labels.
- **New method added after seeing that result:** MAP logistic regression with the transferred classifier as the prior. It adds a small, significant gain for mono → poly only.
- **Negative and mixed results kept:** the triplet head hurts on ResNet-18 features but helps on CLIP and on DINOv2 (poly → mono) at K = 1–2. An early summary said it hurt everywhere; checking the full table caught the mistake before it was published. Median prototypes do not help. SimCLR on ~2,000 own images is worse than ImageNet features.
- **Note on order:** MAP logistic regression was designed after the DINOv2 base-only result was seen. Its prior strength was fixed beforehand (λ = 1) with a 10x sensitivity check on each side, and all three settings are reported.


## 2026-12-12 (evening): a bug in the CLIP features, found and fixed

- **Bug.** While adding the name-based prior, open_clip printed a warning: OpenAI's CLIP weights were trained with the "QuickGELU" activation, but the model config we used ("ViT-B-16") builds the network with ordinary GELU. So every CLIP feature in PR #6 came from a slightly wrong network. The other backbones are not affected.
- **Fix.** Use the "ViT-B-16-quickgelu" config; a test now guards the config name. Old and new CLIP features have a mean per-image cosine similarity of 0.94, so the difference is real, not cosmetic.
- **Everything that used CLIP was rerun**: linear probe, few-shot episodes, new-cell-type experiment and significance tests.
- **What changed:**
  - CLIP linear probe 0.878 → 0.882 (block split). The ranking of backbones is unchanged.
  - The **triplet head no longer helps on CLIP**: no significant change for mono → poly, and significantly worse for poly → mono at K ≥ 2. The earlier claim "the triplet head helps on CLIP" was an artefact of the bug and has been removed from the README. It still helps on DINOv2 poly → mono.
  - MAP logistic regression on CLIP now gives a small significant gain for mono → poly at K ≥ 5, the same pattern as DINOv2.
- Lesson: read library warnings, and re-check every conclusion that depends on a fixed component.

## 2026-12-12 (evening): words as a prior (CLIP class names)

- Tested the simplest form of the class-name prior from PMCE (2026, with Prof. Hu): CLIP text embeddings of five fixed prompts per class, used (a) alone with zero labels, (b) as the MAP prior for prototypes, and (c) as an extra score.
- **Text as a MAP prior helps at K = 1–2** (+0.058 / +0.038 AUC, 5 of 5 folds), and the gain fades with more labels, like the cell-type prior.
- **Zero-shot CLIP reaches 0.704 AUC with no labels**, better than prototypes up to about K = 5.
- **Kept the warning signs:** single prompts vary from 0.43 (worse than chance) to 0.69, so wording matters a lot. The label-free "darker = defective" rule (0.753) is at least as good as zero-shot CLIP (difference not significant). This reference was added after seeing the zero-shot number, and the log says so.

## 2026-12-12 (evening): interactive demo

- Built a one-file web page that reruns the new-cell-type experiment in the browser: choose fold, direction and K, draw labelled cells, and watch base-only, prototype and MAP-prototype AUC and the ranked test cells. Not a recording: the JavaScript repeats the same steps on the real DINOv2 features (8-bit storage changes AUC by at most 0.0003).
- Opens on fold 2 (the fold closest to the average), not the easiest fold, and shows the 100-draw averages beside each single draw.

## 2026-12-12 (evening): brightness-removed few-shot runs completed

- The few-shot runs on brightness-removed features, stopped earlier by a low-memory reap, were rerun one at a time.
- **Unexpected result:** removing overall brightness *helps* few-shot learning on ResNet-18 features (+0.011 at K = 1 up to +0.037 at K = 20, significant at every K). With all labels it made no difference (0.812 vs 0.818). Interpretation: with few labels, brightness differences between cells are noise for a high-dimensional classifier.
- Added `src/fewshot_stats.py` (bootstrap tests for few-shot comparisons). It also sharpened an earlier README sentence: brightness beats DINOv2 significantly only at K ≤ 2, not K ≤ 5.

## 2026-12-12 (night): reproducing PT+MAP on a standard benchmark

- Implemented PT+MAP (Hu, Gripon & Pateux, 2021) by following the official code line by line, and tested it on CIFAR-FS (64/16/20 class split from the archive learn2learn uses).
- Trained our own ResNet-12 on the 64 base classes (200 epochs, about 1 hour). The best checkpoint was chosen on validation classes. The final feature-saving step crashed because the branch had been switched while training ran; an `--extract-only` option reloaded the saved weights, and the reloaded features gave the same validation score (0.6138), so nothing was retrained.
- **Result:** PT+MAP adds +13.1 points (1-shot) and +3.7 (5-shot) over the same features, reaching 82.5% / 87.5% (paper: 87.7% / 90.7% with a bigger backbone). The method's effect reproduces; the absolute gap is the backbone.
- **Stress test:** with unequal class sizes in the query set, PT+MAP drops below the simple baseline (−5.5 / −14.7 points). This weakness is already known (Veilleux et al., NeurIPS 2021). It matters for defect data, which is always imbalanced, and it is why transductive PT+MAP was not applied to ELPV.

## 2026-12-12 (night): demo becomes a public website, and a speed fix

- A claude.ai artifact cannot be shown to people in academia, so the demo is now a normal website on GitHub Pages: https://bipuladk60.github.io/pv-fewshot-demo/ (a separate public repo holding only the built page; the code repo stays private; the page asks search engines not to list it). Vercel was tried first, but the account was blocked for fair-use limits.
- **Bug found by measuring, not guessing:** changing the fold or direction froze the page for 2.6–4.3 s. The JavaScript itself took under 20 ms. The cause was the thumbnail sheet stored as a 1.3 MB text string inside a CSS variable, which the browser re-read for each of the 234 thumbnails on every redraw. Swapping in a short image link brought the same clicks down to 11–14 ms.
- Rebuilt the site around that: a 30 KB page that shows at once, then loads the features (2 MB) and a WebP thumbnail sheet (0.8 MB, sharper than before) with a progress bar. On a 20 Mbit/s connection the text appears in about 0.3 s and the demo is ready in about 1.8 s; every control responds in under 45 ms.
- Design and usability: example cells of both types at the top, keyboard-accessible controls (arrow keys, R for a new draw), settings kept in the link so a view can be shared, a "how it works" section, and a findings section whose numbers were checked against this README.
