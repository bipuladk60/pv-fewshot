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
