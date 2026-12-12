# Reading list

Ordered by when it helps in the project. Detailed notes for every item: [paper-notes/](paper-notes/README.md).
Paywalled papers: try the USM library login, or Google Scholar "All versions" for a free copy.

## 1. The dataset (Day 1–2) - Must

| What | Link | Why |
|---|---|---|
| ELPV dataset README | https://github.com/zae-bayern/elpv-dataset | What the labels mean, licence, citation |
| Deitsch et al., *Automatic classification of defective PV module cells in EL images*, Solar Energy 2019 | https://doi.org/10.1016/j.solener.2019.02.067 | The main paper on this dataset: their CNN and SVM results are the reference point for ours |
| Buerhop-Lutz et al., *A Benchmark for Visual Identification of Defective Solar Cells in EL Imagery*, EU PVSEC 2018 | https://doi.org/10.4229/35thEUPVSEC20182018-5CV.3.15 | How the dataset and labels were made |
| Deitsch et al., *Segmentation of PV module cells in uncalibrated EL images*, MVA 2021 | https://doi.org/10.1007/s00138-021-01191-9 | Skim: how cells were cut out of module images |

## 2. Doing evaluation honestly (Day 2, Day 8) - Must

| What | Link | Why |
|---|---|---|
| scikit-learn, *Common pitfalls* | https://scikit-learn.org/stable/common_pitfalls.html | Data leakage and preprocessing mistakes, short and practical |
| Kapoor & Narayanan, *Leakage and the Reproducibility Crisis in ML-based Science*, 2022 | https://arxiv.org/abs/2207.07048 | Why our block split matters; good interview vocabulary |

## 3. Non-neural baseline (Day 3) - Skim

| What | Link | Why |
|---|---|---|
| Ojala et al., *Multiresolution gray-scale and rotation invariant texture classification with LBP*, TPAMI 2002 | https://doi.org/10.1109/TPAMI.2002.1017623 | Local Binary Patterns, our texture feature |
| Dalal & Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR 2005 | https://doi.org/10.1109/CVPR.2005.177 | HOG, the other texture feature |

## 4. PyTorch and CNNs (Day 2–5) - Must

| What | Link | Why |
|---|---|---|
| PyTorch *Learn the Basics* | https://docs.pytorch.org/tutorials/beginner/basics/intro.html | Tensors, Dataset/DataLoader, training loop: exactly what Days 2 and 4 use |
| PyTorch *Transfer Learning for Computer Vision* tutorial | https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html | Fine-tuning a pretrained ResNet, very close to our Day 4 code |
| Stanford CS231n notes | https://cs231n.github.io/ | Best free explanation of CNNs, backprop, training tips |
| He et al., *Deep Residual Learning for Image Recognition* (ResNet), 2015 | https://arxiv.org/abs/1512.03385 | The architecture we fine-tune; know what a residual connection is |
| Yosinski et al., *How transferable are features in deep neural networks?*, 2014 | https://arxiv.org/abs/1411.1792 | Why ImageNet features help on solar-cell images |

## 5. Few-shot learning (Day 6–7) - Must

| What | Link | Why |
|---|---|---|
| Snell et al., *Prototypical Networks for Few-shot Learning*, 2017 | https://arxiv.org/abs/1703.05175 | The prototype idea we use (class = mean of a few embeddings) |
| Chen et al., *A Closer Look at Few-shot Classification*, ICLR 2019 | https://arxiv.org/abs/1904.04232 | Shows simple baselines (pretrained features + simple classifier) are strong: justifies our design |
| Tian et al., *Rethinking Few-Shot Image Classification: a Good Embedding Is All You Need?*, 2020 | https://arxiv.org/abs/2003.11539 | Same message, newer |
| Wang et al., *SimpleShot*, 2019 | https://arxiv.org/abs/1911.04623 | Nearest-centroid with feature normalisation: almost exactly our method |
| Vinyals et al., *Matching Networks for One Shot Learning*, 2016 | https://arxiv.org/abs/1606.04080 | Skim: where the "N-way K-shot episode" setup comes from |

## 6. Explaining the model (Day 9) - Skim

| What | Link | Why |
|---|---|---|
| Selvaraju et al., *Grad-CAM*, 2017 | https://arxiv.org/abs/1610.02391 | Heatmaps of where the CNN "looks"; shows whether it uses the defect or something else |

## 7. Prof. Hu (Furuzuki) lab - Must for the Waseda interview

Lab site (open in a browser): https://nclab.w.waseda.jp/nclab/index.html
Profiles: https://researchmap.jp (search "Jinglu Hu"), https://w-rdb.waseda.jp, Google Scholar.

| Paper | Link | Connection to this project |
|---|---|---|
| *Denoised generative fusion networks for noise-robust few-shot image classification*, Complex & Intelligent Systems 2025 | https://doi.org/10.1007/s40747-025-02178-z | Most recent few-shot work from the lab |
| *Revisiting few-shot image classification: Harnessing attention prompt to diminish background noise*, ESWA 2026 | https://doi.org/10.1016/j.eswa.2026.133252 | Background noise; EL cells have busy textures (poly grain), a possible future-work link |
| *Redefining prior feature space via finetuning a triplet network for few-shot learning*, IET Computer Vision 2022 | https://doi.org/10.1049/cvi2.12109 | Earlier few-shot line: feature space for few-shot |
| *Power Quality Disturbances Classification Based on CNN Combining Knowledge Distillation and Incremental Learning*, ICPE 2024 | https://doi.org/10.1109/icpe64565.2024.10929077 | The lab's GX/energy side (collaboration, Hu last author) |
| *Wind Speed Modeling under Quasi-Linear Autoregressive NN Model for Prediction of Production Power*, IEEJ TEEE 2024 | https://doi.org/10.1002/tee.24204 | The lab's GX/energy side (collaboration) |

## 8. Other labs (secondary fit) - Skim titles and abstracts

Search these titles on Google Scholar:
- Fujimura: *A Novel Zero-Shot Learning Method With Feature Generation for Intelligent Fault Diagnosis* (IEEE TII 2025); *CHIPS: Human-AI collaborative prompt generation for industrial defect segmentation* (IJAMT 2026). Link: learning from few/no labels for industrial defects.
- Ieiri: *An enhanced substation equipment detection method based on distributed federated learning* (IJEPES 2025); *Cascaded Domain-Adaptive Vision-Language Model for Transmission Line Hazard Detection* (2026). Link: vision for energy-infrastructure inspection.
