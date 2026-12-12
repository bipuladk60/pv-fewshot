# Few-shot detection of defective solar cells in electroluminescence images

> Work in progress (Dec 2026). Sections marked TODO are filled in only after the experiments are run.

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

TODO

- Split: contiguous blocks by file order, as an approximation of a split by module (module IDs are not provided). A random split is also reported to measure leakage.
- Baseline: texture features (LBP/HOG) with logistic regression or SVM.
- Full-data model: fine-tuned ImageNet-pretrained ResNet-18.
- Few-shot: prototype (nearest class mean) classifier on pretrained features, and few-shot fine-tuning, over repeated random K-shot draws.

## Results

TODO. Only numbers produced by the code in this repo will be reported here.

## Limitations

TODO

## How to run

1. Create the environment (Linux or WSL2 Ubuntu 24.04, Python 3.12; an NVIDIA GPU is optional but used if present):
   ```
   python3 -m venv ~/venvs/pv-fewshot
   ~/venvs/pv-fewshot/bin/pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu130
   ~/venvs/pv-fewshot/bin/pip install pandas scikit-learn scikit-image matplotlib jupyterlab ipykernel
   ```
   On Windows this project is run through WSL2, because Windows Smart App Control blocks some of scikit-learn's compiled files.
2. Download the dataset (version used: commit `9fbc5dab1232d19c65aa2d541eefd08b7683157d`):
   ```
   git clone https://github.com/zae-bayern/elpv-dataset.git data/raw/elpv-dataset
   git -C data/raw/elpv-dataset checkout 9fbc5dab1232d19c65aa2d541eefd08b7683157d
   ```
   Images: `data/raw/elpv-dataset/src/elpv_dataset/data/images/`, labels: `.../data/labels.csv`.

TODO: training and evaluation commands.

## Repository layout

```
data/raw/        downloaded dataset (git-ignored)
data/processed/  derived files such as split definitions (git-ignored)
src/             project code
notebooks/       exploration
results/         figures and metric tables
```
