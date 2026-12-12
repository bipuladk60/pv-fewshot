# Paper notes 01: the ELPV dataset group

Four sources: the dataset README, the classification paper (Deitsch et al. 2019), the benchmark paper (Buerhop-Lutz et al. 2018) and the segmentation paper (Deitsch et al. 2021).

Read this first. These are the facts that matter most for the interview, and they come from several sources:

- **Who made the labels:** the classification paper says "a recognized expert" (one person). The benchmark paper says "the experts". Neither paper reports how much two raters agree. No power measurements were used.
- **The four label values:**
  - p = 0: expert said "functional" and was sure.
  - p = 1/3: expert said "functional" but was not sure.
  - p = 2/3: expert said "defective" but was not sure.
  - p = 1: expert said "defective" and was sure.
- **Modules:** 44 modules, 18 mono and 26 poly (classification paper and benchmark paper). The segmentation paper says the reverse (26 mono, 18 poly), which looks like a typo. labels.csv has no module ID column.
- **The authors' split:** a random 75/25 split of cells, stratified by class. It is not a split by module.
- **Headline results:** the CNN (fine-tuned VGG-19) gets 88.42% accuracy. The SVM (KAZE/VGG features) gets 82.44% accuracy.
- **Mono vs poly:** the two models are about equal on mono cells. The CNN is much better on poly cells (ROC AUC 93.77 vs 83.24).

---

## ELPV dataset README (GitHub)

- **Citation:** S. Deitsch (maintainer), ZAE Bayern. *elpv-dataset* repository README. This is the official home of the dataset. It asks users to cite the three papers below.
- **Links used:**
  - https://github.com/zae-bayern/elpv-dataset (README.md)
  - `src/elpv_dataset/data/labels.csv`
  - `src/elpv_dataset/utils.py` (all three read via raw.githubusercontent.com)
- **ACCESS:** full text (README, label file and loader code)

### In one paragraph
The README describes the public dataset. It has 2,624 grayscale solar cell images, each 300x300 pixels with 8 bits per pixel. The cells were cut out of high-resolution electroluminescence (EL) images of 44 solar modules. Each image has two labels:
- a "defect probability", a number between 0 and 1;
- the type of the module it came from, mono- or polycrystalline.

All images were normalized for size and perspective, and lens distortion was removed before the cells were cut out. You can install the data with `pip install elpv-dataset` and load it with `load_dataset()`. That function returns `images, proba, types`. The images are licensed CC BY-NC-SA 4.0 (non-commercial, share-alike). The code is licensed Apache 2.0.

### Key ideas
1. **One image = one solar cell, not one whole panel.** Each sample is a single cell cut out of a big EL photo of a module. The cells are cropped and warped to the same 300x300 square.
   *Like you're 5:* It's like cutting a chocolate bar into its little squares and checking each square on its own for cracks.
2. **The label is a "defect probability", not a plain yes/no.** The README calls it "a floating point value between 0 and 1". labels.csv actually contains only four values: 0.0, 0.333..., 0.666... and 1.0. The papers explain these as expert confidence levels (see the Deitsch 2019 notes).
   *Like you're 5:* Instead of "sick / not sick", the doctor says "definitely fine", "probably fine", "probably sick" or "definitely sick".
3. **A second label: module type (mono or poly).** Every cell is tagged with the type of module it came from. Mono cells look smooth. Poly cells have a grainy, crystal-patch texture.
   *Like you're 5:* Some tiles are plain white and some are marble. A crack is easier to spot on a plain tile than on a marble one.
4. **The images were already cleaned up geometrically.** The README says lens distortion was removed and the cells were normalized for size and perspective. That work was done with the method in the segmentation paper.
   *Like you're 5:* Someone already straightened every photo so all the squares are the same size and face forward.
5. **Defects can be intrinsic or extrinsic.** The README says these defects "are known to reduce the power efficiency of solar modules". Intrinsic means from the material. Extrinsic means from damage or processing.
   *Like you're 5:* A toy can break because the plastic was bad from the start (intrinsic) or because someone stepped on it (extrinsic).
6. **There is no module ID column.** labels.csv has three columns: path, probability, type. The README does not say which module each cell came from. It also does not say whether the file order follows modules.
   *Like you're 5:* You get a big bag of puzzle pieces from 44 different puzzles, but nobody wrote on the back which puzzle each piece came from.

### Key numbers
- From the README:
  - 2,624 images, 300x300 pixels, 8-bit grayscale.
  - 44 modules.
  - Labels: a defect probability from 0 to 1, plus a mono/poly type.
- Counts per label, which **I computed from labels.csv** (they are not printed in the README). They match Table 3 of Deitsch 2019 exactly.

| type | p=0 | p=1/3 | p=2/3 | p=1 | total |
|---|---|---|---|---|---|
| mono | 588 | 117 | 56 | 313 | 1,074 |
| poly | 920 | 178 | 50 | 402 | 1,550 |
| all | 1,508 | 295 | 106 | 715 | 2,624 |

- **File order (my own observation from labels.csv, not stated anywhere by the authors):**
  - The type column comes in contiguous blocks: mono rows 1-60, poly 61-360, mono 361-540, poly 541-900, mono 901-1614, poly 1615-2144, mono 2145-2216, poly 2217-2396, mono 2397-2444, poly 2445-2624.
  - So the block lengths are 60, 300, 180, 360, 714, 530, 72, 180, 48, 180.
  - Many blocks are multiples of 60. But 714 and 530 are not, and 2,624 is not 44 x 60 = 2,640.
  - Also, the segmentation paper's test modules include 4x9 = 36-cell modules.
  - Conclusion: you cannot safely recover module identity by cutting the file into chunks of 60. The file order *looks* grouped by source, which is why a contiguous "block split" is a reasonable approximation of a module split. But this is an assumption, not a documented fact.

### What we use from it in our project
- The data loader (`load_dataset()`) and the label file.
- The binary target. Our choices: p = 0 means functional and p = 1 means defective. For p = 1/3 and p = 2/3 we must decide (drop them, threshold them, or use them as soft labels). We must say which one we chose and why.
- The mono/poly tag, to report results per type.
- The contiguous file order, which is the basis for our block split. We must state that it is an approximation of a module split.
- The license, CC BY-NC-SA 4.0: our project is non-commercial, and figures that show the images must credit the source.

### Likely interview questions
1. **"Where do the labels come from?"** The README only says "defect probability". The papers explain that an expert answered "functional or defective?" and "are you confident?". The four answer combinations became 0, 1/3, 2/3 and 1.
2. **"Can you split by module?"** There is no module ID. File order is grouped in contiguous blocks (my observation from labels.csv), so a block split approximates a module split. We cannot confirm the exact module boundaries.
3. **"How imbalanced is it?"** By my count from labels.csv: 1,508 cells with p=0, 715 with p=1, and 401 uncertain cells (1/3 or 2/3). So most cells are functional.
4. **"What license?"** CC BY-NC-SA 4.0 for the images and Apache 2.0 for the code.

---

## Deitsch et al. 2019: classification paper (CNN vs SVM)

- **Citation:** S. Deitsch, V. Christlein, S. Berger, C. Buerhop-Lutz, A. Maier, F. Gallwitz, C. Riess. "Automatic classification of defective photovoltaic module cells in electroluminescence images." *Solar Energy* 185 (2019) 455-468. DOI 10.1016/j.solener.2019.02.067.
- **Link used:** arXiv preprint 1807.02894v3 (PDF, dated 16 Mar 2019), https://arxiv.org/abs/1807.02894
- **ACCESS:** full text (arXiv preprint; I read all sections, and checked Table 2 and the Figure 9 confusion matrices against rendered page images)

### In one paragraph
The paper builds two classifiers that say whether a single EL image of one solar cell is defective. They are trained and tested on the dataset the paper releases (the ELPV dataset).
1. **The cheap pipeline:** hand-crafted local features (the best was KAZE keypoints with VGG descriptors), combined into one vector with VLAD encoding, then classified with a linear SVM. It runs on ordinary hardware.
2. **The expensive pipeline:** an ImageNet-pretrained VGG-19, fine-tuned as a *regression* network with MSE loss to predict the defect probability. It needs a GPU.

Both use a random, stratified, cell-level 75/25 train/test split (1,968 / 656 cells). Results:
- The CNN reaches 88.42% accuracy (F1 88.39%).
- The SVM reaches 82.44% accuracy (F1 82.52%).
- On mono cells they are close. On the harder, textured poly cells the CNN is clearly better.

The paper also explains how the labels were made by one expert with a confidence flag. It shows class activation maps (Grad-CAM++), and it shows that accuracy grows roughly logarithmically with the amount of training data.

### Key ideas
1. **How the labels were made (Sec. 4.1, Table 2).** No power measurements were available. So the cells were shown in random order to "a recognized expert", who answered two questions: (1) is the cell functional or defective? (2) are you confident? The expert focused on defects with known power loss above 3% of initial output. Every non-confident answer was labeled "defective", with a lower weight:
   - functional and confident: label functional, weight 100%;
   - functional but not confident: label defective, weight 33%;
   - defective and confident: label defective, weight 100%;
   - defective but not confident: label defective, weight 67%.

   These four cases are the dataset's p values 0, 33%, 67% and 100% (the Table 3 column headers).
   *Like you're 5:* A teacher marks each drawing "good" or "bad" and also says "I'm sure" or "I'm not sure". The "not sure" marks count for less.
2. **Finger interruptions are deliberately NOT counted as defects (Sec. 4.1).** The power loss from finger interruptions "is typically negligible", so they were excluded. Defects that were included: microcracks, cells with electrically separated or degraded parts, short-circuited cells, open interconnects and soldering failures. The paper warns that finger interruptions are easily confused with cracks (Sec. 2), and that the CNN does not always tell them apart (Sec. 4.8).
   *Like you're 5:* A scratch on the paint of a toy car isn't "broken". A snapped wheel is. But from far away they can look alike.
3. **The split is random and stratified at the cell level (Sec. 4.1).** 25% of cells (656) are for testing and 75% (1,968) for training. "Stratified sampling was used to randomly split the samples while retaining the distribution of samples within different classes." The paper does not split by module and does not discuss cells from the same module appearing in both sets. Training classes are balanced with inverse-proportion weights c_j = S / (2 n_j) (Eq. 5).
   *Like you're 5:* Shuffle all the puzzle pieces and deal 3 of every 4 into the "practice" pile. Pieces from the same puzzle end up in both piles, so the test is a bit easier than meeting a brand-new puzzle.
4. **The CNN is a regression network, not a classifier (Sec. 3.2).**
   - Architecture: VGG-19 pretrained on ImageNet. The top fully connected layers were replaced with Global Average Pooling and two fully connected layers of 4,096 and 2,048 units.
   - Output: a single neuron that predicts the defect probability, trained with MSE loss.
   - Predictions are rounded to the nearest of the four classes for comparison with the labels. For the confusion matrices they are thresholded at 50%.
   - GAP lets the network take 300x300 input without downsampling to 224x224.

   *Like you're 5:* Instead of answering "yes/no", the robot answers with a number on a slider from 0 to 1, and we read off where the slider stops.
5. **Two-stage fine-tuning and gentle augmentation (Sec. 3.2).**
   - Stage 1: train only the new FC layers (Adam, learning rate 1e-3) with the convolutional layers frozen.
   - Stage 2: train all layers (SGD, learning rate 5e-4, momentum 0.9).
   - Mini-batches of 16, at most 100 epochs.
   - Augmentation: scale at most 2%, rotation at most ±3°, translation at most ±2%, horizontal and vertical flips, plus exact 90° rotations (because busbars can run either way).

   *Like you're 5:* First you teach only the new student at the end of the line, then you let the whole class practice together. The practice pictures are only wiggled a tiny bit, because real cells barely move.
6. **The SVM pipeline (Sec. 3.1).** The steps are: masking (optional), detect keypoints or sample on a dense grid, compute local descriptors, encode with VLAD, then classify with a linear or RBF SVM. Details:
   - VLAD encoding uses power normalization (α = 0.5), L2 normalization and PCA whitening, over five codebooks built with different random seeds.
   - Hyperparameters were chosen by grid search with inner 5-fold cross-validation, using F1 score.
   - They tried 12 feature combinations. The best was KAZE keypoints with VGG descriptors in a linear SVM, with sample weights and no masking (Sec. 4.3).
   - HOG (computed on cells downsampled to 256x256) was one of the tested features.

   *Like you're 5:* Find the interesting spots in the picture, describe each spot with a list of numbers, and add them into one summary card. Then a simple rule-maker draws a line between "good" cards and "bad" cards.
7. **Using the expert's confidence as sample weights helps (Sec. 4.2, 4.10).** "The use of the weights w leads in most cases to a higher score". Masking the background helped only a little: about 2% for VGG features, and "in most cases masking does not improve the classification accuracy".
   *Like you're 5:* Listen more to the answers the teacher was sure about.
8. **Poly is harder than mono (Sec. 4.4).** On mono the CNN and SVM are "very similar". On poly the CNN is "almost 11%" better in ROC AUC, because of "the large variety of textures among the solar cells". The t-SNE plot of CNN features (Sec. 4.7) shows:
   - definitely defective cells form one cluster for both types;
   - functional cells split by module type;
   - the 33% and 67% cells are "mixed".

   *Like you're 5:* A crack is easy to spot on a plain white wall and hard to spot on a busy patterned wallpaper.
9. **More data helps, roughly logarithmically (Sec. 4.6, Fig. 10).** They trained on 25%, 50% and 75% of the training set, each with 50 random stratified resamples. Performance "improves roughly logarithmically with respect to the number of training samples".
   *Like you're 5:* Your first 10 practice games teach you a lot. Going from 100 to 110 games teaches you much less.
10. **Class activation maps (Sec. 4.8, Fig. 12-13).** They overlay Grad-CAM++ maps from the last convolutional block (18x18x512), upscaled to 300x300. Even when the CNN gets a cell wrong, the map can "still highlight image regions which are potentially defective". The maps also show that finger interruptions are "not always clearly discerned from actual defects".
    *Like you're 5:* A heat map shows where the robot was "looking" when it made up its mind.

### Key numbers
- **Dataset (Sec. 4.1):**
  - 2,624 cells, 300x300 pixels, from 44 modules: 18 monocrystalline and 26 polycrystalline.
  - Images were taken in a manufacturing setting in a dark room.
  - Some blurry (out-of-focus) images were deliberately included.
- **Cell size (Sec. 3):** 300x300 is "derived from the median dimensions" of the cells in the original module images.
- **Labeling (Sec. 4.1, Table 2):**
  - One expert, cells shown in random order.
  - Two questions: functional or defective, and confident or not.
  - Focus on defects with power loss above 3%.
  - Weights: 100% for confident answers, 33% for unsure-functional, 67% for unsure-defective.
- **Split (Sec. 4.1, Table 3):** 75% train (1,968) and 25% test (656), random and stratified.

| Table 3 | Train 0% | 33% | 67% | 100% | Test 0% | 33% | 67% | 100% | Total |
|---|---|---|---|---|---|---|---|---|---|
| Mono | 438 | 87 | 41 | 249 | 150 | 30 | 15 | 64 | 1,074 |
| Poly | 683 | 132 | 37 | 301 | 237 | 46 | 13 | 101 | 1,550 |
| Total | 1,121 | 219 | 78 | 550 | 387 | 76 | 28 | 165 | 2,624 |

- **Headline results (Abstract; Sec. 4.10):**
  - CNN: accuracy **88.42%**, F1 **88.39%**.
  - SVM (KAZE/VGG, linear): accuracy **82.44%**, F1 **82.52%**.
- **Mono vs poly accuracy (Sec. 5):** the paper does not print separate accuracy numbers for mono and poly. It says the classifiers "perform similarly well" on mono, with a slight edge for the CNN, and that the CNN "outperforms the SVM classifier by about 6% accuracy on the more inhomogeneous polycrystalline cells".
- **ROC AUC, KAZE/VGG SVM vs CNN (Fig. 8):**

| | mono | poly | overall |
|---|---|---|---|
| SVM | 93.96 | 83.24 | 88.51 |
| CNN | 95.17 | 93.77 | 94.42 |

- **SVM features, ROC AUC of the top-4 feature combinations (Fig. 7):** mono 90.88 / 92.65 / 93.31 / 92.10; poly 82.06 / 83.29 / 84.47 / 83.55; overall 85.95 / 87.51 / 88.51 / 87.22. The best is KAZE/VGG with 88.51 overall, then KAZE/SIFT with 87.22.
- **Dense grid search (Sec. 4.2):** the best grids were VGG 65x65, SIFT 60x60 and SURF 70x70. SURF levels off at about 70% F1.
- **Confusion matrices (Fig. 9).** Rows are the true class and each row adds up to 100%. I read the row order from the rendered figure. The CNN is thresholded at 50%. The paper does not say explicitly how the 33%/67% ground truth labels were binarized for these matrices.

| | functional cells predicted functional | defective cells predicted defective |
|---|---|---|
| SVM mono | 83.8% | 87.3% |
| SVM poly | 72.8% | 72.8% |
| SVM overall | 77.5% | 78.8% |
| CNN mono | 90.3% | 82.8% |
| CNN poly | 86.1% | 86.0% |
| CNN overall | 87.9% | 84.7% |

- **CNN training (Sec. 3.2):**
  - Stage 1: Adam, learning rate 1e-3. Stage 2: SGD, learning rate 5e-4, momentum 0.9.
  - Batch 16, at most 100 epochs, 196,800 augmented samples in total.
  - Hardware and software: two GTX 1080 GPUs, Keras 2.0 with TensorFlow 1.4.
- **Runtime (Sec. 4.9, Fig. 14):**
  - Training: SVM about 30 minutes, CNN about 5 hours.
  - Test inference: CNN just under 20 s on GPU and over 12 minutes on CPU. SVM about 8 minutes on CPU.
- **t-SNE (Sec. 4.7):** perplexity 35, run on the 2,048-dimensional last hidden layer for all 656 test images.

### Warnings about label quality and evaluation (stated in the paper or directly implied)
- The ground truth comes from visual inspection by one expert, not from power measurements (Sec. 4.1).
- 33% and 67% cells sit "at the boundary of clearly distinguishable defects and non-defects", and they are mixed together in feature space (Sec. 4.7).
- Finger interruptions can be confused with cracks (Sec. 2, 4.8).
- Each cell is judged alone. Repeated patterns across a whole module, which may not affect efficiency, would need context (Sec. 4.10, limitation).
- The split is random at the cell level, so cells from the same module can be in both train and test. *The paper does not discuss this; this is our observation.* Note that the Fig. 13 caption calls the shown module one "previously not seen by the deep regression network", but the paper does not explain how that fits with the random cell-level split.

### What we use from it in our project
- **Baselines to compare against:** CNN 88.42% and SVM 82.44%. We must say clearly that their numbers come from a random cell-level split, while our block split is harder and more honest. So our numbers are not directly comparable.
- **Label handling:** the paper's mapping explains what 1/3 and 2/3 mean, so we can justify our binarization or our sample weighting. Their finding that confidence weights help supports using soft labels or weights.
- **Per-type reporting:** the paper reports results separately for mono and poly. We should do the same, because poly is harder.
- **Texture baseline:** their SVM pipeline (HOG was one of their features) is the classical counterpart to our LBP/HOG with logistic regression or SVM.
- **Fine-tuning recipe:** a two-stage fine-tune (head first, then all layers), light augmentation (±3°, ±2%, flips, 90° rotation) and class weights S/(2 n_j). These are a sensible template for our ResNet-18.
- **Data-size curve:** the "logarithmic" learning curve motivates our K = 5/10/20 few-shot experiments.
- **Grad-CAM precedent:** they used Grad-CAM++. They also warn that finger interruptions can fool the model, which is useful for our error analysis.

### Likely interview questions
1. **"How were the labels produced, and how reliable are they?"** One expert looked at each cell, in random order, and answered functional or defective plus confident or not. The four combinations became p = 0, 1/3, 2/3 and 1. There were no power measurements, and the paper reports no agreement between multiple raters. The 1/3 and 2/3 cells are borderline (Sec. 4.1, 4.7).
2. **"What accuracy did the original authors get?"** CNN (VGG-19 regression) 88.42% accuracy and F1 88.39%. SVM (KAZE/VGG) 82.44% accuracy and F1 82.52%. ROC AUC 94.42 vs 88.51 overall.
3. **"Why might your numbers be lower than theirs?"** Their split is a random, stratified, cell-level 75/25 split, so cells from the same module can appear in both train and test. Our block split keeps groups of cells apart, which is closer to deploying the model on new modules. We also use far fewer labels in the few-shot setting.
4. **"Why is poly harder?"** Poly cells have strong grain texture that can look like defects. The CNN beats the SVM by almost 11 AUC points on poly (93.77 vs 83.24) but only slightly on mono (95.17 vs 93.96) (Sec. 4.4).
5. **"Why did they use regression instead of classification?"** MSE regression with a single output lets the network predict a continuous defect likelihood while still using the uncertain labels. They round to the nearest of the four classes to compare with the ground truth (Sec. 3.2).

---

## Buerhop-Lutz et al. 2018: benchmark paper (EU PVSEC)

- **Citation:** C. Buerhop-Lutz, S. Deitsch, A. Maier, F. Gallwitz, S. Berger, B. Doll, J. Hauch, C. Camus, C. J. Brabec. "A Benchmark for Visual Identification of Defective Solar Cells in Electroluminescence Imagery." 35th European PV Solar Energy Conference and Exhibition (EU PVSEC), Brussels, 2018, pp. 1287-1289. DOI 10.4229/35thEUPVSEC20182018-5CV.3.15.
- **Links used:**
  - The publisher page https://userarea.eupvsec.org/proceedings/35th-EU-PVSEC-2018/5CV.3.15/ (abstract, plus the low-resolution preview images of pages 1 and 2 that the page shows publicly).
  - The FAU CRIS record https://cris.fau.de/publications/234083576
  - OpenAlex metadata.
  - The full PDF is behind a login on the publisher site. I found no open copy on arXiv, the FAU repository or Semantic Scholar.
- **ACCESS: abstract only, plus the publisher's public preview of pages 1-2 of 3.** I could not read page 3, which holds Table 1 (counts per category) and any results. The notes below are limited to what the abstract and those two preview pages say.

### In one paragraph
This short conference paper (3 pages) is the original announcement of the ELPV dataset as a public benchmark. It argues that most EL inspection datasets in the literature are small, cover only specific defect types and are not public, so methods cannot be compared. The authors release labeled solar cell images cut from high-resolution EL images of 44 modules (26 poly, 18 mono). The labels come from experts who answered two questions per cell: defective or functional, and sure or unsure. From those answers they derived four "conditional probabilities" of a defect: 0%, 33%, 67% and 100%. The page 2 preview mentions a classifier trained on the data that predicts defect probabilities "at an accuracy of 88.42%". That is the same number as the CNN in Deitsch 2019.

### Key ideas
1. **The motivation is a shared benchmark (p. 1, Introduction).** Collecting EL images with many kinds of degradation is expensive, because modules don't break often and artificial aging is not economical. Existing datasets are "rather small, capture only specific defect types, and are not made public", so comparing methods "is practically not possible".
   *Like you're 5:* If every kid races on a different track, you can't tell who is fastest. So someone builds one shared track for everyone.
2. **Two-question labeling (p. 2, Experimental Procedure).** A labeling interface showed one cell at a time to "the experts", who answered "(1) is the solar cell defective or functional? (2) are you sure or unsure?" The answers were turned into "a set of conditional probabilities (0%, 33%, 67%, and 100% defect likelihood)".
   *Like you're 5:* For each picture: "Is it broken?" and "Are you sure?". Two yes/no answers give four possible boxes.
3. **44 modules, both types (p. 2).** "The images were extracted from 44 different solar modules of which 26 are polycrystalline and 18 monocrystalline."
   *Like you're 5:* The pieces came from 44 different chocolate bars, some plain and some with nuts.
4. **The target defects (Abstract).** The labeled images are meant for detecting "cracks, fracture interconnects, PID, and cell quality" and for "predicting the power efficiency loss". PID means potential-induced degradation.
   *Like you're 5:* The goal is to find the kinds of damage that make the panel make less electricity.
5. **The cells must be segmented first (p. 1).** "to identify defects at the solar cell level, the EL images of solar modules must be segmented into individual solar cells first". This points to the segmentation work [4].
   *Like you're 5:* Before you can check each cookie, you have to cut the tray into separate cookies.

### Key numbers
- **Cell count in the abstract and text: 2,426** ("a dataset consisting of 2,426 solar cells"; also "2,426 different images" on p. 2 and the Fig. 1 caption).
  - **This differs from the 2,624 in the README, in Deitsch 2019 and in labels.csv.** It looks like the digits 2,624 swapped around, but the paper does not say so. If asked, quote 2,624 (the released data) and mention the discrepancy.
- 44 modules: 26 polycrystalline and 18 monocrystalline (p. 2).
- Label levels: 0%, 33%, 67% and 100% defect likelihood (p. 2).
- A classifier reached an accuracy of 88.42% (p. 2 preview; no details on those pages).
- Pages 1287-1289 (publisher page and FAU CRIS).
- Table 1 (counts per category) is on page 3, which I could not access.

### What we use from it in our project
- It is the paper to cite for the dataset (the README asks for it).
- It is an independent statement of the two-question labeling scheme and the 4-level label.
- It confirms 44 modules, 18 mono and 26 poly. That matches Deitsch 2019 and contradicts the segmentation paper.
- It gives us the "why": a shared public benchmark, which is why our results should be easy to compare with theirs.

### Likely interview questions
1. **"What is the origin of the ELPV dataset?"** It was released by ZAE Bayern and FAU Erlangen-Nürnberg as a public benchmark (EU PVSEC 2018). It contains cells from 44 EL-imaged modules, labeled by experts with 4 defect-likelihood levels.
2. **"What do 0, 1/3, 2/3 and 1 mean?"** They are derived from two expert answers: defective or functional, and sure or unsure. Both this paper and Deitsch 2019 describe it.
3. **"The benchmark paper says 2,426 cells but you have 2,624. Why?"** The released dataset (README, labels.csv) and the journal paper both say 2,624. The 2,426 in the conference abstract does not match. I can't confirm the reason from what I could access.

---

## Deitsch et al. 2021: segmentation paper (cell extraction)

- **Citation:** S. Deitsch, C. Buerhop-Lutz, E. Sovetkin, A. Steland, A. Maier, F. Gallwitz, C. Riess. "Segmentation of photovoltaic module cells in uncalibrated electroluminescence images." *Machine Vision and Applications* 32(4), 2021. DOI 10.1007/s00138-021-01191-9.
- **Link used:** arXiv preprint 1806.06530v4 (PDF), https://arxiv.org/abs/1806.06530
- **ACCESS:** full text (arXiv preprint v4). I read the method overview, the dataset section, the evaluation, the limitations and the conclusion closely. I skimmed the detailed math of the lens model.

### In one paragraph
This paper describes the algorithm that cut the ELPV cells out of the full-module EL photos. It does not need a separate camera calibration pattern. Instead it uses the straight lines that are naturally in a solar module (the borders between cells, and the busbars) to estimate lens distortion. This is the "plumbline constraint": lines that should be straight but look curved tell you how the lens bends the image.

The pipeline:
1. Find ridge-like lines with multi-scale Hessian filtering and tensor voting.
2. Fit parabolic curves to them.
3. Fit a grid and the lens distortion jointly, using RANSAC to reject bad curves.
4. Infer the module layout (rows, columns, busbar subdivisions).
5. Undistort and rectify the image with a homography and an optional affine Moving Least Squares (MLS) warp.
6. Build a mask of the "active" cell area.

It was tested on 8 hand-labeled modules (408 cells): F1 97.62%, pixel accuracy 97.80% and median weighted Jaccard index 94.47%. Its dataset section also gives a description of the four label categories in words, which is very useful.

### Key ideas
1. **Why segment at all.** Spatially normalized cells make CNN training easier. CNNs handle small shifts well, but they are "not naturally invariant" to rotation and scaling (Sec. 1). The IEC TS 60904-13 standard also asks for cell-level defect identification.
   *Like you're 5:* It's easier to compare faces if every photo is straightened and zoomed so the eyes are in the same place.
2. **No calibration pattern needed (Sec. 1, 2).** Lens distortion is estimated from the module's own grid lines (the plumbline constraint), so the camera can be moved or zoomed without recalibrating.
   *Like you're 5:* If you know a window frame is really straight, you can tell your glasses are warping things when the frame looks bent.
3. **From lines to a grid (Sec. 3.2-3.4).** Contrast is enhanced. Ridges are found with Gaussian scale-space Hessians and cleaned with tensor voting. Sub-pixel curve points are fitted with second-degree polynomials (with RANSAC). A coherent grid and the lens parameters are then estimated together.
   *Like you're 5:* First find all the faint lines, then keep only the ones that line up into a neat checkerboard.
4. **Layout inference and rectification (Sec. 3.5).** The method infers the number of rows and columns and the busbar subdivisions without knowing the layout in advance. It undistorts the image, removes perspective with a homography (DLT), and optionally fixes small misalignments with affine MLS.
   *Like you're 5:* Figure out how many squares the chocolate bar has, then flatten the photo so every square is a perfect square.
5. **The active-area mask (Sec. 3.6).** It averages the cells from a module, then applies adaptive thresholding on 25x25 patches, a 15x15 morphological opening, flood fill and a convex hull. This removes the background and busbars, which "can be incorrectly identified as cell cracks due to high similarity of their appearance".
   *Like you're 5:* Cover the stripes that are supposed to be there with tape, so you don't mistake them for cracks.
6. **The dataset description gives the label categories in words (Sec. 4.1).** The 44 modules contain 2,624 cells:
   - **715** "definitely defective" (from microcracks to completely disconnected cells, including mechanically induced cracks);
   - **106** "exhibit smaller defects that are not with certainty identifiable as completely defective";
   - **295** "feature miscellaneous surface abnormalities that are no defects";
   - **1,508** "functional without any perceivable surface abnormalities".

   These counts exactly match the p = 1, 2/3, 1/3 and 0 counts in labels.csv. So in plain words: 2/3 means "probably a small defect", and 1/3 means "looks odd but is not a defect".
   *Like you're 5:* Four boxes: "definitely broken", "maybe a small break", "a funny mark but not broken" and "perfectly fine".
7. **Limitations (Sec. 4.6).**
   - Module mounts can create false ridges.
   - Rows or columns where more than 50% of cells are disconnected (dark) are hard to segment. The authors note "human experts have problems" there too.
   - Smooth or very wide inter-cell borders can cause failures.

   *Like you're 5:* If most of the squares are black, it's hard to see where one square ends and the next begins.

### Key numbers
- **Development dataset (Sec. 4.1):**
  - 44 modules, 2,624 cells. The category counts are 715 / 106 / 295 / 1,508, as above.
  - EL images average 2,779.63 x 2,087.35 pixels (standard deviation 576.42 for width and 198.30 for height). The median is 3,152 x 2,046.
  - Images were taken "in a testing laboratory setting at different orientations and using varying camera settings". Some were cropped, scaled or rotated.
- **Mono/poly discrepancy:** Sec. 4.1 says "26 monocrystalline and 18 polycrystalline". Both Deitsch 2019 (Sec. 4.1) and the benchmark paper (p. 2) say 18 mono and 26 poly. The cell counts in labels.csv (1,074 mono and 1,550 poly; about 60 cells per module under 18/26) fit 18 mono and 26 poly. So the segmentation paper is probably the one in error, but this is my inference.
- **Test set (Sec. 4.1):**
  - 8 additional EL images ("about 15% of the dataset"), 4 mono and 4 poly, with 408 hand-labeled cells.
  - Mono: three modules of 4x9 cells and one of 6x10. All cells have 3x1 busbar segments.
  - Poly: all 6x10. Two modules have 3x1 segments and two have 4x1.
- **Exact-mask results (Table 4):**

| | precision | recall | F1 | accuracy |
|---|---|---|---|---|
| mono | 97.47% | 96.93% | 97.09% | 97.67% |
| poly | 97.49% | 98.90% | 98.19% | 97.97% |
| overall | 97.53% | 97.77% | 97.62% | 97.80% |

- **Abstract:** median weighted Jaccard index 94.47% and F1 97.62%.
- **Runtime (Sec. 4.5):** on average 1 min 6 s per high-resolution EL image on an i7-3770K CPU.
- **Parameters (Table 1), examples:** 5 octaves, 8 sublevels, tensor voting proximity 15 then 10, merge angle 5°, a 25x25 thresholding window, and a 1:1 cell aspect ratio.
- **Comparison to Sovetkin and Steland's method (PGA) (Sec. 4.3.1):** the proposed method has lower corner RMSE in all cases (Table 2). PGA is "slightly more robust but less accurate".

### What we use from it in our project
- **Why our inputs look the way they do:** cells are already rectified, undistorted and 300x300. So we only need light augmentation (small rotations, flips). Large geometric augmentation is not needed.
- **Plain-English label definitions:** p = 1/3 is "surface abnormality, not a defect" and p = 2/3 is "smaller, uncertain defect". This directly informs how we binarize. For example, treating 1/3 as functional matches this wording, even though the 2019 paper's SVM weighting treated it as low-weight "defective". We should state our choice.
- **Error-analysis hint:** busbars look like cracks, and dark disconnected cells are a known hard case. Both are things to check in our Grad-CAM maps and misclassified examples.
- **Grouping:** modules differ in layout (36-cell and 60-cell modules appear in the test set). This is another reason not to assume 60 cells per module when building our block split.

### Likely interview questions
1. **"How were the 300x300 cells produced?"** An automatic segmentation pipeline finds the grid lines in the module EL image, estimates lens distortion from them (plumbline constraint, no calibration pattern), rectifies the image and crops each cell. It scores F1 97.62% on 408 hand-labeled test cells (Table 4).
2. **"What exactly does a label of 1/3 mean?"** Per Sec. 4.1, the 295 cells in that group "feature miscellaneous surface abnormalities that are no defects". Per Deitsch 2019, they are cells the expert called functional but was not confident about.
3. **"Could segmentation errors affect your classifier?"** Possibly at the edges. The method is accurate on the test modules (pixel accuracy 97.80%). It has known failure modes: mounts, rows that are mostly dark, smooth edges (Sec. 4.6). So a few badly cropped cells are possible.
4. **"Is module identity recorded?"** No. The paper says the 2,624 cells come from 44 modules, but the released labels have no module ID.

---

## Sources
- README, labels.csv and utils.py: https://github.com/zae-bayern/elpv-dataset
- Deitsch et al. 2019 (arXiv 1807.02894v3): https://arxiv.org/abs/1807.02894
- Buerhop-Lutz et al. 2018 (publisher abstract and public page previews): https://userarea.eupvsec.org/proceedings/35th-EU-PVSEC-2018/5CV.3.15/ ; FAU CRIS: https://cris.fau.de/publications/234083576
- Deitsch et al. 2021 (arXiv 1806.06530v4): https://arxiv.org/abs/1806.06530
