# Paper notes 02: Honest evaluation and classical baselines

Project context: few-shot classification of defective vs functional solar cells in ELPV electroluminescence (EL) images. The data is 2,624 grayscale 300x300 cells, with defect probability labels 0, 1/3, 2/3, 1 and a mono/poly type. Plan: a block split that approximates a module-level split, a texture baseline (LBP/HOG + logistic regression/SVM), a fine-tuned ImageNet ResNet-18, a prototype few-shot classifier with K = 5/10/20, and error analysis.

How to read these notes:
- Numbers are copied from the source text and tagged with a section, table or figure.
- Lines marked **[our calculation]** or **[our suggestion]** are mine, not the paper's. Keep the two apart in an interview.
- None of these four sources is about solar cells or EL images. Every link to our project is our own reasoning.

---

## 1. scikit-learn "Common pitfalls and recommended practices"

- **Citation:** scikit-learn developers, "Common pitfalls and recommended practices", scikit-learn User Guide, chapter 12. The fetched page was the scikit-learn 1.10.0 docs ("stable" at time of reading).
- **Link used:** https://scikit-learn.org/stable/common_pitfalls.html
- **ACCESS: full text** (whole page read).

### In one paragraph
This page lists three ways people fool themselves when they use scikit-learn. (1) **Inconsistent preprocessing**: you transform the training data but forget to apply the same fitted transform to the test data. (2) **Data leakage**: information the model would not have at prediction time gets into training. The page's main rule is "never call `fit` on the test data." Fitting a scaler, an imputer, PCA or a feature selector on all the data counts as leakage. (3) **Controlling randomness**: how `random_state` (an integer, a `RandomState` object or `None`) changes results and cross-validation. The recommended fix for the first two is to put every step in a `Pipeline`, so that cross-validation refits every step on each training fold only.

### Key ideas

1. **Split first, then preprocess.** "Always split the data into train and test subsets first, particularly before any preprocessing steps" (sec 12.2.1). Use `fit_transform` on train and only `transform` on test. Statistics such as a mean used for normalization must come from the training subset, "not the average of all the data" (sec 12.2).
   *Like you're 5:* If you want to know whether you can guess what is in a mystery box, you can't peek inside first. Peeking even a little makes your guess look smarter than it is.

2. **Inconsistent preprocessing breaks the model.** In the example, the model is trained on standardized data but tested on raw data. Test MSE is 62.80 instead of 0.90 (sec 12.1). The model expects inputs in the same "units" it was trained on.
   *Like you're 5:* You learned to read a ruler in centimetres, and then someone hands you one in inches. Your answers will be wrong even though you know how to measure.

3. **Leakage during preprocessing, shown with feature selection.** The example has 200 samples, 10,000 random features and random binary labels, so the true accuracy is about 0.5. If `SelectKBest(k=25)` is fitted on all data before the split, accuracy is 0.76. If it is fitted on train only, accuracy is 0.5 (sec 12.2.2). The selector "saw" the test labels and picked features that happen to match them by chance.
   *Like you're 5:* A teacher picks the quiz questions after seeing which ones you already got right. You will look like a genius, but you didn't learn anything.

4. **Pipelines prevent this mistake.** `make_pipeline(SelectKBest(k=25), HistGradientBoostingClassifier(...))` gives accuracy 0.5 on the split, and `cross_val_score` on the pipeline gives "Mean accuracy: 0.43+/-0.05" (sec 12.2.2). The page says pipelines are "ideal for use in cross-validation and hyper-parameter tuning functions" (sec 12.2.1), because each fold refits every step on its own training part.
   *Like you're 5:* A recipe card makes sure you do the same steps, in the same order, every time you bake. Then you never skip or repeat a step by accident.

5. **The leakage risk is general.** The page says the risk applies to most transformations, naming `StandardScaler`, `SimpleImputer` and `PCA` (sec 12.2.2). Any step with a `fit` method learns something from the data it sees.
   *Like you're 5:* Anything that "learns" is like a sponge. If you dip it in the test water, it soaks some of that up.

6. **The type of `random_state` changes behaviour.** With an integer, repeated `fit`/`split` calls give identical results. With `None` or a `RandomState` instance, every call gives different results (sec 12.3.1). `None` is the default, and it means the global NumPy random generator.
   *Like you're 5:* An integer seed is like always shuffling the cards the exact same way. `None` is shuffling them fresh each time.

7. **Use one splitter for every model you compare.** If the CV splitter gets a `RandomState` instance, every `split` call makes new folds, so fold-by-fold comparisons of two models are invalid. The page shows LDA and GaussianNB scored on different folds (sec 12.3.2.2). The page says "For comparable fold-to-fold results in all scenarios, one should pass an integer to the CV splitter."
   *Like you're 5:* To find out who runs faster, both kids must run the same track. One on grass and one on sand is not a fair race.

8. **Robust and reproducible results.** For robust CV of randomized estimators, give the estimator a `RandomState` instance (or `None`), so that its randomness varies across folds. This also "limit[s] the temptation to treat the estimator's RNG as a hyper-parameter that can be tuned" (sec 12.3.3.2). For runs you can repeat exactly, create one `rng = np.random.RandomState(0)` at the top of the program and pass it everywhere. The page does not recommend calling `np.random.seed(0)` (sec 12.3.3.1).
   *Like you're 5:* Don't keep re-rolling the dice until you get a six and then say you're lucky.

### Key numbers / parameters
| What | Value | Where |
|---|---|---|
| Inconsistent scaling, test MSE (wrong vs right) | 62.80 vs 0.90 | sec 12.1 |
| Data for that example | `make_regression(random_state=42, n_features=1, noise=1)`, `test_size=0.4` | sec 12.1 |
| Leakage demo data | 200 samples, 10,000 features, random binary y | sec 12.2.2 |
| Accuracy with selection fitted on all data | 0.76 | sec 12.2.2 |
| Accuracy with selection fitted on train only / in a pipeline | 0.5 / 0.5 | sec 12.2.2 |
| CV of the leak-free pipeline | 0.43 +/- 0.05 | sec 12.2.2 |
| RandomForest CV with int seed vs RandomState(0) | [0.85,0.95,0.95,0.9,0.9] vs [0.9,0.95,0.95,0.9,0.9] | sec 12.3.2.1 |
| Reproducible example accuracy | 0.84 on every run | sec 12.3.3.1 |

### What we use from it in our project
- **Everything with a `fit` goes inside a pipeline.** That includes `StandardScaler` on LBP/HOG features, any PCA, and the logistic regression/SVM. For the CNN, any normalization statistics (mean/std of pixel values) are computed from training cells only, or we use the fixed ImageNet mean/std, which come from outside our data. **[our suggestion]**
- **Hyperparameters are tuned only inside the training blocks.** That covers LBP P/R, HOG cell size and SVM C. The held-out test blocks are used once, at the end. This applies the page's "never call fit on the test data" rule to model selection. **[our suggestion]**
- **Few-shot prototypes:** class prototypes are computed only from the K support images, which are drawn from the training pool. The ImageNet backbone's weights come from outside our data, so using it is not leakage. **[our suggestion]**
- **Grouped CV:** this page does not talk about groups. Our block split needs a group-aware splitter (scikit-learn has `GroupKFold`), so that a block never appears in both train and validation. That part comes from our own design, not from this page. **[our suggestion]**
- **Randomness:** use a fixed integer seed for the block/fold splitter and for few-shot episode sampling, so that every model sees the same splits. Report results over several seeds or episodes, not one lucky run. **[our suggestion, based on sec 12.3]**

### Likely interview questions
1. **"How did you make sure there was no preprocessing leakage?"** Every step with `fit` (scaler, selector, classifier) sits in a scikit-learn Pipeline that is fitted only on training data. The docs' rule is "never call fit on the test data" (sec 12.2).
2. **"Why does it matter? Isn't scaling harmless?"** The docs show a selector fitted on all data raising accuracy on pure noise from 0.5 to 0.76 (sec 12.2.2). They say the same risk applies to `StandardScaler`, `SimpleImputer` and `PCA`.
3. **"How did you pick hyperparameters?"** By cross-validation inside the training blocks only, with the pipeline refitting each step per fold. The test set was touched once.
4. **"How do you know two models were compared fairly?"** Both were evaluated on the same folds, made by a splitter with a fixed integer seed. The docs say an integer seed is needed for comparable fold-to-fold results (sec 12.3.2.2).

---

## 2. Kapoor & Narayanan, "Leakage and the Reproducibility Crisis in ML-based Science"

- **Citation:** Sayash Kapoor and Arvind Narayanan (Princeton University). "Leakage and the Reproducibility Crisis in ML-based Science." arXiv:2207.07048 (v1, July 2022). I read the arXiv version.
- **Link used:** https://arxiv.org/html/2207.07048 (full HTML, including appendices B and C).
- **ACCESS: full text** (arXiv HTML version, read in two parts covering the whole document). One caveat: the check marks in Table 1 did not survive text extraction, so I do not give per-column counts from Table 1.

### In one paragraph
The authors argue that many scientific fields that adopted machine learning report results that look much better than they really are. The main cause is **data leakage**, meaning information that would not be available in real use reaches the model during training or evaluation. They surveyed the literature and found leakage-related errors in 17 fields, affecting 329 papers (abstract). They give a taxonomy of 8 leakage types, grouped into three families: L1, no clean train/test separation; L2, illegitimate features; L3, a test set that is not drawn from the distribution of scientific interest. They propose **model info sheets**, a short set of arguments a researcher fills in to show their claim is free of each type. In a case study on civil war prediction, the papers claiming complex ML beats logistic regression all had errors. Once those were fixed, the complex models were not substantively better.

### Key ideas

1. **What leakage is and why it matters.** Leakage is when the model gets information during training or evaluation that it would not have when actually used. Evaluation numbers then look over-optimistic. The paper calls this a reproducibility problem: other researchers can't get the same performance in honest settings.
   *Like you're 5:* It's like practising for a spelling test with the answer sheet next to you. You'll score great at home and badly at school.

2. **[L1] No clean separation of training and test data.** This has four subtypes (sec 2.4):
   - **L1.1 No test set:** training and testing on the same data.
   - **L1.2 Pre-processing on training and test set:** for example, imputation or over/under-sampling on the full dataset before splitting.
   - **L1.3 Feature selection on training and test set.**
   - **L1.4 Duplicates in datasets:** the same data point appears in both training and test sets.

   *Like you're 5:* You hide a toy in one of two boxes, but you tell your friend which box first. Now their "guess" doesn't mean anything.

3. **[L2] Model uses illegitimate features.** A feature is illegitimate if it would not be available at prediction time, or if it is a proxy for the outcome (sec 2.4). The paper says spotting this needs domain knowledge, so L2 has no subtypes.
   *Like you're 5:* Guessing a present is a bike because the wrapping paper says "BIKE" on it. You didn't really figure it out.

4. **[L3] Test set is not from the distribution of scientific interest.** This has three subtypes (sec 2.4):
   - **L3.1 Temporal leakage:** test data comes from before the training data.
   - **L3.2 Nonindependence between train and test samples:** the paper's example is the same patients appearing in both sets.
   - **L3.3 Sampling bias in the test distribution:** for example spatial bias, or selection bias such as excluding borderline cases.

   *Like you're 5:* You practise catching balls thrown by your dad, and then the "test" is also your dad throwing. That doesn't show you can catch balls from anyone.

5. **Model info sheets** (sec 3.2). For each claim, the researcher writes three arguments: (L1) the test set never interacts with training during preprocessing, modelling or evaluation; (L2) each feature is legitimate; (L3) the test set matches the population the claim is about, with no selection or sampling bias. Appendix C maps each leakage type to template questions. For example, L1.4 duplicates are covered by Q10, L3.2 dependencies by Q11, preprocessing separation by Q12–13, feature selection by Q14–15, sampling bias by Q18–19, temporal windows by Q20, and feature legitimacy by Q21.
   *Like you're 5:* Before you say "I built the tallest tower," you show the grown-up you didn't stand it on a chair.

6. **Limits of model info sheets** (sec 3.4). Claims can't be verified without computational reproducibility, meaning shared code and data. A wrongly filled sheet could give false assurance. Filling one in needs ML expertise.
   *Like you're 5:* A checklist saying "I brushed my teeth" helps, but mom still might want to look.

7. **Civil war case study: leakage made complex models look better** (sec 4, appendix B). Of 12 papers that shared code and data, 4 had errors. These were exactly the 4 claiming complex ML beat logistic regression. After correction, the complex models were not substantively better than logistic regression. Example: in Muchlinski et al., imputing missing values on train and test together (L1.2) gave AUC 0.95. Fixing it dropped the AUC to 0.64 (appendix B.2, Table A1).
   *Like you're 5:* A fancy new bike looked faster than the old one only because it had been rolling downhill. On flat ground they're the same.

8. **No uncertainty means weak claims.** 9 of the 12 papers had no significance tests or uncertainty quantification (sec 4, Finding 2). In one paper the test set had only 11 positive cases (civil war onsets). Its reported AUC of 0.85 had a bootstrapped 95% CI of about 0.66–0.95 (appendix B.6 / sec 4).
   *Like you're 5:* Flipping a coin 3 times and getting 3 heads doesn't prove the coin is magic. You need many more flips.

9. **Temporal data and k-fold CV.** In Wang (2019), k-fold CV was used on time-ordered data. The authors note this can leak across the split (appendix B.4).
   *Like you're 5:* You can't use tomorrow's weather report to "predict" today's weather.

### Key numbers / parameters
| What | Value | Where |
|---|---|---|
| Fields with leakage-related errors | 17 | abstract |
| Papers affected | 329 | abstract |
| Leakage types in taxonomy | 8 (L1.1–L1.4, L2, L3.1–L3.3) | sec 2.4 |
| Surveyed papers in Table 1 | 20 rows across 17 fields | sec 1, Table 1 |
| Civil war: search results | 124 papers (2016 to May 2021) | sec 4 / app. B.1 |
| Civil war: papers analysed | 12 (shared code + data) | sec 4 / app. B.1 |
| Papers with errors | 4 of 12 | sec 4 |
| Papers with no significance tests / uncertainty | 9 of 12 | sec 4 |
| Muchlinski AUC before vs after fixing imputation | 0.95 vs 0.64 | app. B.2, Table A1 |
| Colaresi & Mahmood AUC before vs after | 0.91 vs 0.75 | app. B.3, Table A2 |
| Wang (2019) AUC gap (complex vs LR) before vs after | 0.14 vs 0.01 | sec 4 |
| Blair & Sambanis test positives / AUC / 95% CI | 11 / 0.85 / ~0.66–0.95 | sec 4, app. B.6 |

### What we use from it in our project
Mapping the taxonomy to ELPV (all **[our reasoning]**):
- **L3.2 Nonindependence (our biggest risk).** Cells from the same physical module share the same manufacturing batch, the same EL camera shot and lighting, and similar wafer texture. A random cell-level split puts sibling cells in train and test, which is close to the paper's "same patient in train and test" example. That is why we use a **block split** of consecutive files, which approximates a module-level split (module IDs are not given). We must say openly that this is an *approximation*. If the file order is not truly module-by-module, some leakage may remain.
- **L1.4 Duplicates / near-duplicates.** We should check for identical or near-identical cells across the split, for example by hashing images or using small feature distances. Report what we find.
- **L1.2 Preprocessing.** Feature scaling, PCA and any pixel normalization statistics are fitted on training data only (see the scikit-learn notes above). Any oversampling or class weighting for imbalance is done only inside training folds.
- **L1.3 Feature selection / hyperparameter selection.** LBP P/R, HOG settings, SVM C and the few-shot K are chosen on training blocks, never on the test set.
- **L2 Illegitimate features.** File index or filename order should never be a feature. Cell type (mono/poly) is legitimate to know at inspection time, but it can act as a shortcut if defect rates differ by type. We should report results per type. Image-border artifacts or camera-specific brightness could be proxies for a module, so check error analysis for them.
- **L3.3 Sampling bias, including excluding borderline cases.** The paper names "excluding borderline cases" as selection bias. If we drop the 1/3 and 2/3 labels to make a clean binary problem, the test set becomes easier than real inspection. Options: (a) map them with a stated rule, such as >=0.5 = defective, or (b) report results with and without them. Either way, say clearly what we did.
- **L3.1 Temporal.** We have no capture dates, so we can't check this. Say so.
- **Uncertainty.** Few-shot results vary a lot with which K examples are chosen. Report the mean and a 95% interval over many episodes and several block-split seeds, not a single number. This follows the paper's point that 9 of 12 papers reported no uncertainty.
- **Model info sheet.** Write a one-page sheet for our project answering the L1/L2/L3 arguments. It's a strong thing to bring to the interview.

### Likely interview questions
1. **"What is data leakage? Give the categories."** Information unavailable at real prediction time reaches the model. There are three families: L1, no clean train/test separation (no test set, shared preprocessing, shared feature selection, duplicates); L2, illegitimate features; L3, a test set not from the target distribution (temporal, nonindependence, sampling bias) (sec 2.4).
2. **"Why not just do a random split of the 2,624 cells?"** Cells from the same module are not independent. This is the paper's L3.2 nonindependence, like the same patient in train and test. A random split would likely overstate how well we generalize to new modules.
3. **"Does your block split fully solve it?"** No. It only approximates a module split, because module IDs aren't given. We assume files are stored module by module. We state this as a limitation.
4. **"Why report confidence intervals?"** The paper found 9 of 12 civil war papers gave no uncertainty. One headline AUC of 0.85 had a 95% CI of about 0.66–0.95 because there were only 11 positive test cases. Few-shot results with K = 5 are similarly noisy.
5. **"What is a model info sheet?"** A template proposed in sec 3 where the researcher argues, for each claim, that (L1) train/test are cleanly separated, (L2) each feature is legitimate and (L3) the test set matches the target population.

---

## 3. Ojala, Pietikäinen, Mäenpää — LBP (TPAMI 2002)

- **Citation:** T. Ojala, M. Pietikäinen, T. Mäenpää. "Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns." *IEEE Trans. Pattern Analysis and Machine Intelligence*, 24(7):971–987, July 2002. DOI: 10.1109/TPAMI.2002.1017623.
- **Links used:**
  - The authors' University of Oulu group page PDF, via the Internet Archive's copy: https://web.archive.org/web/2015/http://www.ee.oulu.fi/mvg/files/pdf/pdf_94.pdf. The live Oulu server refused the connection. The PDF has the full 17 pages with the journal header.
  - scikit-image docs (v0.26.0): https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.local_binary_pattern
  - Semantic Scholar lists no open-access PDF for this DOI.
- **ACCESS: full text.** The extracted text garbled the math symbols (the font encoding was lost). I recovered numbers from the text with care, and the formulas below are written from the text's definitions. Table 2/3/4 cell values were not readable; I only use numbers that appear in the running text.

### In one paragraph
The paper introduces a simple texture descriptor called the **Local Binary Pattern (LBP)**. Around each pixel, take P neighbours spaced evenly on a circle of radius R. Write 1 for a neighbour at least as bright as the centre pixel and 0 for a darker one. Read the bits as a number. The histogram of these numbers over an image region is the texture feature. Because only "brighter or darker" is kept, the code does not change under any monotonic change of gray levels, for example overall brightness or contrast changes (sec 2.1). Rotation invariance comes from rotating the bit pattern to its minimum value (sec 2.2). The key finding is that a few **"uniform"** patterns, those with at most two 0/1 transitions around the circle, make up most of the texture. Keeping those and putting everything else into one bin gives the `riu2` operator with only P+2 output labels (sec 2.3). An optional rotation-invariant local variance, **VAR**, adds contrast information (sec 2.4). Combining several (P, R) settings gives multiresolution analysis (sec 2.6). The paper tests on rotated Brodatz textures and on Outex textures under different illuminants (sec 3).

### Key ideas

1. **Circular neighbourhood (P, R).** P points are spaced evenly on a circle of radius R around the centre pixel. Neighbours that fall between pixels get their values by interpolation (sec 2, Fig. 1). P sets the angular resolution and R sets the spatial scale.
   *Like you're 5:* Stand in the middle and look at P friends standing in a ring around you, R steps away.

2. **Thresholding at the centre gives gray-scale invariance.** Each neighbour gets s(g_p − g_c) = 1 if g_p ≥ g_c, else 0. The bits are weighted by 2^p and summed into the code LBP_{P,R} (sec 2.1, eqs. 5–7). Only the *sign* of each difference is kept, so the output doesn't change "as long as the order of the gray values in the image stays the same."
   *Like you're 5:* For each friend, you only say "taller than me" or "shorter than me." If everyone stands on a box, all the answers stay the same.

3. **Rotation invariance by minimum rotation.** Rotating the image shifts the bits around the circle. LBP^ri is defined as the minimum value over all circular bit-shifts of the code (sec 2.2, eq. 8). For P = 8 this gives 36 unique rotation-invariant patterns (sec 2.2, Fig. 2).
   *Like you're 5:* A necklace of black and white beads is the same necklace however you turn it, so you always start reading from the same "smallest" spot.

4. **"Uniform" patterns.** The uniformity measure U counts the 0/1 transitions around the circle. Patterns with U ≤ 2 are called "uniform." Examples are a bright spot, a flat area or dark spot, and edges or curves (sec 2.3). These uniform patterns "provide the vast majority, sometimes over 90 percent," of patterns in the tested textures (sec 1, sec 2.3).
   *Like you're 5:* Most of a picture is made of simple things like edges, corners and spots, not messy confetti.

5. **The riu2 operator.** Each uniform pattern is labelled by its number of 1-bits (0..P). All non-uniform patterns share one extra label, P+1. So there are exactly P+1 uniform patterns and **P+2 output values**, built with a lookup table of 2^P entries (sec 2.3, eq. 9). Non-uniform patterns are too rare for their frequencies to be estimated reliably, which is why merging them helps (sec 2.3).
   *Like you're 5:* You keep separate boxes for your favourite toys and throw all the odd bits into one "other" box.

6. **VAR, a contrast measure.** VAR_{P,R} is the variance of the P neighbour values around their mean (sec 2.4, eq. 11). It is rotation invariant but *not* gray-scale invariant. LBP measures spatial pattern and VAR measures contrast, so the paper calls them complementary. VAR is continuous, so it is binned using cut values computed from the training data (sec 2.5).
   *Like you're 5:* LBP says what shape the bumps are. VAR says how bumpy they are.

7. **Classifying with histograms.** A sample histogram is compared with each class model histogram using a log-likelihood (G-statistic-based) dissimilarity, and the sample goes to the most likely class (sec 2.5, eqs. 12–13). This is a nonparametric approach. Rule of thumb: about 10 entries per histogram bin on average (sec 2.5).
   *Like you're 5:* You compare your bag of sweets with your friends' bags and say you match the friend whose bag looks most like yours.

8. **Multiresolution.** Use (P, R) = (8,1), (16,2), (24,3), and add the dissimilarities of the separate operators (sec 2.6, sec 3). The authors call these three "a reasonable starting point… but there is no guarantee that they produce the optimal operator for a given task" (sec 3.2.2). They suggest choosing operators by cross-validation on the training data.
   *Like you're 5:* Look at a carpet up close, from a step back and from across the room. Each view tells you something different.

9. **Rotation-invariant patterns throw away orientation.** The paper notes that a rotation-variant LBP_{8,1} scored 99.4% when classifying the reference (unrotated) Outex textures, but the rotation-invariant uniform version scored 93.2% (sec 3.2.1). If orientation carries useful information, rotation invariance costs accuracy.
   *Like you're 5:* If you're told to ignore which way the arrows point, you can't tell "left" signs from "right" signs any more.

### Key numbers / parameters
| What | Value | Where |
|---|---|---|
| (P, R) settings used | (8,1), (16,2), (24,3) | sec 3 intro, sec 3.2.2 |
| Rotation-invariant patterns for P = 8 (LBP^ri) | 36 | sec 2.2, Fig. 2 |
| Uniform definition | U ≤ 2 transitions | sec 2.3 |
| Number of uniform patterns | P + 1 | sec 2.3 |
| riu2 output labels | P + 2 (non-uniform → label P+1) | sec 2.3, eq. 9 |
| Lookup table size | 2^P entries (P = 24 needs 16 MB) | sec 2.3 |
| Angular quantization | 360°/P (45° for P = 8) | sec 2.3 |
| P = 16: uniform patterns kept | 17 of 243 rotation-invariant patterns (~7%) | sec 3 intro |
| Exp. 1: uniform share for (8,1) | 76.6%–91.8%, mean 87.2% | sec 3, Table 1 |
| Exp. 1: uniform share for (16,2) | 50.9%–76.4%, mean 66.9% | sec 3, Table 1 |
| Exp. 2: uniform share for (8,1) | 82.4%–93.3%, mean 89.7% | sec 3, Table 1 |
| Exp. 2: uniform share for (16,2) | 57.6%–79.6%, mean 70.7% | sec 3, Table 1 |
| Exp. 1 data | 16 Brodatz classes; test set 672 samples (original setup); 1,008 samples (one-angle training) | sec 3.1.1–3.1.2 |
| Porter & Canagarajah best (wavelet) on Exp. 1 | 95.8% | sec 3.1.1 |
| Exp. 2 (Outex_TC_00010) | 24 classes, 480 models, 3,840 test samples | sec 3.2.2 |
| Best single operator, Outex_TC_00010 | LBP^riu2_{24,3}: 94.6% | sec 3.2.2 |
| Best joint LBP/VAR, Outex_TC_00010 | LBP^riu2_{24,3}/VAR_{24,3}: 97.8% | sec 3.2.2 |
| Best multiresolution, Outex_TC_00010 | (8,1)+(24,3) joint: 97.9% | sec 3.2.2 |
| Search over 189 operators (P = 4..24, R = 1.0..5.0) | best 97.2% with LBP^riu2_{22,4}; 32 of 189 beat 94.6% | sec 3.2.2 |
| Wavelet comparison on Outex_TC_00010 | 80.4% | sec 3.2.3 |
| Outex sample normalization | each 128x128 sample normalized to mean 128, std 20 | sec 3.2.1 |
| Histogram rule of thumb | ~10 entries per bin on average | sec 2.5 |

scikit-image `local_binary_pattern(image, P, R, method='default')` (docs v0.26.0):
- `'default'`: original LBP, gray-scale invariant, not rotation invariant.
- `'ror'`: gray-scale and rotation invariant.
- `'uniform'`: gray-scale and rotation invariant uniform patterns, citing Ojala 2002. This is the riu2 operator.
- `'nri_uniform'`: uniform patterns but not rotation invariant (Ahonen et al.).
- `'var'`: local variance, rotation invariant but not gray-scale invariant.
- It returns an (M, N) LBP image, not a histogram. You build the histogram yourself.
- The docs do not state the output value range per method. Check with `np.unique` before choosing histogram bins. Following the paper, `'uniform'` should give P+2 distinct values. **[verify in code]**

### What we use from it in our project
- **Starting setting [our suggestion]:** `method='uniform'` with (P, R) = (8,1), (16,2), (24,3), as the paper recommends. Compute a normalized histogram per cell and concatenate them. That gives 10 + 18 + 26 = **54 features** **[our calculation from P+2]**. Feed this into `StandardScaler` → logistic regression or SVM, inside a pipeline.
- **Why LBP suits EL images [our reasoning]:** EL brightness varies between modules and cells (current, exposure). LBP's invariance to monotonic gray-level changes (sec 2.1) means overall brightness differences should not change the code. Cracks, dark spots and finger interruptions are local micro-structures like the spots and edges the uniform patterns detect.
- **Rotation caution [our reasoning]:** EL cells have strong oriented structures (busbars, fingers), and cracks also have orientations. The paper itself shows rotation invariance can cost accuracy on unrotated data (99.4% vs 93.2%, sec 3.2.1). Try `'nri_uniform'` as well and pick by CV inside training blocks.
- **Contrast [our suggestion]:** optionally add a VAR histogram. Bin edges must be computed from **training data only** (the paper derives bins from the model images, sec 2.5), which links back to the leakage notes.
- **Differences from the paper to state honestly:** the paper uses a log-likelihood nearest-model classifier and texture datasets, not solar cells. We use LR/SVM on a binary defect task. The paper's numbers are not expected results for our task.
- **Spatial pooling [our suggestion]:** a single global histogram loses *where* the defect is. A simple extension is histograms over a grid of sub-regions (e.g., 3x3). Treat that as our own variant, not part of this paper.

### Likely interview questions
1. **"How does LBP work?"** For each pixel, compare P circle neighbours at radius R with the centre. Write 1 for a neighbour ≥ centre and 0 otherwise. Read the bits as a number. The feature is the histogram of codes over the region (sec 2.1).
2. **"What is a uniform pattern, and why use them?"** A pattern with at most 2 circular 0/1 transitions (sec 2.3). There are P+1 of them, plus one bin for all the rest, so P+2 bins. They cover most of the pattern data, e.g. a mean of 87.2% for (8,1) in Experiment 1 (Table 1). Rare non-uniform patterns give noisy histogram estimates.
3. **"Why is LBP robust to lighting?"** It keeps only the sign of neighbour-minus-centre differences. So it is invariant to any monotonic gray-scale transformation (sec 2.1). It is not invariant to uneven, non-monotonic local changes, and the paper's Outex results got clearly worse under a different illuminant (sec 3.2.2, Table 6).
4. **"Why P=8,R=1 / 16,2 / 24,3?"** These are the paper's suggested starting combinations. The paper says they are not guaranteed optimal and suggests choosing by cross-validation on training data (sec 3.2.2). In their own search, 32 of 189 other (P, R) settings beat the (24,3) score.
5. **"Did you use rotation-invariant LBP? Is that right for solar cells?"** The paper shows rotation invariance discards orientation information (99.4% → 93.2% on unrotated reference textures, sec 3.2.1). EL cells are captured in a fixed orientation, so we compare `uniform` vs `nri_uniform` using training-block CV.

---

## 4. Dalal & Triggs — Histograms of Oriented Gradients (CVPR 2005)

- **Citation:** N. Dalal and B. Triggs. "Histograms of Oriented Gradients for Human Detection." *CVPR 2005*. DOI: 10.1109/CVPR.2005.177.
- **Links used:**
  - The HAL open archive record is inria-00548512 (https://hal.science/inria-00548512). The HAL file download was blocked by HAL's bot protection when fetched automatically.
  - Full text read from a copy hosted on a Princeton University course page: https://www.cs.princeton.edu/courses/archive/fall19/cos429/papers/Dalal-cvpr05.pdf. This is the 8-page author version with INRIA affiliations.
  - scikit-image `hog` docs (v0.26.0): https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.hog
- **ACCESS: full text.** A few Greek letters, such as σ, were lost in extraction, but the values around them were readable.

### In one paragraph
The paper asks which image features work best for detecting people, using a linear SVM as the classifier throughout. Their answer is the **Histogram of Oriented Gradients (HOG)**. Compute image gradients, split the window into small **cells**, and build a histogram of gradient orientations in each cell, with votes weighted by gradient magnitude. Then group cells into larger, **overlapping blocks** and contrast-normalize each block. Concatenate everything into one long vector. They study every design choice and conclude that "fine-scale gradients, fine orientation binning, relatively coarse spatial binning, and high-quality local contrast normalization in overlapping descriptor blocks are all important" (abstract, sec 7). HOG greatly beat Haar wavelets, PCA-SIFT and shape contexts. It gave near-perfect results on the MIT pedestrian set, so they built the harder INRIA person dataset (sec 4, sec 5).

### Key ideas

1. **Gradients describe shape.** "Local object appearance and shape can often be characterized rather well by the distribution of local intensity gradients or edge directions, even without precise knowledge of the corresponding gradient or edge positions" (sec 3). HOG records which edge directions appear in each small area.
   *Like you're 5:* You can recognise a drawing of a house from the directions of its lines, the slanted roof and the straight walls, even if it's a bit wobbly.

2. **The simplest gradient filter works best.** The centred 1-D mask [-1, 0, 1] with no smoothing (σ = 0) was best. Smoothing hurt: going from σ = 0 to σ = 2 dropped recall from 89% to 80% at 10^-4 FPPW (sec 6.2). Larger masks, such as cubic-corrected, 2x2 diagonal or uncentred [-1, 1], were 1–1.5% worse.
   *Like you're 5:* If you blur your glasses, you can't see the sharp edges of the letters any more.

3. **Orientation binning in cells.** Each pixel votes for an orientation bin, weighted by its gradient magnitude. Votes are spread bilinearly between neighbouring bins and positions. Performance improves up to about **9 bins over 0–180°** ("unsigned"). Using signed 0–360° gradients decreased performance for people, but the paper notes that sign "does help substantially" for some other objects such as cars and motorbikes (sec 6.3, Fig. 4b).
   *Like you're 5:* In each little square you count how many lines point each way, like sorting sticks into 9 piles by direction.

4. **Blocks and local contrast normalization are essential.** Groups of cells (blocks) are normalized together so that lighting and contrast changes cancel out. L2-Hys, L2-norm and L1-sqrt performed about equally. L1-norm was 5% worse, and **no normalization was 27% worse** at 10^-4 FPPW (sec 6.4, Fig. 4c). L2-Hys means L2-normalize, clip values at 0.2, then renormalize.
   *Like you're 5:* Looking at a photo in bright sun or in shade, you adjust your eyes so you see the same shapes.

5. **Overlapping blocks help.** Each cell is normalized several times, once per block it belongs to. Moving from no overlap (stride 16) to stride 4 improved performance by 4% at 10^-4 FPPW (sec 6.4, Fig. 4d). In the default detector, each cell appears 4 times, and this "redundant" information raised performance from 84% to 89% at 10^-4 FPPW (sec 6.7).
   *Like you're 5:* Asking several friends to check your homework catches more mistakes than asking just one.

6. **Cell and block size.** 6–8 pixel cells did best whatever the block size. The paper notes this is about the width of a human limb in their images. 2x2 and 3x3 cell blocks worked best. The best combination was **3x3 blocks of 6x6 cells, with a 10.4% miss rate** at 10^-4 FPPW (sec 6.4, Fig. 5). Blocks that are too big lose local adaptivity, and 1x1 blocks lose spatial information.
   *Like you're 5:* Your counting squares should be about the size of the thing you're looking for, not tiny like ants and not huge like the whole page.

7. **Context and classifier.** The 64x128 window includes about 16 pixels of margin around the person. Cutting the margin to 8 pixels (48x112 window) lost 6% at 10^-4 FPPW (sec 6.5). The default classifier is a soft linear SVM with C = 0.01, trained with SVMLight. A Gaussian kernel SVM improved results by about 3% but ran much slower (sec 6.6).
   *Like you're 5:* It's easier to spot a person if you can see a bit of the floor and wall around them.

8. **Gray vs colour.** Gamma and colour normalization had only a modest effect. Restricting to grayscale cost 1.5% at 10^-4 FPPW. Square-root gamma helped by 1% and log compression hurt by 2% (sec 6.1).
   *Like you're 5:* Black-and-white pictures still show the shapes almost as well as colour ones.

9. **Evaluation metric.** They report DET curves (miss rate vs false positives per window, FPPW) on log-log axes. Their reference point is the miss rate at 10^-4 FPPW, which they call "arbitrary but no more so than, e.g. Area Under ROC" (sec 4). They also note that a comparison with MIT's published results is not exact, because the train/test division was unknown (sec 5). That is an honest-evaluation point too.
   *Like you're 5:* You count how many people you missed and how many times you shouted "person!" at a lamp post.

### Key numbers / parameters
| What | Value | Where |
|---|---|---|
| Default detector | RGB, no gamma; [-1,0,1] filter, no smoothing; 9 bins over 0–180°; 16x16-pixel blocks of four 8x8-pixel cells; Gaussian spatial window σ = 8 px; L2-Hys; block stride 8 px (4-fold cell coverage); 64x128 window; linear SVM | sec 6 (intro) |
| Gaussian block window | σ = 0.5 × block width, +1% | sec 6.4 |
| L2-Hys clip value | 0.2 | sec 6.4 |
| Normalization results at 10^-4 FPPW | L2-Hys ≈ L2 ≈ L1-sqrt; L1 −5%; none −27% | sec 6.4, Fig. 4c |
| Best cell/block size | 3x3 blocks of 6x6 cells, 10.4% miss rate | sec 6.4, Fig. 5 |
| Good cell widths | 6–8 pixels | sec 6.4 |
| Overlap (stride 16 → 4) | +4% at 10^-4 FPPW | sec 6.4, Fig. 4d |
| Redundant normalization | 84% → 89% at 10^-4 FPPW | sec 6.7 |
| Smoothing σ 0 → 2 | recall 89% → 80% | sec 6.2 |
| Grayscale only | −1.5% | sec 6.1 |
| Binary edge voting instead of magnitude | −5% | sec 6.3 |
| No orientation info (shape-context style) | −33% | sec 5 |
| SVM | linear, C = 0.01; Gaussian kernel +~3% | sec 6.6 |
| MIT data | 509 training + 200 test images (plus reflections) | sec 4 |
| INRIA data | 1,805 64x128 images; 1,239 positive training (2,478 with reflections); 12,180 initial negative patches from 1,218 person-free photos | sec 4 |
| Hard-negative retraining | +5% at 10^-4 FPPW | sec 4 |

scikit-image `hog(image, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(3, 3), block_norm='L2-Hys', visualize=False, transform_sqrt=False, feature_vector=True, *, channel_axis=None)` (docs v0.26.0):
- The docs list differences from the paper: (I) 3x3-cell blocks instead of the paper's 2x2; (II) no Gaussian smoothing within cells (the paper used σ = 8 px); (III) a note saying "L1 block normalization is used (L2-Hys in the paper)."
- Point (III) conflicts with the documented default `block_norm='L2-Hys'`. **Always pass `block_norm` explicitly** so there is no doubt.
- `channel_axis=None` means a grayscale image, which is what we have.

### What we use from it in our project
- **Starting setting [our suggestion]:** `orientations=9`, `block_norm='L2-Hys'` (set explicitly), `cells_per_block=(2, 2)` (the paper's default) or `(3, 3)` (the paper's best and skimage's default), and `transform_sqrt=False` at first. Feed the result into `StandardScaler` → linear SVM / logistic regression in a pipeline, and tune C by training-block CV. The paper's C = 0.01 was for its data, so use it only as one point in the search grid.
- **Cell size must be re-chosen for our images [our reasoning].** The paper's 6–8 px matched human limb width in 64x128 windows. In 300x300 EL cells, the useful structures (crack width and length, finger spacing, dark regions) have different sizes. Try `pixels_per_cell` of 8, 16 and 24, maybe after downsizing images. Pick by CV on training blocks only.
- **Feature size [our calculation]:** at 300x300 with 8x8 cells there are 37x37 cells. With 2x2 blocks at a 1-cell stride that gives 36x36 blocks × 4 cells × 9 bins = 46,656 features. With 3x3 blocks it gives 35x35 × 81 = 99,225. That is very large compared with ~2,600 images, and especially with K = 5–20 few-shot examples. Use larger cells or downsampling, and strong regularization.
- **Unsigned 0–180° is the starting choice.** The paper found it better for people, but notes sign can help for other objects. Cracks have no meaningful "sign" of contrast direction, so unsigned seems reasonable. This is **[our reasoning]**; check it with CV.
- **Normalization matters.** EL cells vary in brightness, and HOG's block normalization (−27% without it in the paper) is the part that handles that.
- **Honest comparison point:** the paper's own remark that the MIT comparison was not exact because the train/test division was unknown (sec 5) supports reporting our split method precisely.

### Likely interview questions
1. **"Explain HOG step by step."** (1) Optional gamma/colour normalization. (2) Gradients with [-1,0,1]. (3) In each cell, a magnitude-weighted histogram of 9 unsigned orientation bins. (4) Group cells into overlapping blocks and normalize each block (L2-Hys). (5) Concatenate all blocks into one vector for a linear SVM (sec 3, Fig. 1).
2. **"Why normalize in blocks, and why overlap?"** Gradient strength varies with lighting and contrast. In the paper, no normalization cost 27% (sec 6.4), and overlapping blocks improved results from 84% to 89% (sec 6.7), because each cell gets normalized against several neighbourhoods.
3. **"Why 9 bins and 0–180°?"** Performance increased up to about 9 unsigned bins and then flattened. Signed gradients were worse for people, but the paper says sign helps for some objects such as cars and motorbikes (sec 6.3).
4. **"How did you choose the cell size?"** The paper's 6–8 px was tied to limb width in 64x128 people images (sec 6.4). For EL cells we tuned `pixels_per_cell` by CV inside training blocks, because the defect scale differs.
5. **"Is skimage's hog identical to the paper?"** No. The docs list differences: 3x3-cell blocks by default, no Gaussian window within cells, and a normalization note that conflicts with the `L2-Hys` default. So we set `block_norm` explicitly.

---

## Sources accessed (summary)
| Source | Access | URL used |
|---|---|---|
| scikit-learn common pitfalls | full text | https://scikit-learn.org/stable/common_pitfalls.html |
| Kapoor & Narayanan 2022 | full text (arXiv HTML) | https://arxiv.org/html/2207.07048 |
| Ojala et al. 2002 | full text (authors' Oulu page via Internet Archive; math symbols garbled in extraction) | https://web.archive.org/web/2015/http://www.ee.oulu.fi/mvg/files/pdf/pdf_94.pdf |
| scikit-image LBP + HOG docs | full text (v0.26.0) | https://scikit-image.org/docs/stable/api/skimage.feature.html |
| Dalal & Triggs 2005 | full text (university course-hosted copy; HAL record inria-00548512 blocked automated download) | https://www.cs.princeton.edu/courses/archive/fall19/cos429/papers/Dalal-cvpr05.pdf |
