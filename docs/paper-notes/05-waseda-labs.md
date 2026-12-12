# Waseda IPS lab papers: study notes (Hu, Fujimura, Ieiri)

Prepared 2026-12-11. Sources: OpenAlex, Crossref, Semantic Scholar metadata, Springer landing pages, and publisher open-access PDFs. No shadow libraries were used.

**How to read the ACCESS line**
- **full text**: I read the whole published paper.
- **abstract only**: I read only the official abstract. Notes stay strictly inside the abstract.
- **metadata only**: I could not get even an abstract. Only the title, authors and venue are known. Do not describe the method in an interview beyond what the title says.

**Important access caveat.** Three papers are listed as open access (IET Computer Vision #3, IJEPES #9, and the KBS accepted manuscript #6c), but the publisher sites (Wiley, ScienceDirect) blocked automated download with a bot check. I did not bypass that. Those papers are therefore marked "abstract only" or "metadata only" here, even though you can open the full text yourself in a normal browser using the links given. **Read them yourself before the interview.**

**Author-order convention (Japanese and Chinese engineering labs, as a general rule).** The first author usually did most of the work (often a PhD student). The last author is usually the supervising professor. Middle authors helped. The corresponding author is the contact person, often the senior author. Treat this as a hint, not a fact about any single paper.

---

## 1. DGFN: Denoised generative fusion networks (Hu, 2025)

- **Citation:** Wu J, Chen J, Luo J, Yu W, Hu J, Li H. "Denoised generative fusion networks for noise-robust few-shot image classification." *Complex & Intelligent Systems* 12:58 (2026 volume; published online 2 Dec 2025).
- **DOI:** https://doi.org/10.1007/s40747-025-02178-z
- **Authors and affiliations:**
  1. Jiaying Wu: College of Computer Engineering, Jiangsu Ocean University, China
  2. Jingyu Chen: Jiangsu Ocean University
  3. Jia Luo: College of Economics and Management, Beijing University of Technology (**corresponding author**)
  4. Wenqian Yu: Graduate School of IPS, Waseda University
  5. **Jinglu Hu: Graduate School of IPS, Waseda University** ← Waseda professor
  6. Hui Li: Jiangsu Ocean University
- **Hu's position:** 5th of 6 (middle, second-to-last). The first author, Jiaying Wu, wrote papers 3, 6a and 6c as Hu's Waseda co-author. She is now at Jiangsu Ocean University. The corresponding author is Jia Luo. So this looks like a collaboration led from China, with Hu as a co-author. It is probably not a project run inside Hu's lab.
- **ACCESS:** full text (gold open access, CC BY-NC-ND). PDF: https://link.springer.com/content/pdf/10.1007/s40747-025-02178-z.pdf

### In one paragraph
In few-shot classification, one wrong label among a few support images can badly shift the class prototype. DGFN deals with this in three steps, all in feature space, with features from a pretrained WideResNet-28-10.
1. **Clean the support set.** A "hybrid" score mixes a mean/Gaussian-based likelihood with a robust median-based estimate. Samples that do not represent their class are dropped.
2. **Fill the gaps.** A conditional VAE (cVAE) generates synthetic features for each class from the cleaned samples.
3. **Fuse.** Real and generated samples are re-scored against a recomputed class centre. The best K are kept, and a standard prototypical network classifies the queries.

The paper tests four kinds of synthetic label noise on miniImageNet, plus clean benchmarks (miniImageNet, tieredImageNet, CIFAR-FS, CUB).

### Key ideas
1. **Label noise matters more when data is scarce.** The paper argues that with only K images per class, one mislabeled image can move the decision boundary. Robust methods built for big datasets rely on statistics that break down at this scale. Fig. 2 of the paper shows accuracy dropping as the noise ratio rises.
   *Like you're 5:* If you learn what "dog" looks like from 5 photos and one of them is really a cat, your idea of "dog" gets weird. If you learn from 5,000 photos, one cat hardly matters.
2. **Hybrid mean + median scoring to select representative samples.** Each class is modelled as a Gaussian (mean and covariance), which gives a likelihood for each sample. Separately, a robust "median" point is found by an iterative Newton-style update (Eqs. 4-8). The two scores are blended with a weight (0.8 for 1-shot, 0.3 for 5-shot), and samples below a threshold are removed (Eqs. 9-10). The paper says the mean is efficient on clean data and the median resists outliers.
   *Like you're 5:* To find the "typical" height in a class, the average gets pulled up by one very tall kid. The middle kid in a line-up does not. DGFN asks both and mixes their answers.
3. **A conditional VAE generates features, not images.** A cVAE is trained (on the base set, per the method section) to produce new feature vectors conditioned on a class embedding. It is then fed the cleaned samples to create extra class-consistent features (Eqs. 11-13). The cVAE runs only during meta-training, so inference costs nothing extra.
   *Like you're 5:* After throwing out the bad photos you have fewer left, so you ask an artist who has seen many dogs to draw a few more dogs that look like your good ones.
4. **A fusion step selects the final support set.** After cleaning and generating, the class centre is recomputed. Every real and synthetic sample is scored by a mix of cosine and Euclidean distance to the new centre, and the top K are kept (Eqs. 14-15). Classification then uses an ordinary prototypical network.
   *Like you're 5:* You put the real and drawn pictures in one pile and keep only the ones that look most like the "average dog", then use those to decide.
5. **Four types of synthetic noise.** Uniform noise (random label flips), class-dependent noise (flips between similar classes, using a confusion matrix), outlier noise (images from outside datasets), and noisy-completely-at-random. They found NCAR hardest and uniform and class-dependent noise easier. Noise was kept at or below 45%, because above 50% the task becomes ill-posed and the Gaussian assumptions fail.
   *Like you're 5:* Mistakes can be random typos, mixing up twins, or someone slipping in a photo from a different album. Some kinds of mistakes are much harder to spot.
6. **Stated limits and future work.** The authors say:
   - cVAE features are less semantically rich than vision-language models such as CLIP.
   - The mean/median weight is set by hand. They want an adaptive version.
   - Fusion ignores stability across noise types.
   - Efficiency for edge devices needs work.
   *Like you're 5:* The authors admit their recipe still needs a person to turn a knob by hand, and they would like it to turn the knob itself.

### Key numbers (from the full text)
- Abstract: up to **+4.6%** 5-way 1-shot accuracy over the state of the art, and it keeps its advantage under 20-40% synthetic noise.
- Clean benchmarks, WRN-28-10, 5-way (Tables 3-4):
  - miniImageNet: **73.98** (1-shot) / **87.62** (5-shot)
  - CIFAR-FS: **81.89 / 89.52**
  - CUB: **73.38 / 87.65**
  - tieredImageNet: **81.23 / 90.12**
- Noisy miniImageNet, 5-way 5-shot (Table 1, uniform noise and NCAR): DGFN falls from 87.62 (0% noise) to **58.37 and 56.22** at 45% noise. ProtoNet falls from 78.02 to 45.31 and 41.08 at 45%. (Each noise level has two columns, one per noise type. My PDF text extraction lost the column colours, so check which column is which in the PDF.)
- Ablation (Table 5): miniImageNet 1-shot goes from **59.61** (backbone only) to **73.98** (all parts). The text reports a 12.89% improvement.
- Complexity (Table 6): 12.1M parameters. Inference 7 s vs 5 s for ProtoNet, in their setup.
- Best mean/median fusion ratio about 0.4 in the hyperparameter study (Fig. 6). Note that the model-details section uses 0.8 and 0.3 per shot setting.

### Connection to your solar-cell project: **strong**
- **Same core pipeline.** DGFN ends in a **prototypical network on pretrained features**, which is exactly your setup (ResNet-18 features + prototype classifier).
- **Label noise.** ELPV labels are expert-assigned defect probabilities (0, 0.33, 0.67, 1.0), so the middle labels are uncertain by design. This is a natural real-world case of the label noise DGFN targets.
- **Cheap upgrade to try.** The mean-vs-median prototype idea is something you could test in an afternoon: compute each prototype as a robust median of support features instead of the mean.
- **Caveat.** DGFN was tested only on natural-image benchmarks with synthetic noise, not on industrial or EL images.

### Questions
1. (Ask) "DGFN models each class as a Gaussian in feature space. For grayscale EL images with a ResNet-18 pretrained on ImageNet, would you expect that assumption to hold, or would you first refine the feature space, as in your triplet-network work?"
2. (Ask) "Could the uncertain ELPV labels (0.33 and 0.67) be treated as class-dependent noise in the DGFN sense, or should they be used as soft labels instead?"
3. (Be asked) "Why would a median-based prototype be more robust than a mean prototype in your project?" Answer: one mislabeled or odd support image pulls the mean toward it, but barely moves the median.

---

## 2. Attention prompt to diminish background noise (Hu, ESWA 2026)

- **Citation:** Wu J, Huang Z, Luo J, Yu W, Hu J, Zhong Z. "Revisiting few-shot image classification: Harnessing attention prompt to diminish background noise." *Expert Systems with Applications* 331:133252 (2026).
- **DOI:** https://doi.org/10.1016/j.eswa.2026.133252
- **Authors and affiliations:**
  1. Jiaying Wu: Jiangsu Ocean University, China
  2. Zheng Huang: Jiangsu Ocean University
  3. Jia Luo: Beijing University of Technology
  4. Wenqian Yu: Waseda University (Kitakyushu)
  5. **Jinglu Hu: Waseda University (Kitakyushu)** ← Waseda professor
  6. Zhaoman Zhong: Jiangsu Ocean University
- **Hu's position:** 5th of 6 (middle). The author team is almost the same as DGFN's.
- **ACCESS: metadata only.** Closed access. OpenAlex, Crossref and Semantic Scholar have no abstract, and ScienceDirect blocked automated access. **Read the abstract yourself on the DOI page before the interview.**

### In one paragraph
Only the title is known. It says the paper revisits few-shot image classification and uses an "attention prompt" to reduce "background noise", meaning image regions that are not the object of interest. Nothing more can be stated reliably from what I could access.

### Key ideas
Not available from accessible text. Two cautious readings of the title only:
1. **Background noise as a problem in few-shot classification.** The title suggests that background pixels distract the classifier when there are only a few examples.
   *Like you're 5:* If every photo of a "cow" also shows grass, a learner with only 3 photos might think "grass" means "cow".
2. **"Attention prompt" as the remedy.** The title suggests a learned or given prompt that steers the model's attention toward the object. **How it works is unknown from my sources.** Do not describe the mechanism in an interview.
   *Like you're 5:* Like a teacher pointing at the part of the picture you should look at.

### Key numbers
None available.

### Connection to your solar-cell project: **partial (based on the title only)**
In EL images, busbars, cell grid lines and wafer texture are a kind of structured "background" that can be confused with cracks. A method that suppresses background could be relevant. You have to read the paper to know whether it would transfer to grayscale industrial images.

### Questions
1. (Ask, after reading the abstract) "In EL images, the 'background' (busbars, fingers) is highly regular. Does the attention prompt work for structured backgrounds like this, or mainly for cluttered natural scenes?"
2. (Ask) "Is the attention prompt learned on the base classes, or produced per task from the support set?"
3. (Be asked) "What counts as background noise in your EL images?" Possible answer: busbars, cell edges, and dark inactive areas that are not defects.

---

## 3. Redefining prior feature space via a finetuned triplet network (Hu, IET CV 2022)

- **Citation:** Wu J, Hu J. "Redefining prior feature space via finetuning a triplet network for few-shot learning." *IET Computer Vision* 16(6):514-524 (2022).
- **DOI:** https://doi.org/10.1049/cvi2.12109
- **Authors:**
  1. Jiaying Wu: Graduate School of IPS, Waseda University
  2. **Jinglu Hu: Graduate School of IPS, Waseda University** ← Waseda professor
- **Hu's position:** last of 2 (supervisor). This is a lab paper from a student and her advisor.
- **ACCESS: abstract only.** The paper is gold open access (CC BY-NC-ND), but Wiley blocked automated download. Open link: https://doi.org/10.1049/cvi2.12109 (or https://ietresearch.onlinelibrary.wiley.com/doi/pdf/10.1049/cvi2.12109). **This is one of the most relevant papers to read in full yourself.**

### In one paragraph
Many few-shot methods pretrain a feature extractor on base classes and then classify new classes in that "prior" feature space. The abstract says the pretrained extractor does not represent new classes well, so their features overlap. The authors refine the space with a triplet network trained with contrastive learning, which projects features into a lower-dimensional space where same-class features are pulled together and different-class features pushed apart. The model is based on Maximum A Posteriori (MAP). The triplet network is finetuned using hallucinated features so that it generalises to new classes. Classification then happens in this finetuned space.

### Key ideas (abstract only)
1. **Pretrained feature spaces have overlapping new classes.** The extractor never saw the new classes, so their features can sit on top of each other.
   *Like you're 5:* A person who has only seen dogs and cats may lump all birds together, because they never learned what makes a sparrow different from a robin.
2. **Triplet network with contrastive learning.** A triplet is an anchor, a positive (same class) and a negative (different class). Training pulls the anchor toward the positive and pushes it away from the negative. Here it maps the pretrained features into a lower-dimensional space.
   *Like you're 5:* A game where you put a photo closer to its twin and further from a stranger, over and over, until twins naturally end up next to each other.
3. **Pretrain on base classes, then finetune with hallucinated features under MAP.** The triplet network is first trained on the base set. It is then finetuned with "hallucinated" (generated) features from their MAP-based approach, so that it also separates the new classes.
   *Like you're 5:* You practise sorting with old toys, then practise a bit more with pretend copies of the new toys before the real test.

### Key numbers (abstract)
- Four few-shot benchmarks. They improve **about 1.09% to 13.09%** over the best results in each dataset, on both 1-shot and 5-shot tasks. (The benchmark names are not given in the abstract.)

### Connection to your solar-cell project: **strong**
Your setup is exactly "pretrained ResNet-18 prior feature space + classify there". A defective cell and a normal cell may overlap in ImageNet-pretrained feature space for the reason this paper describes. A small projection head trained with a triplet or contrastive loss on top of frozen ResNet-18 features is a direct, cheap follow-up experiment.

### Questions
1. (Ask) "When you finetune the triplet network on hallucinated features, how do you stop it from overfitting to the generated features rather than real new-class features?"
2. (Ask) "For a domain far from ImageNet, such as EL images, would you pretrain the triplet network on a different base set, for example other industrial defect data?"
3. (Be asked) "What is a triplet loss and why would it help your prototype classifier?" Answer: it reshapes the space so class clusters are tighter and further apart, which makes distance-to-prototype decisions more reliable.

---

## 4. Power quality disturbance classification with knowledge distillation and incremental learning (Hu, ICPE 2024)

- **Citation:** Wu Y, Ren L, Wang F, Hu J. "Power Quality Disturbances Classification Based on CNN Combining Knowledge Distillation and Incremental Learning." *International Conference on Power Engineering (ICPE) 2024*, pp. 634-639.
- **DOI:** https://doi.org/10.1109/icpe64565.2024.10929077
- **Authors:**
  1. Yiran Wu: School of Mechatronic Engineering and Automation, Shanghai University
  2. Lintao Ren: Shanghai University
  3. Fei Wang: Shanghai University (OpenAlex links this name to a different "Fei 'Fred' Wang" profile, which looks like an indexing mistake. The raw author name is "Fei Wang".)
  4. **Jinglu Hu: Graduate School of IPS, Waseda University** ← Waseda professor
- **Hu's position:** last of 4. He is the only Waseda author, so this is a collaboration with Shanghai University.
- **ACCESS: abstract only** (closed access).

### In one paragraph
Renewable energy and power electronics make power grids more complex, which leads to more power quality disturbances (PQDs). Existing classifiers often need full retraining when a new disturbance type appears. The paper proposes FKDIL-CNN, a CNN that combines knowledge distillation and incremental learning. A high-accuracy teacher model passes its knowledge of the old disturbance types to a student model. A dynamic weight mechanism improves the usual distillation loss so the student keeps old knowledge while learning new types. The abstract claims lower training time and compute with high accuracy, plus strong noise immunity.

### Key ideas (abstract only)
1. **Avoid full retraining when new classes appear (incremental learning).** The model adapts to new disturbance types without being retrained from scratch.
   *Like you're 5:* When you learn a new word, you do not relearn the whole language. You just add the word.
2. **Teacher to student knowledge distillation for the old classes.** The teacher's outputs on old classes guide the student, so the student does not forget them.
   *Like you're 5:* An older sibling reminds you of last year's lessons while you study this year's.
3. **A dynamic weight in the distillation loss.** The balance between remembering old knowledge and learning new knowledge is adjusted dynamically. The exact rule is not in the abstract.
   *Like you're 5:* Some days you spend more time reviewing, other days more time on new material, depending on what you need.

### Key numbers
None in the abstract. It says only "significantly reduces the training time and computing resource consumption while maintaining high classification accuracy".

### Connection to your solar-cell project: **weak to partial**
The data is different (1-D power signals, not images) and the task is incremental learning, not few-shot. The overlap is the idea of adding new fault types cheaply. A real PV inspection line would meet new defect types over time, and a prototype classifier handles that naturally, because adding a class just means adding a prototype. The paper also shows Hu works on energy topics, which fits the GX program.

### Questions
1. (Ask) "A prototype classifier can add a new class just by computing a new prototype. How would you compare that with distillation-based incremental learning for adding new fault types?"
2. (Ask) "Does the dynamic weight depend on how many new-class samples are available? Could it work in a few-shot incremental setting?"
3. (Be asked) "What is catastrophic forgetting?" Answer: when a network trained on new classes loses accuracy on old ones. Distillation from the old model is one fix.

---

## 5. Wind speed modeling with a quasi-linear ARX neural network (Hu, IEEJ TEEE 2024)

- **Citation:** Jami'in MA, Munadhif I, Hu J, Santoso M, Endrasmono J, Julianto E. "Wind Speed Modeling under Quasi-Linear Autoregressive Neural Network Model for Prediction of Production Power." *IEEJ Transactions on Electrical and Electronic Engineering* 20(2):217-225 (published online 2024).
- **DOI:** https://doi.org/10.1002/tee.24204
- **Authors:**
  1. Mohammad Abu Jami'in: Politeknik Perkapalan Negeri Surabaya, Indonesia
  2. Ii Munadhif: same institution
  3. **Jinglu Hu: Graduate School of IPS, Waseda University** ← Waseda professor
  4. Mardi Santoso: Politeknik Perkapalan Negeri Surabaya
  5. Joko Endrasmono: Politeknik Perkapalan Negeri Surabaya
  6. Eko Julianto: Politeknik Perkapalan Negeri Surabaya
- **Hu's position:** 3rd of 6 (middle). An Indonesian-led collaboration. The quasi-ARX neural network is a long-running model family associated with Hu's group, but the abstract does not say this. Do not claim it without checking.
- **ACCESS: abstract only** (closed access).

### In one paragraph
The paper models wind speed with an autoregressive (AR) structure, using a hybrid quasi-linear ARX neural network (Q-ARX-NN). The model has a regression vector and coefficients, split into linear and nonlinear parts:
- The linear coefficients are fitted by least squares.
- A neural network models the nonlinear part to refine the leftover error.

Different nonlinear sub-models are tested (neural networks and radial basis function networks), as well as model order (hidden and output nodes). Production power is then estimated from specific wind-turbine performance data.

### Key ideas (abstract only)
1. **Quasi-linear ARX: linear structure with nonlinear coefficients.** The model looks like a linear autoregression, but some coefficients are produced by a neural network. Simple patterns are captured cheaply and complex ones by the network.
   *Like you're 5:* Predicting tomorrow's wind from today's with a simple ruler line, then having a helper fix the parts where the ruler is wrong.
2. **Two-part fitting: least squares for the linear part, a neural network for the residual.** The linear coefficients are found by least-squares error. The network models the nonlinear residual.
   *Like you're 5:* First draw the best straight line through the dots, then teach someone to correct the wiggles the line misses.
3. **Swappable nonlinear sub-models and model order.** NN and RBF networks are compared as the nonlinear part, and the effect of model order (number of regression coefficients) is studied.
   *Like you're 5:* Trying different helpers and different amounts of past days to see which predicts best.

### Key numbers
None in the abstract.

### Connection to your solar-cell project: **weak**
This is time-series forecasting, not image classification. Its value for you: it shows Hu's lab works on renewable-energy modelling, which links to the GX (green transformation) theme of your scholarship. It also reflects a "structured model + learned correction" style of thinking.

### Questions
1. (Ask) "Your group has worked on quasi-ARX models and on few-shot vision. Do you see a shared idea, such as combining a simple structured model with a learned correction?" (Phrase this as a question, not a claim.)
2. (Ask) "Has the lab applied similar models to solar power forecasting, alongside wind?"
3. (Be asked) "How is your project related to green transformation?" Answer: faster, label-efficient defect inspection of PV modules supports reliable solar energy.

---

## 6a. Learning a latent space with a triplet network (Hu, ICPR 2022)

- **Citation:** Wu J, Hu J. "Learning a Latent Space with Triplet Network for Few-Shot Image Classification." *26th International Conference on Pattern Recognition (ICPR 2022)*, pp. 5038-5044.
- **DOI:** https://doi.org/10.1109/icpr56361.2022.9956065
- **Authors:**
  1. Jiaying Wu: Graduate School of IPS, Waseda University
  2. **Jinglu Hu: Graduate School of IPS, Waseda University** ← Waseda professor
- **Hu's position:** last of 2 (supervisor).
- **ACCESS: abstract only** (closed access).

### In one paragraph
This is the conference version of the idea in paper 3. Features of new-class images in a pretrained feature space overlap. The paper builds on Maximum a Posteriori (MAP) and learns a latent space with a triplet network that maps pretrained features into a more discriminative space, where same-class features gather and different-class features are far apart. The reported gains are the same range as the IET CV abstract (1.09% to 13.09% on four benchmarks). The journal version adds the explicit pretrain-then-finetune step with hallucinated features.

### Key ideas (abstract only)
1. **Find a space where same-class features gather and different classes separate.** The abstract states this is crucial because of overlap between new classes.
   *Like you're 5:* Rearranging a messy classroom so each friend group sits at its own table.
2. **The triplet network is the tool, built on MAP.** The paper cites past evidence that triplet networks achieve this goal, and builds on its MAP framework.
   *Like you're 5:* Using a proven sorting game on top of your earlier "best guess" method.

### Key numbers (abstract)
Four benchmarks. **About 1.09% to 13.09%** above the best results per dataset, 1-shot and 5-shot.

### Connection to your solar-cell project: **strong** (same reasons as paper 3)

### Questions
1. (Ask) "What changed between the ICPR version and the IET CV journal version? Was finetuning with hallucinated features the main addition?"
2. (Ask) "How large was the latent dimension, and did lower dimensions help with very few shots?" (Check the paper first if you can.)
3. (Be asked) "Why not just finetune the whole CNN on the few support images?" Answer: with 1-5 images per class it overfits. Learning a small projection on frozen features is safer.

---

## 6b. Contribution-Aware MAP estimation, CA-MAP (Hu, PRCV, LNCS 2026)

- **Citation:** Tian Y, Wu J, Li Y, Xie X, Hu J. "Contribution-Aware Maximum A Posteriori Estimation for Few-Shot Learning." In: *Pattern Recognition and Computer Vision (PRCV)*, Lecture Notes in Computer Science, Springer, Singapore, 2026, pp. 78-91. (Semantic Scholar dates the conference to 2025.)
- **DOI:** https://doi.org/10.1007/978-981-95-5761-5_6
- **Authors:**
  1. Yanling Tian: Graduate School of IPS, Waseda University
  2. Jiaying Wu: Jiangsu Ocean University
  3. Yanze Li: Graduate School of IPS, Waseda University
  4. Xiaowei Xie: Graduate School of IPS, Waseda University
  5. **Jinglu Hu: Graduate School of IPS, Waseda University** (email listed on the landing page) ← Waseda professor
- **Hu's position:** last of 5 (supervisor). The first author is a Waseda IPS student. **This looks like a current project inside Hu's lab**, carrying on the MAP line of work.
- **ACCESS: abstract only.** The abstract was read from the Springer landing page. The chapter is closed access.

### In one paragraph
Distribution-based few-shot methods use statistics from base classes to estimate the feature distribution of a new class. The abstract says most such methods treat all base classes as contributing equally, even though some base classes are more relevant to a given new class, and this leads to poor prior estimates. CA-MAP explicitly measures the relative importance of each base-class prototype when estimating the new class's class-conditional feature distribution. It folds these weights into the distribution model to get more accurate priors. Experiments on miniImageNet, CIFAR-FS and CUB show it consistently beats existing methods in 1-shot and 5-shot inductive few-shot learning.

### Key ideas (abstract only)
1. **Borrow statistics from base classes (distribution calibration under MAP).** With 1-5 samples you cannot estimate a class's mean and spread well. Base classes, which have many samples, supply a prior that is combined with the few new samples.
   *Like you're 5:* You have seen one zebra. To guess what zebras usually look like, you use what you know about horses.
2. **Not all base classes should count equally.** Treating every base class the same gives a poorer prior, because irrelevant classes dilute it.
   *Like you're 5:* Horses help you guess about zebras. Teapots do not, so you should not listen to "teapot" as much as to "horse".
3. **Contribution weights on base prototypes.** CA-MAP computes how much each base-class prototype should contribute and builds those weights into the estimated distribution. (The exact weighting formula is not in the abstract.)
   *Like you're 5:* Giving each friend a different number of votes depending on how much they know about the topic.
4. **Inductive setting.** Each query is classified without using the other unlabeled queries, per the abstract's "inductive FSL".
   *Like you're 5:* Answering each test question on its own, without peeking at the other questions for hints.

### Key numbers
Not in the abstract. It says only "consistently outperforms existing methods".

### Connection to your solar-cell project: **strong in idea, with a domain question**
Your prototype for "defective" built from a few EL images is exactly the noisy estimate CA-MAP tries to improve. The open question is which base classes would help when the base set is ImageNet and the target is grayscale EL images. Contribution weighting might naturally down-weight irrelevant base classes. This is a good question to ask.

### Questions
1. (Ask) "If the base classes are far from the target domain, such as ImageNet vs. EL images, does CA-MAP mostly assign low weights everywhere? Would you then build an industrial base set?"
2. (Ask) "Is the contribution weight based on distance between the new-class support mean and the base prototypes, or is it learned?" (Ask openly. Do not guess.)
3. (Be asked) "What is the prior in your prototype classifier?" Answer: right now there is none. The prototype is just the mean of K support features. A MAP approach would combine it with statistics from related base classes.

---

## 6c. Feature hallucination via MAP for few-shot learning (Hu, KBS 2021)

- **Citation:** Wu J, Dong N, Liu F, Yang S, Hu J. "Feature hallucination via Maximum A Posteriori for few-shot learning." *Knowledge-Based Systems* 225:107129 (2021).
- **DOI:** https://doi.org/10.1016/j.knosys.2021.107129
- **Authors:**
  1. Jiaying Wu: Graduate School of IPS, Waseda University
  2. Ning Dong: Graduate School of Information Science and Electrical Engineering, Kyushu University
  3. Fan Liu: College of Computer and Information, Hohai University, China
  4. Sai Yang: School of Electrical Engineering, Nantong University, China
  5. **Jinglu Hu: Graduate School of IPS, Waseda University** ← Waseda professor
- **Hu's position:** last of 5 (supervisor). The first author was his Waseda student. This appears to be the start of the MAP line of work.
- **ACCESS: metadata only.** OpenAlex lists an open accepted manuscript at https://www.sciencedirect.com/science/article/am/pii/S0950705121003920 ("bronze" OA), but ScienceDirect blocked automated access, and no abstract is in OpenAlex, Crossref or Semantic Scholar. **Open that link yourself and read it.** It is probably the foundation of papers 3, 6a and 6b.

### In one paragraph
From the title alone: the paper generates ("hallucinates") extra features for few-shot classes using Maximum A Posteriori estimation. Indirect evidence that is safe to state:
- The IET CV paper (#3) abstract says its model "is based on MAP" and uses "hallucinated features".
- The DGFN paper (#1) cites this KBS paper as "MAP [65]" in the generation-based group of its comparison table, with a ResNet-18 backbone.

Beyond that, the method details are not known from my sources.

### Key ideas
Only one, from the title:
1. **Generate extra features using a MAP estimate.** MAP means choosing the most probable parameters given both the data and a prior. Here it presumably estimates a new class's feature distribution and samples extra features from it, but **the details must be checked in the paper**.
   *Like you're 5:* With one photo of a new animal, you make your best guess of what others of its kind look like, using what you know about similar animals, and imagine a few more examples.

### Key numbers (indirect)
As reported by others: DGFN's Table 3 lists "MAP [65] (KBS'21), ResNet-18" at about **68.48% (1-shot) / 84.30% (5-shot)** on miniImageNet. This comes from my text extraction of a multi-column table, so check it against the DGFN PDF before quoting.

### Connection to your solar-cell project: **strong in idea (unverified details)**
It uses the same backbone family (ResNet-18) and works in feature space on top of a pretrained extractor, like your project. Feature hallucination is one way to grow a tiny "defective" support set.

### Questions
1. (Ask) "In the KBS paper, is the prior for a new class built from the nearest base classes? How many hallucinated features per class worked best?"
2. (Ask) "How does the MAP-based hallucination compare with the cVAE generator used later in DGFN?"
3. (Be asked) "What is the difference between maximum likelihood and MAP?" Answer: ML uses only the data. MAP also uses a prior, which matters a lot when data is tiny.

---

## 7. ACGAN-FG: zero-shot fault diagnosis with feature generation (Fujimura, IEEE TII 2025)

- **Citation:** Liao W, Wu L, Xu S, Fujimura S. "A Novel Zero-Shot Learning Method With Feature Generation for Intelligent Fault Diagnosis." *IEEE Transactions on Industrial Informatics* 21(4):3386-3395 (2025).
- **DOI:** https://doi.org/10.1109/tii.2025.3526478
- **Authors (all from the Graduate School of IPS, Waseda University, Kitakyushu):**
  1. Wenjie Liao
  2. Like Wu
  3. Shihui Xu
  4. **Shigeru Fujimura** ← Waseda professor
- **Fujimura's position:** last of 4 (supervisor). An all-Waseda lab paper.
- **ACCESS: abstract only** (closed access).

### In one paragraph
In data-driven fault diagnosis, you cannot collect training samples for every possible fault type. Zero-shot learning addresses this but suffers from domain shift. The paper proposes ACGAN-FG, an attribute-consistent generative adversarial network with feature generation. It has four parts:
- A discriminative classifier and a binary comparator form "attribute-consistent" losses, so generated features do not drift away from real faults.
- A cycle rank loss makes generated fault features more diverse and the model more robust.
- Feature concatenation builds new training and testing data, turning generated features into more discriminative representations.

It was validated on two fault-diagnosis cases and outperforms other zero-shot fault diagnosis methods.

### Key ideas (abstract only)
1. **Zero-shot fault diagnosis.** Recognise fault types that have **no** training samples, using descriptions (attributes) of the faults.
   *Like you're 5:* Recognising a zebra you have never seen because someone told you "it is a horse with black and white stripes".
2. **Generate features for unseen faults with a GAN.** A generator makes fake feature vectors for unseen fault classes from their attributes, so a normal classifier can be trained on them.
   *Like you're 5:* Drawing pretend pictures of the zebra from the description, then practising on those drawings.
3. **Attribute-consistency losses (classifier + binary comparator).** These check that generated features really match the attributes of the intended fault and stay close to real faults.
   *Like you're 5:* A checker who makes sure your zebra drawing actually has stripes and a horse shape.
4. **Cycle rank loss for diversity, and feature concatenation for discrimination.** One loss pushes for varied generated features. Concatenating features gives a more discriminative representation for the final diagnosis.
   *Like you're 5:* Drawing many different zebras instead of the same one ten times, and showing the checker both the drawing and its description together.

### Key numbers
None in the abstract ("validated on two cases", "outperforms other state-of-art zero-shot fault diagnosis methods").

### Connection to your solar-cell project: **partial**
- **Shared ideas:** limited fault data, industrial setting, generating features to make up for missing classes.
- **Difference:** zero-shot (no samples; needs attribute descriptions) vs. your few-shot (a few labeled images).
- **Possible link:** ELPV defect types (cracks, inactive areas, finger interruptions) could in principle be described by attributes.
- The two cases in the paper are not named in the abstract. Do not say they were images.

### Questions
1. (Ask) "What were the attributes for each fault in your cases? Could similar attributes be defined for PV cell defects such as crack direction or dark-area size?"
2. (Ask) "Did you try a generalized setting where seen and unseen faults appear together at test time?"
3. (Be asked) "What is the difference between zero-shot and few-shot learning?" Answer: zero-shot has no examples of the new class and relies on side information. Few-shot has a handful of labeled examples.

---

## 8. CHIPS: human-AI prompt generation for industrial defect segmentation (Fujimura, IJAMT 2026)

- **Citation:** Wu L, Xu S, Liao W, Fujimura S. "CHIPS: Human-AI collaborative prompt generation for industrial defect segmentation." *The International Journal of Advanced Manufacturing Technology* 143:3413-3426 (2026). Published online 27 Feb 2026.
- **DOI:** https://doi.org/10.1007/s00170-026-17765-8
- **Authors (all from the Graduate School of IPS, Waseda University, Kitakyushu):**
  1. Like Wu (corresponding)
  2. Shihui Xu
  3. Wenjie Liao
  4. **Shigeru Fujimura** ← Waseda professor
- **Fujimura's position:** last of 4. The author-contributions statement lists Fujimura for "Writing - review & editing, Project administration". Like Wu led the conceptualization, method and software.
- **ACCESS:** full text (hybrid open access, CC BY-NC-ND). PDF: https://link.springer.com/content/pdf/10.1007/s00170-026-17765-8.pdf

### In one paragraph
Few-shot defect segmentation methods need little annotation but give coarse masks, because they compare features on downsampled maps. The Segment Anything Model (SAM) gives sharp boundaries but needs a human prompt (clicks) for every image. CHIPS links the two:
1. A few-shot baseline (Shi et al.) compares a query image with K **normal** reference images using L2 distance on multi-scale ResNet-50 features and outputs a defect probability map.
2. CHIPS turns that map into positive and negative point prompts for a frozen SAM ViT-H.
3. It checks SAM's mask against the baseline's area and retries up to 3 times.
4. Uncertain cases ("status 2") either fall back to the baseline (automatic mode) or go to a human (collaborative mode).

They also built CID-20, a public dataset of 20,344 images in 20 product categories.

### Key ideas (full text)
1. **Few-shot gives "where", SAM gives "exact boundary".** The coarse few-shot probability map still contains good location information, so it is used to place prompts instead of being the final answer.
   *Like you're 5:* One friend points roughly at the stain on a shirt, and another friend with a fine pen traces its exact edge.
2. **The few-shot baseline uses normal images as support.** Following Shi et al., the K support images are **defect-free**. Defects are regions of the query that differ from normal patterns (L2 distance on ResNet-50 features from the last 3 blocks, with a U-Net-style decoder). The protocol is K ∈ {1, 3, 5, 7} normal supports, one defective query, and 1,000 episodes per fold over 4 folds.
   *Like you're 5:* To find what is wrong with a cookie, compare it with a few perfect cookies and look for the spot that is different.
3. **A three-phase "human-like" prompt sampler.**
   - Anchor: the single highest-probability point.
   - Coverage: more positive points from the top-k% (k = 40%) probability region.
   - Boundary: negative points placed within a radius r = 50 px around the positives.

   The best setup was 3 positive and 3 negative points.
   *Like you're 5:* First tap the most obvious part of the stain, then a few other stained spots, then tap clean spots just around it so the pen knows where to stop.
4. **Area-based check, retries, and status codes.** If SAM's mask area differs from the baseline's by more than 50% (relative area difference), prompts are resampled, up to 3 attempts. Status 0 means success on the first try, 1 means success after a retry, and 2 means it failed and is flagged. The authors prefer area to IoU because IoU is unstable for small defects.
   *Like you're 5:* If the tracer suddenly outlines the whole shirt instead of the stain, you say "try again". After three failures you call a grown-up.
5. **Two deployment modes.** Automatic mode uses the baseline mask for status-2 cases, to keep throughput. Interactive mode sends status-2 cases (about 8% of images) to human experts for extra point prompts.
   *Like you're 5:* On a busy day the machine just does its best. On an important day it asks a person to check the tricky ones.
6. **CID-20 benchmark.** It combines Industrial-5i and Real-IAD into 20,344 images across 20 categories (metals, plastics, fabrics, ceramics), with defect rates from 9.3% to 54.9%. It is public on Mendeley Data (DOI 10.17632/5pkkjc5m7j.1).
   *Like you're 5:* A big shared box of broken-toy photos so everyone can test their methods on the same thing.
7. **Small human study.** Three experienced inspectors and three novices fixed 45 status-2 cases.
   - Baseline IoU on these cases was 28.4%.
   - Experts reached 86.0% IoU in 13.2 s per case.
   - Novices reached 81.5% IoU in 20.5 s per case.

   The authors call this preliminary.
   *Like you're 5:* With the machine's hints, even beginners fixed the hard cases almost as well as experts, just a bit slower.

### Key numbers (full text)
- mIoU on CID-20, automatic mode (Table 3):
  - 7-shot: **45.93%** vs 44.05% baseline (+1.88)
  - 1-shot: 42.20 vs 39.51
  - 3-shot: 45.87 vs 44.24
  - 5-shot: 45.35 vs 43.30
  - Average gain **2.06%** across 1/3/5/7-shot.
- Prompt-strategy ablation, 5-shot mean mIoU (Table 4):
  - baseline 42.01
  - random prompts 43.79
  - grid prompts 43.64
  - intelligent sampler **44.34**
- SAM backbones, 5-shot (Table 5; baseline 43.38 at 18.2 FPS):
  - ViT-B: 45.31 at **8.1 FPS**
  - ViT-L: **46.07** at 4.8 FPS
  - ViT-H: 45.44 at **3.7 FPS**
- Other baselines on CID-20, 1-shot mean mIoU (Table 2): FSS-1000 10.60, MMNet 23.54, MSNet 26.18, HSNet 29.73.
- Hardware: PyTorch 2.7.1, RTX 5090. The ResNet-50 backbone was pretrained on ImageNet. Images resized to 440×440.

### Connection to your solar-cell project: **partial to strong**
- **Strong overlaps:** industrial defects, few-shot, ImageNet-pretrained ResNet features with distance-based comparison (close in spirit to prototypes), and a practical human-in-the-loop view. The idea of using **normal** cells as support is very relevant to ELPV, where defect-free cells are plentiful.
- **Differences:** CHIPS does pixel-level segmentation, not classification. ELPV has no pixel masks. Images are colour product photos, not grayscale EL.
- **Natural extension:** classify the cell first, then segment the defect region with a CHIPS-like method.

### Questions
1. (Ask) "ELPV gives only image-level labels. Could the CHIPS baseline, which uses normal references, produce useful probability maps for EL cells without any defect masks?"
2. (Ask) "The baseline did not improve beyond 3 shots, which you explain by variation between normal samples. Did you consider picking or cleaning the normal supports?" This connects to the sample-selection idea in DGFN.
3. (Be asked) "Why might you use normal images as the support set for EL defect detection?" Answer: normal cells are cheap and plentiful, while defect examples are rare and varied.

---

## 9. CWA-YOLO + federated learning for substation equipment detection (Ieiri, IJEPES 2025)

- **Citation:** Li Z, Qin Q, Yang Y, Mai X, Ieiri Y, Yoshie O. "An enhanced substation equipment detection method based on distributed federated learning." *International Journal of Electrical Power & Energy Systems* 166:110547 (2025).
- **DOI:** https://doi.org/10.1016/j.ijepes.2025.110547
- **Authors:**
  1. Zhuyun Li: Graduate School of IPS, Waseda University; also Intelligent Operation and Inspection Division, China Southern Power Grid Technology Co., Ltd., Guangzhou
  2. Qiutong Qin: School of Computing and Data Science, Xiamen University Malaysia
  3. Yingyi Yang: China Southern Power Grid Technology Co., Ltd.
  4. Xiaoming Mai: China Southern Power Grid Technology Co., Ltd.
  5. **Yuya Ieiri: Graduate School of IPS, Waseda University** ← Waseda associate professor
  6. Osamu Yoshie: Graduate School of IPS, Waseda University
- **Ieiri's position:** 5th of 6 (second-to-last). The last author is Prof. Osamu Yoshie (Waseda IPS), so the senior author is Yoshie, with Ieiri as co-supervisor or collaborator. The first author is a Waseda student who also works at China Southern Power Grid.
- **ACCESS: abstract only.** The paper is gold open access (CC BY-NC-ND), but ScienceDirect blocked automated download. Open link: https://doi.org/10.1016/j.ijepes.2025.110547

### In one paragraph
Manual substation inspection cannot keep up as grids expand. The paper tackles two problems:
- Detecting diverse equipment under scale changes, occlusion and real-time limits.
- Keeping geographically spread, sensitive substation data private.

It proposes CWA-YOLO, which adds multi-scale feature fusion and an improved small-object detection head to YOLOv8. It also proposes a federated learning (FL) system for substations, so models can be trained together without centralising data, which also addresses data heterogeneity.

### Key ideas (abstract only)
1. **Better YOLOv8 for substation equipment.** Multi-scale feature fusion and a stronger small-object head improve detection across scales and under occlusion.
   *Like you're 5:* Giving the camera both a wide-angle view and a magnifying glass, so it can spot both big transformers and tiny insulators.
2. **Federated learning for privacy.** Each substation trains locally and shares model updates, not images, so sensitive data stays on site.
   *Like you're 5:* Each school grades its own tests and only sends the teacher its lessons learned, never the students' papers.
3. **FedAdp vs FedAvg.** The Federated Adaptive (FedAdp) algorithm needed far fewer communication rounds than plain averaging (FedAvg), while staying close to centralized accuracy.
   *Like you're 5:* Instead of giving every school's advice equal weight, you listen more to the schools whose advice helps most, so you agree faster.

### Key numbers (abstract)
- CWA-YOLO: **mAP@0.5 = 0.918**, **mAP@0.5:0.95 = 0.623**.
- Accuracy above YOLOv8l and YOLOv7l by **6.5%** and **7.49%** respectively.
- FedAdp: **62% fewer communication rounds** than FedAvg, with near-centralized accuracy.

### Connection to your solar-cell project: **weak to partial**
It shares the energy-infrastructure inspection theme (good for GX) and the data-privacy angle. Solar farms owned by different companies may not share EL images, and federated learning could help there. The task is object detection with plenty of labels, not few-shot classification.

### Questions
1. (Ask) "Solar plant operators may also be unwilling to share EL images. Could federated learning work with very few labeled defects per site, or does heterogeneity get worse in the few-shot case?"
2. (Ask) "How did you handle sites with very different equipment types (non-IID data)?"
3. (Be asked) "What is federated learning?" Answer: training a shared model across many data owners by exchanging model updates instead of raw data.

---

## 10. Cascaded domain-adaptive VLM for transmission line hazard detection (Ieiri, WRC SARA 2026)

- **Citation:** Li Z, Yang Y, Mai X, Zhang L, Lai J, Qu X, Li S, Liu M, Feng J, Xu P, Ieiri Y, Yoshie O. "Cascaded Domain-Adaptive Vision-Language Model for Transmission Line Hazard Detection." *WRC Symposium on Advanced Robotics and Automation (WRC SARA) 2026*, pp. 305-312.
- **DOI:** https://doi.org/10.1109/wrcsara71458.2026.11732608
- **Authors:**
  1. Zhuyun Li: China Southern Power Grid Technology Co., Ltd., Guangzhou; also Graduate School of IPS, Waseda University
  2. Yingyi Yang: China Southern Power Grid Technology Co., Ltd.
  3. Xiaoming Mai: China Southern Power Grid Technology Co., Ltd.
  4. Lei Zhang: Guoyan Zhiyun Technology Co., Ltd., Guangzhou
  5. Jiayang Lai: China Southern Power Grid Technology Co., Ltd.
  6. Xian Qu: China Southern Power Grid Technology Co., Ltd.
  7. Shiran Li: China Southern Power Grid Technology Co., Ltd.
  8. Minghao Liu: China Southern Power Grid Technology Co., Ltd.
  9. Jianhao Feng: China Southern Power Grid Technology Co., Ltd.
  10. Peixin Xu: China Southern Power Grid Technology Co., Ltd.
  11. **Yuya Ieiri: Graduate School of IPS, Waseda University** ← Waseda associate professor
  12. Osamu Yoshie: Graduate School of IPS, Waseda University
- **Ieiri's position:** 11th of 12 (second-to-last). The senior author is again Prof. Yoshie. It has the same first author as #9 and is an industry-heavy team.
- **ACCESS: abstract only** (closed access).

### In one paragraph
Construction machinery working near high-voltage lines can cause line trips and outages. Single-camera surveillance has high false-alarm rates because it lacks depth: a crane can look close to a line only because of perspective. The proposed cascade has three stages:
1. YOLOv12 pre-filtering.
2. Dynamic perspective-based electronic fencing.
3. A vision-language model (VLM) adapted to the domain, for fine-grained spatial reasoning.

The VLM is Qwen3-VL-8B-Thinking, finetuned with LoRA on a semi-automatically built, class-balanced dataset of 2,065 image-text pairs.

### Key ideas (abstract only)
1. **Monocular depth ambiguity causes false alarms.** A machine can look close to a power line in 2-D when it is really far away.
   *Like you're 5:* In a photo, your thumb can "touch" the moon. It does not really.
2. **Cascade: a cheap detector first, the expensive VLM only when needed.** YOLOv12 and an electronic fence filter frames so the VLM runs on far fewer images.
   *Like you're 5:* A guard at the gate checks everyone quickly and only sends the suspicious people to the detective.
3. **LoRA domain adaptation of a large VLM with a small, balanced dataset.** Low-Rank Adaptation finetunes a small number of added parameters, so 2,065 balanced image-text pairs were enough to adapt the VLM.
   *Like you're 5:* Instead of retraining a whole expert, you give them a short, focused course with equal numbers of "danger" and "safe" examples.
4. **Ablations.** They studied model scale, LoRA rank, input resolution and data balancing, and report that each choice matters.
   *Like you're 5:* They tried changing one ingredient at a time to see which ones the recipe really needs.

### Key numbers (abstract)
- **98.0% F1** on a held-out balanced test set.
- The cascade reduces VLM inference load by **20-100×**, which makes 24/7 monitoring feasible.
- Dataset: **2,065** image-text pairs.

### Connection to your solar-cell project: **weak to partial**
It shares the energy-infrastructure theme and the "small balanced dataset + adapt a big pretrained model" idea, which is related to few-shot thinking. The task (hazard detection with spatial reasoning) and the tools (VLM, YOLO) are different. A possible link: a VLM adapted with LoRA as an alternative to a prototype classifier for EL defects.

### Questions
1. (Ask) "Would a LoRA-adapted VLM help with EL defect classification when only tens of defect images exist? How did class balancing affect your results?"
2. (Ask) "How was the 2,065-pair dataset 'semi-automatically' built? Could a similar approach generate text descriptions for PV defects?"
3. (Be asked) "Why use a cascade?" Answer: cheap models filter most inputs, so the expensive model runs only on hard cases. This saves compute.

---

## Themes across Prof. Hu's few-shot work (grounded only in what I read)

All of these are "pretrained features + something smarter on top". That is the same shape as your project.

1. **Work in the feature space of a pretrained backbone.** Every few-shot paper here starts from a pretrained extractor and works on its features:
   - triplet projection (#3, #6a)
   - distribution or prior estimation (#6b, and #6c by its title)
   - sample selection and cVAE feature generation (#1)

   Backbones mentioned include WRN-28-10 (DGFN) and ResNet-18 (the KBS MAP method, per DGFN's table).
2. **Priors and MAP estimation.** A recurring idea is that a few-shot class's distribution can be estimated better by borrowing from base classes under a Maximum A Posteriori framework:
   - #6c (title)
   - #3 and #6a ("based on MAP")
   - #6b (CA-MAP weights base classes by how relevant they are)
3. **Generating or hallucinating extra features.** Making more training signal for rare classes:
   - MAP-based hallucinated features (#3, #6c title)
   - cVAE-generated features fused with real ones (#1)
4. **Metric and contrastive learning to separate overlapping classes.** Pretrained spaces make new classes overlap. Triplet or contrastive training pulls same-class features together and pushes others apart (#3, #6a).
5. **Robustness to noise:**
   - label noise in the support set, handled by hybrid mean/median sample selection (#1)
   - background noise, handled by attention prompts (#2, title only)
6. **Prototype-style classification at the end.** DGFN explicitly finishes with a prototypical network (#1). This is the same family as your classifier.
7. **Collaboration pattern.**
   - Works with Hu as last author and a Waseda first author (#3, #6a, #6b, #6c) are core lab projects. The MAP line runs from 2021 (#6c) to 2026 (#6b, Yanling Tian).
   - The 2025-2026 noise papers (#1, #2) are led by former student Jiaying Wu, now at Jiangsu Ocean University, with Hu as a middle co-author.
   - The energy papers (#4, #5) are collaborations with Shanghai University and an Indonesian polytechnic.

**Safe one-sentence summary for the interview:**
"Your group's few-shot work, as I understand it, starts from pretrained features and improves the few-shot class representation, by estimating better priors with MAP, generating extra features, or reshaping the space with triplet learning. More recently the papers also deal with label and background noise. My project uses pretrained ResNet-18 features with a prototype classifier, so I would like to test those ideas on EL defect images."

(Before saying anything specific about #2 or #6c, read them yourself. My notes on them come only from the titles and from other papers' abstracts.)
