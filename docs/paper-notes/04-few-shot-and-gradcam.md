# Study notes 04: Few-shot classification and Grad-CAM

Project context: few-shot classification of defective vs functional solar cells (ELPV, 2,624 grayscale electroluminescence (EL) images). Plan: frozen ImageNet-pretrained ResNet-18 features, a prototype (nearest class mean) classifier with K = 5, 10, 20 labelled images per class, repeated over many random draws; compared with few-shot fine-tuning and full-data fine-tuning; Grad-CAM for explanations.

How to read these notes:
- Every number comes from the paper's own text or tables, with the section or table named. I read the full text of all six papers (arXiv HTML versions).
- Text marked **[Our choice]** or **[General knowledge, not from the paper]** is my suggestion or standard background. It is not a claim made by the paper. Keep these two kinds of statement apart in the interview.
- Watch the notation. Most papers say "N-way K-shot" (N classes, K examples per class). **Snell et al. use the letters the other way round** (N = number of support examples, K = number of classes, Sec. 2.1). SimpleShot says "K-shot C-way" (Sec. 2).

---

## Vocabulary

**Support set.** The small labelled set you are given for a new task. A prototype classifier builds its class summaries from it. In our project it is the K defective + K functional labelled images in one random draw.
- *Like you're 5:* Your teacher shows you 5 photos of broken cookies and 5 of good cookies and says "these are examples". That pile of photos is the support set.

**Query set.** The images you must classify using only what the support set tells you. Accuracy is measured on these. Matching Networks call it the "batch B" (Sec. 2.2).
- *Like you're 5:* After the examples, the teacher hands you new cookies and asks "broken or good?" Those new cookies are the query set.

**N-way K-shot.** A task with N classes and K labelled examples per class. Matching Networks (Sec. 4) give the definition and note that chance accuracy is 1/N. Our project is **2-way**, with K = 5, 10 or 20, so chance is 50%. The standard benchmarks are 5-way (chance 20%).
- *Like you're 5:* "2-way 5-shot" means two kinds of thing, and 5 example pictures of each.

**Episode (task).** One randomly sampled few-shot problem: pick the classes, pick K support examples per class, pick query examples. Meta-learning methods train on many episodes, and every method is tested by averaging over many test episodes, such as 600 (Snell Table 2; Chen Sec. 4.1) or 10,000 (SimpleShot Sec. 3.1). In our project one "random draw" of the support set is one evaluation episode.
- *Like you're 5:* Each episode is one round of a quiz game. You play many rounds and report your average score, because one round could be lucky or unlucky.

**Embedding (feature vector).** The vector a network outputs for an image, for example the 512 numbers from ResNet-18's global-average-pooled last layer **[General knowledge: torchvision ResNet-18's penultimate feature size is 512]**. Few-shot methods classify by comparing these vectors.
- *Like you're 5:* Describe each cookie with a list of scores ("how round, how cracked, how dark…"). Similar cookies get similar lists.

**Prototype.** The mean of the embeddings of a class's support examples (Snell Eq. 1). A query gets the label of the nearest prototype.
- *Like you're 5:* Average all the "good cookie" score lists into one "typical good cookie", and do the same for "typical broken cookie". A new cookie belongs to whichever typical cookie it is closer to.

**Meta-learning ("learning to learn").** Training a model on many small tasks so that it gets good at learning new small tasks. Matching Networks call their episodic training "a form of meta-learning" (Sec. 2.2). Chen et al. (Sec. 3.3) note that meta-learning "is not a clearly defined" term and follow Vinyals: a method counts as meta-learning if its prediction is conditioned on a small support set.
- *Like you're 5:* Instead of practising one spelling test, you practise taking many different short tests, so you get better at taking any new test.

**Inductive vs transductive.** *Inductive:* each query is classified using only the support set and the trained model; other query images are not used. *Transductive:* the method also uses the unlabelled query images as a group (for example their statistics). Tian et al. stay inductive "since we believe that inductive learning is more generally applicable" (Sec. 1). SimpleShot does not compare against transductive methods because they "use the statistics of query examples" (Sec. 3.1). **Our project should be inductive**: do not use test images when computing prototypes or normalisation statistics.
- *Like you're 5:* Inductive means answering each exam question on its own. Transductive means peeking at all the exam questions together to spot patterns before answering any of them.

**Domain shift.** The images at test time come from a different kind of data than the images the feature extractor learned from. Chen et al. build a cross-domain test, mini-ImageNet → CUB birds (Sec. 4.1, 4.4). Our shift is ImageNet colour photos of everyday objects → grayscale EL images of solar cells, which is a much larger gap.
- *Like you're 5:* You learned to tell dogs from cats in picture books. Now someone shows you X-ray images and asks "cracked or not?" Your picture-book knowledge only partly helps.

---

## 1. Prototypical Networks

- **Citation:** Jake Snell, Kevin Swersky, Richard S. Zemel. "Prototypical Networks for Few-shot Learning." NeurIPS 2017. arXiv:1703.05175 (v2, 19 Jun 2017). https://arxiv.org/abs/1703.05175
- **ACCESS:** Full text read (arXiv HTML, https://arxiv.org/html/1703.05175), including appendices A and B.

### In one paragraph
The paper argues that with very little data a classifier needs a very simple inductive bias. It learns an embedding network in which each class forms a cluster around a single point, the **prototype**, which is the mean of that class's embedded support examples. A query is classified by a softmax over **negative distances** to the prototypes. The network is trained episodically: each training step samples a small few-shot task and minimises the negative log-probability of the true class for the query points. With squared Euclidean distance, the method links to mixture density estimation (Bregman divergences) and is equivalent to a linear classifier on the embedding. Squared Euclidean distance beat cosine distance by a wide margin. The method reached state-of-the-art results on Omniglot and miniImageNet, and on CUB zero-shot, at the time.

### Key ideas

1. **Prototype = average of the support embeddings (Eq. 1).** For each class k, c_k = (1/|S_k|) × sum of f_φ(x_i) over the support examples of class k. In words: put each labelled image of a class through the network and average the resulting vectors. That average is the class prototype.
   - *Like you're 5:* To remember what "apple" looks like, you mentally blend all the apples you were shown into one "average apple".

2. **Classification = softmax over negative distances (Eq. 2).** p(y = k | x) = exp(−d(f_φ(x), c_k)) / Σ_k' exp(−d(f_φ(x), c_k')). In words: measure the distance from the query's embedding to every prototype, turn "smaller distance" into "bigger score" by negating it, and apply softmax to get probabilities. The predicted class is the nearest prototype.
   - *Like you're 5:* Whichever "average fruit" the new fruit stands closest to wins. The closer it stands, the more sure you are.

3. **Episodic training (Sec. 2.2, Algorithm 1).** Each training episode picks a random subset of classes, then support and query examples for each class. Loss J(φ) = −log p(true class | query), averaged over the queries and minimised with SGD (they used Adam). The aim is for training to look like testing.
   - *Like you're 5:* You practise exactly the game you will play: small rounds with a few examples and a few questions.

4. **Why the mean? The Bregman divergence argument (Sec. 2.3).** For Bregman divergences, which include squared Euclidean distance and Mahalanobis distance, the point with the smallest total distance to a cluster's members is the cluster mean. Using the class mean is therefore "optimal" for these distances, and the whole model equals mixture density estimation with an exponential-family distribution. Cosine distance is not a Bregman divergence, so this justification does not hold for it (Sec. 2.6).
   - *Like you're 5:* If you want one meeting spot that keeps everyone's total squared walking distance smallest, choose the average of where everyone lives.

5. **Squared Euclidean distance is the same as a linear classifier (Sec. 2.4, Eqs. 7–8).** Expanding −‖f(x) − c_k‖² gives −f(x)ᵀf(x) + 2c_kᵀf(x) − c_kᵀc_k. The first term is the same for every class, so it cancels inside the softmax. What remains is a linear model with weights w_k = 2c_k and bias b_k = −c_kᵀc_k. The authors suggest the needed non-linearity is learned inside the embedding network.
   - *Like you're 5:* "Which average fruit am I closest to?" can be rewritten as a simple weighted score per class, where the weights come straight from the average fruit.

6. **Distance choice matters a lot (Sec. 2.6, Sec. 3.2, Fig. 2, Table 5).** Squared Euclidean distance "greatly outperforms" cosine for both Prototypical and Matching Networks in their experiments.
   - *Like you're 5:* Measuring with a ruler (how far apart) worked better here than measuring with a protractor (which direction).

7. **Train with more classes ("higher way") than at test, and match the shot (Sec. 2.6, Sec. 3.1–3.2).** Training with 20-way or 30-way episodes beat 5-way episodes even though testing was 5-way, and it was "usually best to train and test with the same 'shot' number". Their guess is that harder training tasks force finer distinctions in the embedding.
   - *Like you're 5:* Practising picking one friend out of 30 faces makes picking one out of 5 easy.

8. **One-shot equivalence with Matching Networks (Sec. 2.5).** With 1 example per class, the prototype is that single example, and Prototypical and Matching Networks become the same model. With more shots, Matching Networks are a weighted nearest-neighbour classifier, while Prototypical Networks are a linear classifier (under squared Euclidean distance).
   - *Like you're 5:* If you have only one apple photo, "the average apple" is just that photo.

9. **Zero-shot extension (Sec. 2.7).** The prototype comes from embedding a class description vector (attributes) instead of averaging images. They normalise these prototypes to unit length.
   - *Like you're 5:* You have never seen a zebra, but "horse-shaped, black and white stripes" lets you picture one.

### Key numbers
- **miniImageNet, 5-way, Table 2** (600 test episodes, 95% CIs, no fine-tuning): Prototypical Networks (Euclidean) **49.42 ± 0.78%** 1-shot and **68.20 ± 0.66%** 5-shot. Comparisons from Ravi & Larochelle: Baseline nearest neighbours (cosine) 28.86 ± 0.54 / 49.79 ± 0.79; Matching Networks 43.40 ± 0.78 / 51.09 ± 0.71; Matching Networks FCE 43.56 ± 0.84 / 55.31 ± 0.73; Meta-Learner LSTM 43.44 ± 0.77 / 60.60 ± 0.71.
- **Training setup for miniImageNet (Sec. 3.2):** 64 train / 16 validation / 20 test classes (Ravi & Larochelle split). 4-block conv encoder, 1,600-dim embedding. 30-way training episodes for 1-shot and 20-way for 5-shot. 15 query points per class.
- **Cosine vs Euclidean, Appendix Table 5** (5-way 5-shot test, 600 episodes): Protonets trained 5-shot, 20-way, **cosine 51.48 ± 0.70% vs Euclidean 68.20 ± 0.66%**. Protonets trained 5-shot, 5-way: cosine 51.23 ± 0.63% vs Euclidean 65.77 ± 0.70%.
- **Omniglot, Table 1** (accuracy averaged over 1,000 random test episodes, Sec. 3.1): 5-way 98.8% (1-shot) / 99.7% (5-shot); 20-way 96.0% / 98.9%. Trained with 60 classes per episode and 5 queries per class.
- **CUB zero-shot, Table 3:** 54.6% 50-way 0-shot (GoogLeNet features), vs DA-SJE 50.9%.

### What we use from it in our project
- **The classifier itself:** prototype = mean of the K support embeddings per class; predict the nearest prototype. Softmax over negative squared distances gives a "probability", which we need as the differentiable score for Grad-CAM.
- **Distance metric:** Snell's main finding is squared Euclidean > cosine, but for *learned (meta-trained) embeddings*. Our embeddings are frozen ImageNet features that were not trained for distances. **[Our choice]** Run both: Euclidean on raw features, and Euclidean on L2-normalised features (SimpleShot style, see Paper 4). Report which wins rather than assuming.
- **Note:** we do **not** do episodic meta-training. We use the Prototypical Networks *classifier* on pretrained features, which is exactly what Chen's and SimpleShot's "baseline" view suggests is enough. Say this clearly if asked "did you implement Prototypical Networks?"
- **Evaluation and variance:** follow their style. Report mean accuracy with a 95% confidence interval over many random episodes (they used 600 on miniImageNet and 1,000 on Omniglot).
- **Train-shot = test-shot** does not apply to us (no training), but it is a good reminder that results at K = 5, 10, 20 must be reported separately.

### Likely interview questions
1. **Why use the mean as the prototype?** Under a Bregman divergence such as squared Euclidean distance, the mean is the single point with the smallest total distance to the class's points (Sec. 2.3), and the model then equals mixture density estimation. It is also cheap and does not need storing the whole support set (Sec. 4).
2. **Why squared Euclidean and not cosine?** Empirically it was much better (Table 5: 68.20% vs 51.48% at 5-shot, 20-way training). Theoretically, cosine is not a Bregman divergence, so the mean-as-prototype justification fails (Sec. 2.6).
3. **Is a prototype classifier linear or non-linear?** With squared Euclidean distance it is linear in the embedding: w_k = 2c_k, b_k = −‖c_k‖² (Sec. 2.4). Any non-linearity comes from the network that produces the embedding.
4. **How is it different from Matching Networks?** Matching Networks do weighted nearest neighbours over all support points with cosine attention. ProtoNets compare to one mean per class with Euclidean distance. They are identical at 1-shot (Sec. 2.5).
5. **How did they report results?** Mean accuracy over 600 test episodes with 95% confidence intervals on miniImageNet (Table 2), and averaged over 1,000 test episodes on Omniglot (Sec. 3.1).

---

## 2. A Closer Look at Few-shot Classification (Chen et al.)

- **Citation:** Wei-Yu Chen, Yen-Cheng Liu, Zsolt Kira, Yu-Chiang Frank Wang, Jia-Bin Huang. "A Closer Look at Few-shot Classification." ICLR 2019. arXiv:1904.04232 (v2, 12 Jan 2020). https://arxiv.org/abs/1904.04232. Code: https://github.com/wyharveychen/CloserLookFewShot
- **ACCESS:** Full text read (arXiv HTML, https://arxiv.org/html/1904.04232), including appendices A1–A8.

### In one paragraph
This is a fair-comparison study. The authors re-implement several few-shot methods (MatchingNet, ProtoNet, RelationNet, MAML) and two simple transfer-learning baselines in one codebase with the same training conditions. **Baseline** trains a network with ordinary cross-entropy on the base classes, then freezes it and trains a *new linear classifier* on the few novel-class support examples. **Baseline++** is the same, except the classifier uses cosine similarity to per-class weight vectors, which reduces intra-class variation. Three findings: (1) Baseline was badly under-estimated in earlier papers (for example, they trained it without data augmentation); (2) with deeper backbones, the gaps between methods shrink a lot; (3) under **domain shift** (mini-ImageNet → CUB birds), the plain Baseline beats every meta-learning method, which suggests that adapting to the new domain with the few labelled examples matters more than meta-learned "learning to learn".

### Key ideas

1. **Baseline = pre-train, freeze, train a new linear head (Sec. 3.1, Fig. 1).** Training stage: feature extractor f_θ plus linear classifier W_b, trained with cross-entropy on the base classes. Fine-tuning stage: θ is **fixed**, and a new classifier W_n is trained on the novel support set only. In their setup, "fine-tuning" means training the head only (a linear probe), not the whole network.
   - *Like you're 5:* Keep your well-trained eyes as they are, and just learn a new rule on top: "if you see this pattern, say defective".

2. **Baseline++ = cosine-similarity classifier (Sec. 3.2).** The score for class j is s_ij = f(x_i)ᵀw_j / (‖f(x_i)‖‖w_j‖), the cosine between the feature and the class weight vector, followed by a softmax. The weight vectors act like learned prototypes. Training this way "explicitly reduce[s] intra-class variations". Implementation detail (Sec. 4.1): cosine scores are multiplied by a class-wise learnable scalar, because the range [−1, 1] is too narrow for a softmax.
   - *Like you're 5:* Judge only which *direction* a cookie's score list points, not how long it is, so big and small cookies of the same kind look alike.

3. **Meta-learning methods compared (Sec. 3.3).** MatchingNet uses cosine distance to each support feature, averaged per class. ProtoNet uses Euclidean distance to the class mean. RelationNet uses a learned relation module. MAML (initialisation-based) adapts the initial weights with a few gradient steps per support set.
   - *Like you're 5:* Four different ways of "learning how to learn from a few examples".

4. **Under-estimated baselines (Sec. 4.2, Table 1).** Earlier Baseline results were trained without data augmentation and over-fit. With augmentation, Baseline 5-shot rose to 62.53% (their Baseline without augmentation: 54.50%).
   - *Like you're 5:* If you make the runner you are racing against wear heavy boots, of course you win. Chen took the boots off.

5. **Deeper backbones shrink the gaps (Sec. 4.3, Fig. 3, Table A5).** Going Conv-4 → Conv-6 → ResNet-10/18/34, the differences between methods on CUB "drastically" reduce. On mini-ImageNet 5-shot, Baseline and Baseline++ with deep backbones beat some meta-learning methods. Deeper networks also lower intra-class variation (Davies–Bouldin index, Appendix A6).
   - *Like you're 5:* With really good glasses, everyone reads the eye chart about equally well, and clever tricks matter less.

6. **Domain shift hurts meta-learning most (Sec. 4.4, Table 3, Fig. 4).** In mini-ImageNet → CUB with ResNet-18, Baseline is best. The authors' explanation: meta-learners learn to learn only from base support sets *within the same dataset*, so they cannot adapt to novel classes that are too different. Baseline "simply replaces and trains a new classifier" on the novel data, so it adapts. Baseline also beat Baseline++ here, "possibly because additionally reducing intra-class variation compromises adaptability". Fig. 4: Baseline becomes *relatively* better as the domain difference grows.
   - *Like you're 5:* A student who memorised "how to do quizzes about animals" struggles with a quiz on car engines. A student who simply studies the five engine examples they are given does better.

7. **Further adaptation helps (Sec. 4.5, Fig. 5).** Adding a Baseline-style adaptation step at test time (train a new softmax classifier on frozen features for MatchingNet/ProtoNet; run 100 update steps for MAML) improves MatchingNet and MAML "significantly", "particularly in the mini-ImageNet → CUB scenario". It "could instead harm ProtoNet under the scenarios with little domain differences". The paper gives these results only as a figure, with no exact numbers in the text.
   - *Like you're 5:* After the general lesson, a little practice on the exact new topic helps, most of all when the topic is very different.

8. **Testing with more ways than training (Appendix A8, Table A6).** Meta-learners trained 5-way lose more accuracy when tested 10-way or 20-way. Baseline++ holds up best.
   - *Like you're 5:* If you only ever practised choosing among 5 options, a 20-option test is a shock.

### Key numbers
**Evaluation protocol (Sec. 4.1):** results averaged over **600 experiments (episodes)**. Each episode samples 5 novel classes, k support images per class, and **16 query images per class**. Baseline/Baseline++ train the new classifier on the support set for **100 iterations, batch size 4**. All methods are trained **from scratch** with Adam (initial learning rate 10⁻³) and standard augmentation (random crop, left-right flip, colour jitter). Baseline/Baseline++ pre-training: 400 epochs, batch 16. Meta-training: 60,000 episodes (1-shot) and 40,000 (5-shot). Tables give 95% confidence intervals (Table 1 caption).

**Table 2: Baseline vs Baseline++** (5-way, Conv-4, with augmentation):

| Method | CUB 1-shot | CUB 5-shot | mini-ImageNet 1-shot | mini-ImageNet 5-shot |
|---|---|---|---|---|
| Baseline | 47.12 ± 0.74 | 64.16 ± 0.71 | 42.11 ± 0.71 | 62.53 ± 0.69 |
| Baseline++ | 60.53 ± 0.83 | 79.34 ± 0.61 | 48.24 ± 0.75 | 66.43 ± 0.63 |
| MatchingNet | 60.52 ± 0.88 | 75.29 ± 0.75 | 48.14 ± 0.78 | 63.48 ± 0.66 |
| ProtoNet | 50.46 ± 0.88 | 76.39 ± 0.64 | 44.42 ± 0.84 | 64.24 ± 0.72 |
| MAML | 54.73 ± 0.97 | 75.75 ± 0.76 | 46.47 ± 0.82 | 62.71 ± 0.71 |
| RelationNet | 62.34 ± 0.94 | 77.84 ± 0.68 | 49.31 ± 0.85 | 66.60 ± 0.69 |

Takeaway (Sec. 4.2): with a *shallow* backbone, Baseline++ improves on Baseline "by a large margin" and is competitive with meta-learning.

**Table 3: cross-domain mini-ImageNet → CUB, 5-shot, ResNet-18:**

| Method | Accuracy |
|---|---|
| **Baseline** | **65.57 ± 0.70** |
| Baseline++ | 62.04 ± 0.76 |
| ProtoNet | 62.02 ± 0.70 |
| RelationNet | 57.71 ± 0.73 |
| MatchingNet | 53.07 ± 0.74 |
| MAML | 51.34 ± 0.72 |

**Table A5: ResNet-18, 5-way 5-shot (same-domain):** mini-ImageNet: Baseline 74.27 ± 0.63, Baseline++ 75.68 ± 0.63, ProtoNet 73.68 ± 0.65, MatchingNet 68.88 ± 0.69, MAML 65.72 ± 0.77, RelationNet 69.83 ± 0.68. CUB: Baseline 82.85 ± 0.55, Baseline++ 83.58 ± 0.54, ProtoNet 86.64 ± 0.51.
- Compare: ProtoNet at ResNet-18 on CUB→CUB 5-shot is **86.64%**, but on mini-ImageNet→CUB it is **62.02%** (Table 3). That drop of roughly 25 points shows how much domain shift can cost.

**Table A4: 1-NN vs softmax head on Baseline features** (mini-ImageNet, Conv-4, 1-NN uses cosine): Baseline 1-shot softmax 42.11 vs 1-NN 44.18; 5-shot softmax 62.53 vs 1-NN 56.68. So the nearest-neighbour rule helped at 1-shot and a trained linear head helped at 5-shot.

**Table A3: Omniglot → EMNIST** (Conv-4, no augmentation, 5-way): 5-shot Baseline 86.00 ± 0.59, ProtoNet 87.04 ± 0.55, RelationNet 88.94 ± 0.54. In this character-to-character shift, meta-learners led at 1-shot, and all methods were comparable at 5-shot (Appendix A3).

**Table 1: re-implementation check:** their re-implementations are within 2% of reported results. Baseline without augmentation: 36.35 (1-shot) / 54.50 (5-shot). With augmentation: 42.11 / 62.53.

### What we use from it in our project
- **Two strong, simple comparisons we must include:**
  1. *Prototype classifier* on frozen features (no training at all).
  2. *Chen-style Baseline*: frozen ResNet-18 plus a new linear (logistic-regression) head trained on the 2K support images. **[Our choice]** Also add a cosine head (Baseline++ style) if time allows.
- **Expect domain shift to matter.** Chen's cross-domain result says a method that *adapts* using the support set (Baseline) beat fixed meta-learned comparisons. Our ImageNet → EL gap is much larger than mini-ImageNet → CUB, so the case for some adaptation (linear head, or fine-tuning later layers) is stronger. That is a hypothesis to test, not a conclusion.
- **Evaluation protocol to copy:** many random episodes (they used 600), a fixed number of queries, and report mean ± 95% CI. **[Our choice]** Because the prototype classifier is very cheap, use at least 600 draws (SimpleShot used 10,000). Use **the same random draws for every method** so the comparisons are paired.
- **Fine-tuning recipe hint:** their head-only fine-tuning was 100 iterations, batch 4, on the support set (Sec. 4.1). That is a reasonable, documented starting point for our "few-shot fine-tuning (head only)" variant.
- **Important difference:** Chen trains every backbone **from scratch on the base classes** (Sec. 4.1). We use **ImageNet-1k pretrained** torchvision weights. Their numbers are context, not something to reproduce.

### Likely interview questions
1. **What is the difference between Baseline and Baseline++?** Only the classifier. Baseline uses a linear layer plus softmax. Baseline++ uses cosine similarity between the feature and per-class weight vectors (with a learnable scale), which reduces intra-class variation (Sec. 3.2). Both freeze the backbone and train a new head on the support set.
2. **What did they find about domain shift?** In mini-ImageNet → CUB with ResNet-18 (Table 3), Baseline (65.57%) beat all meta-learning methods (ProtoNet 62.02%, MAML 51.34%) and Baseline++ (62.04%). As domain difference grows, adapting with the few novel examples matters more (Fig. 4).
3. **Why might meta-learning fail under domain shift?** Meta-learners learn from base support sets drawn from the same dataset, so they cannot adapt to very different novel classes. Baseline retrains a classifier on the new data (Sec. 4.4).
4. **Does a deeper backbone change the conclusions?** Yes. Gaps between methods shrink, especially on CUB, and on mini-ImageNet 5-shot the baselines beat some meta-learners (Sec. 4.3, Table A5).
5. **How many test episodes, and how many queries?** 600 episodes, 5-way, k support plus 16 query images per class (Sec. 4.1), reported with 95% CIs.

---

## 3. Rethinking Few-Shot Image Classification: a Good Embedding Is All You Need? (Tian et al.)

- **Citation:** Yonglong Tian, Yue Wang, Dilip Krishnan, Joshua B. Tenenbaum, Phillip Isola. "Rethinking Few-Shot Image Classification: a Good Embedding Is All You Need?" ECCV 2020. arXiv:2003.11539 (v2, 17 Jun 2020). https://arxiv.org/abs/2003.11539. Code: http://github.com/WangYueFt/rfs/
- **ACCESS:** Full text read (arXiv HTML, https://arxiv.org/html/2003.11539).

### In one paragraph
The authors merge all meta-training classes into one ordinary classification problem, train a network with cross-entropy, then **freeze** it and use its penultimate-layer features. For each test task they fit a simple **logistic-regression** classifier on the support features. They do not fine-tune the network, and they use no test-query information (inductive). This simple method matched or beat the meta-learning methods of the time on miniImageNet, tieredImageNet, CIFAR-FS and FC100. Self-distillation (Born-again style) added about 2–3%. Self-supervised embeddings (MoCo, CMC) came close to supervised ones. Their conclusion: the quality of the embedding is the main factor, not the meta-learning algorithm.

### Key ideas

1. **Learn the embedding by plain classification (Sec. 3.2, Eqs. 4–5).** Merge all meta-training tasks into one dataset D_new and train with cross-entropy. Remove the last layer and use the rest as a fixed feature extractor f_φ.
   - *Like you're 5:* Learn to recognise lots of animals the normal way. Later, your "animal-noticing eyes" help with new animals too.

2. **Per-task base learner = logistic regression on frozen features (Sec. 3.2, Eq. 6).** For each test task, fit W, b by minimising cross-entropy on the support features plus regularisation. They used scikit-learn (Sec. 4.1). They "do not fine-tune the embedding model f_φ during the meta-testing stage".
   - *Like you're 5:* Keep your eyes as they are, and just draw a new dividing line between the two groups of examples.

3. **Inductive, not transductive (Sec. 1).** Unlike transductive fine-tuning (their ref. [9]), they do not use the test data, because inductive learning is "more generally applicable".
   - *Like you're 5:* You answer each question without looking at the other questions on the exam.

4. **L2 normalisation helps (Sec. 4.5, Table 4).** Normalising features onto the unit sphere "consistently improves the 1-shot accuracy by 2% on all datasets".
   - *Like you're 5:* Make every description the same length so only its "direction" counts. Loud and quiet versions of the same song then sound alike.

5. **Logistic regression beats nearest neighbour, especially at 5-shot (Sec. 4.5, 4.7).** Without normalisation, LR is clearly better even at 1-shot. They attribute this to feature scale. With L2 normalisation, LR ≈ NN at 1-shot, but at 5-shot LR is "significantly better than nearest-neighbour even after feature normalization".
   - *Like you're 5:* With one example per group, "closest example" and "draw a line" are about the same. With five examples, a carefully drawn line uses more of the information.

6. **Fine-tuning on the few support images hurt in their comparison (Sec. 4.2).** Ref. [9] pre-trains and then fine-tunes on the support images, reaching 57.73 ± 0.62 (miniImageNet 1-shot, WRN-28-10). Tian et al. used the same architecture *without* fine-tuning and got 61.1 ± 0.86, and conclude that "fine-tuning on small set of samples makes the performance worse". Note this is a same-domain benchmark.
   - *Like you're 5:* Re-learning everything from only five examples can make you forget good general knowledge and over-fit to the five.

7. **Self-distillation (Sec. 3.3, Eqs. 7–8).** Train a new network of the same architecture to match both the true labels and the softened predictions of the previous network: loss = α·cross-entropy + β·KL(student, teacher). Repeat for several "generations". Accuracy improves for the first 2–3 generations and then drops for LR and NN. Normalisation reduces the drop (Sec. 4.6).
   - *Like you're 5:* A student who learns from the teacher's "it's mostly a goat, a bit like a horse" hints learns more than from "goat, yes/no".

8. **Better embeddings mean better few-shot results (Sec. 4.8, Tables 5–6).** More data (train+val) and better networks (ResNet-12, SEResNet-12) consistently help.
   - *Like you're 5:* Better glasses beat a cleverer reading trick.

### Key numbers
- **Evaluation protocol (Sec. 4.2–4.3):** miniImageNet and tieredImageNet: **3 runs, each the mean accuracy of 1,000 randomly sampled tasks; median of the 3 runs reported** (Table 1). CIFAR-FS and FC100: 3 runs of 3,000 tasks each. All 5-way, with 95% CIs. Input 84×84 (Table 1 caption).
- **Table 1 (ResNet-12, 5-way):** miniImageNet: Ours-simple **62.02 ± 0.63** (1-shot) / **79.64 ± 0.44** (5-shot); Ours-distill **64.82 ± 0.60 / 82.14 ± 0.43**. tieredImageNet: simple 69.74 ± 0.72 / 84.41 ± 0.55; distill 71.52 ± 0.69 / 86.03 ± 0.49. Compare MetaOptNet (ResNet-12) 62.64 ± 0.61 / 78.63 ± 0.46 on miniImageNet; Prototypical Networks (Conv-4, train+val) 49.42 ± 0.78 / 68.20 ± 0.66.
- **Table 4 ablation (ResNet-12, accuracy %):**

| Setting | mini 1-shot | mini 5-shot | tiered 1-shot | tiered 5-shot | CIFAR-FS 1-shot | CIFAR-FS 5-shot | FC100 1-shot | FC100 5-shot |
|---|---|---|---|---|---|---|---|---|
| NN | 56.29 | 69.96 | 64.80 | 78.75 | 64.36 | 78.00 | 38.40 | 49.12 |
| LR | 58.74 | 78.31 | 67.62 | 84.77 | 66.92 | 84.78 | 40.36 | 57.23 |
| LR + L2 | 61.56 | 79.27 | 69.53 | 85.08 | 71.24 | 85.63 | 42.77 | 58.86 |
| LR + L2 + Aug | 62.02 | 79.64 | 69.74 | 85.23 | 71.45 | 85.95 | 42.59 | 59.13 |
| LR + L2 + Aug + Distill | 64.82 | 82.14 | 71.52 | 86.03 | 73.89 | 86.93 | 44.57 | 60.91 |

("Aug" = each support image augmented into 5 samples. Note: the tieredImageNet 5-shot "simple" value is 85.23 in Table 4 but 84.41 in Table 1. That discrepancy is in the paper itself.)
- **Table 3 (miniImageNet, ResNet-50):** supervised 57.56 ± 0.79 / 73.81 ± 0.63; MoCo 54.19 ± 0.93 / 73.04 ± 0.61; CMC 56.10 ± 0.89 / 73.87 ± 0.65.
- **Fine-tuning comparison (Sec. 4.2):** [9] fine-tuned 57.73 ± 0.62 vs their frozen same-architecture 61.1 ± 0.86 (miniImageNet 1-shot).
- **Meta-Dataset (Sec. 5, Table 7):** ResNet-18 trained only on the ILSVRC train split (input 128×128). Mean accuracy LR 68.02 vs best previous 60.94. Better on 9 of 10 test datasets. The exception is Aircraft (63.12 for LR vs 68.69 best previous).
- **Multi-task vs merged multi-way (Sec. 4.9):** a multi-task embedding gave 58.53 ± 0.8 vs 62.02 ± 0.63 for the baseline (miniImageNet 1-shot).

### What we use from it in our project
- **Strong support for our core design:** a frozen pretrained embedding plus a simple classifier is a legitimate, competitive approach. It is not a "weak shortcut".
- **Add a logistic-regression head as a second few-shot classifier [Our choice, motivated by Sec. 4.7 / Table 4].** LR beat NN especially at 5-shot, and our K = 10 and 20 are even larger. Compare prototype vs LR at each K. Use scikit-learn as they did.
- **L2-normalise features before both classifiers** (Table 4: +2% at 1-shot). Keep the un-normalised version as an ablation.
- **Inductive protocol:** never use test images to fit anything (normalisation statistics included).
- **Fine-tuning caution:** in-domain, fine-tuning on a few images hurt (Sec. 4.2). Our domain gap is large, so this may not carry over. Chen et al. suggest adaptation matters more under shift. **[Our choice]** Treat "does fine-tuning help at K = 5/10/20 under a big domain shift?" as a real experimental question, using a small learning rate, few steps, and settings chosen without looking at the test set.
- **Variance reporting:** they used runs × tasks (3 × 1,000) and reported 95% CIs. We can report the mean ± std and 95% CI over our draws.

### Likely interview questions
1. **What is the "simple baseline"?** Train a classifier on all base classes merged together, freeze it, and fit logistic regression on the support features of each new task. No meta-learning and no fine-tuning (Sec. 3.2).
2. **Does it beat meta-learning?** On their benchmarks, yes or comparably: miniImageNet 62.02 / 79.64 vs MetaOptNet 62.64 / 78.63, with distillation 64.82 / 82.14 (Table 1).
3. **Why logistic regression instead of nearest neighbour?** LR was clearly better in Table 4 (for example 78.31 vs 69.96 at mini 5-shot). After L2 normalisation they are similar at 1-shot, but LR stays better at 5-shot (Sec. 4.7).
4. **Did they fine-tune?** No. They report that the fine-tuned method [9] got 57.73 while their frozen version of the same architecture got 61.1, so fine-tuning on few samples hurt there (Sec. 4.2).
5. **What does "inductive" mean for them?** They do not use any test (query) data when classifying. They chose this because it is "more generally applicable" (Sec. 1).

---

## 4. SimpleShot

- **Citation:** Yan Wang, Wei-Lun Chao, Kilian Q. Weinberger, Laurens van der Maaten. "SimpleShot: Revisiting Nearest-Neighbor Classification for Few-Shot Learning." arXiv:1911.04623 (v2, 16 Nov 2019). https://arxiv.org/abs/1911.04623. Code: https://github.com/mileyan/simple_shot
- **ACCESS:** Full text read (arXiv HTML, https://arxiv.org/html/1911.04623), including Appendix A (meta-iNat).

### In one paragraph
The paper trains a standard CNN with cross-entropy on the base classes, with no meta-learning. It then classifies novel-class queries with a **nearest-neighbour / nearest-centroid** rule using Euclidean distance on the features. The key finding is that two simple feature transformations, **centering** (subtracting the mean base-class feature) and **L2 normalisation**, raise accuracy a lot. With these, the plain nearest-centroid classifier matches or beats many more complex meta-learning methods on miniImageNet, tieredImageNet and CIFAR-100. It is essentially our project's classifier, so it is the most directly relevant paper.

### Key ideas

1. **Nearest-neighbour rule, then nearest centroid for multi-shot (Sec. 2, Eq. 1).** One-shot: the label is that of the closest support feature, y(x̂) = argmin_c d(x̂, x̂_c). Multi-shot: average each class's support features into a centroid and treat the centroid as the single example. This is the same as a prototype classifier.
   - *Like you're 5:* Find the "typical" example of each group and pick the closest one.

2. **Distance = Euclidean (Sec. 2.1).** d(x̂, x̂') = ‖x̂ − x̂'‖₂.
   - *Like you're 5:* Straight-line distance, like measuring with a ruler.

3. **Centering (Sec. 2.1).** Compute the mean feature x̄ over the *base-class training set*, and subtract it from every feature: x̂ ← x̂ − x̄. On its own this does **not** change Euclidean distances (every point moves by the same amount), but it matters when combined with L2 normalisation.
   - *Like you're 5:* Before comparing cookies, subtract the "average cookie" so you only look at how each cookie is *different* from normal.

4. **L2 normalisation (L2N) (Sec. 2.1).** x̂ ← x̂ / ‖x̂‖₂, so every feature has length 1 and lies on the unit sphere. After this only the direction of the vector matters for comparisons.
   - *Like you're 5:* Shrink or stretch every arrow to the same length, so you compare only where the arrows point.

5. **CL2N = center, then L2-normalise.** Centering first means normalisation measures direction *relative to the average feature* rather than relative to the origin. **[General knowledge]** Features after a ReLU are all non-negative, so without centering they all point into the same corner of space. Centering spreads the directions out. This intuition is mine, not stated in the paper.
   - *Like you're 5:* If everyone stands in the same corner of the room, "which way are you from the door" doesn't separate them. Measure from the middle of the crowd instead.

6. **Results do not depend on training length (Sec. 3.2, Fig. 1).** For a DenseNet trained for 90 epochs, CL2N beats UN and L2N throughout training (1-shot 5-way, 10,000 validation tasks).
   - *Like you're 5:* The trick works whether the student studied a little or a lot.

7. **Transformations also help ProtoNet features (Sec. 3.2, Table 4).** Applying CL2N after training a Conv-4 ProtoNet gives a small gain.
   - *Like you're 5:* Even a student trained with the fancy method benefits from the same tidy-up step.

8. **Not always positive (Appendix A).** On meta-iNat (227-way, long-tailed), L2N helped, but CL2N did not improve further. (The appendix text calls it "centering after L2-normalization", while the main text defines CL2N as centering *then* L2N. Note the wording difference.)
   - *Like you're 5:* A trick that helps on most quizzes may not help on every quiz. Check on yours.

### Key numbers
- **Evaluation protocol (Sec. 3.1):** **10,000** K-shot C-way tasks from the novel classes. Each task has C novel classes, K support images and **15 query images per class**. Focus on 1-shot and 5-shot, 5-way. Report average accuracy and a **95% confidence interval**. The CIs are about ±0.2 because of the 10,000 tasks (Tables 1–3). Compare ±0.6–0.8 for 600-episode results.
- **Training:** backbones trained **from scratch** for 90 epochs on the base classes (SGD, lr 0.1, batch 256). Their ResNet-18 is modified: the first two down-sampling layers are removed and the first conv is 3×3 instead of 7×7 (Sec. 3.1). This is not the same as torchvision's ImageNet ResNet-18.
- **Effect of normalisation, miniImageNet 5-way (Table 1):**

| Backbone | UN 1-shot | L2N 1-shot | CL2N 1-shot | UN 5-shot | L2N 5-shot | CL2N 5-shot |
|---|---|---|---|---|---|---|
| Conv-4 | 33.17 ± 0.17 | 48.08 ± 0.18 | 49.69 ± 0.19 | 63.25 ± 0.17 | 66.49 ± 0.17 | 66.92 ± 0.17 |
| ResNet-10 | 54.45 ± 0.21 | 57.85 ± 0.20 | 60.85 ± 0.20 | 76.98 ± 0.15 | 78.73 ± 0.15 | 78.40 ± 0.15 |
| **ResNet-18** | **56.06 ± 0.20** | **60.16 ± 0.20** | **62.85 ± 0.20** | **78.63 ± 0.15** | **79.94 ± 0.14** | **80.02 ± 0.14** |
| WRN | 57.26 ± 0.21 | 61.22 ± 0.21 | 63.50 ± 0.20 | 78.99 ± 0.14 | 81.00 ± 0.14 | 80.33 ± 0.14 |
| MobileNet | 55.70 ± 0.20 | 59.43 ± 0.20 | 61.30 ± 0.20 | 77.46 ± 0.15 | 78.00 ± 0.15 | 78.37 ± 0.15 |
| DenseNet | 57.81 ± 0.21 | 61.49 ± 0.20 | 64.29 ± 0.20 | 80.43 ± 0.15 | 81.48 ± 0.14 | 81.50 ± 0.14 |

  Pattern: normalisation helps most at **1-shot**. At 5-shot the gain is smaller, and CL2N vs L2N is mixed (for example ResNet-10 and WRN 5-shot: L2N slightly higher).
- **Text summary (Sec. 3.2):** L2N gives "accuracy gains of at least 3%"; CL2N adds "another improvement of 1−3%".
- **tieredImageNet ResNet-18 (Table 2):** UN 62.69 / 83.27; L2N 68.64 / 84.47; CL2N 69.09 / 84.58 (1-shot / 5-shot).
- **CIFAR-100 ResNet-10 (Table 3):** UN 36.38 / 52.67; L2N 38.47 / 53.34; CL2N 40.13 / 53.63.
- **ProtoNet + transforms (Table 4, Conv-4, miniImageNet, 10,000 rounds):** 1NN (UN; ours) 49.56 / 67.79; L2N 49.55 / 67.84; CL2N 50.12 / 68.51.
- **meta-iNat (Appendix Table 5), ResNet-18 per-class accuracy:** UN 55.33, L2N 56.03, CL2N 55.83.

### What we use from it in our project
- **This is our classifier.** Nearest centroid with Euclidean distance on CNN features, no meta-learning.
- **Feature normalisation ablation (must do):** UN vs L2N vs CL2N, at each K ∈ {5, 10, 20}. SimpleShot's gains were largest at 1-shot and smaller at 5-shot, so at K = 10–20 the gain may be small. Report what we observe.
- **Centering mean, an adaptation we must explain [Our choice].** SimpleShot centers with the mean of the *base-class* (training) features. Our "base" is ImageNet, and ImageNet's mean feature may be a poor centre for EL images. Options:
  - (a) mean of the current episode's **support set** (only labelled data; fully inductive);
  - (b) mean of an **unlabelled pool of ELPV training images**, never the test images (this uses unlabelled target-domain data, which must be stated);
  - (c) the ImageNet mean.

  Whichever we pick, state it and never compute it from test images.
- **Note on L2N + prototype [General knowledge]:** if features are L2-normalised, the average of two unit vectors is shorter than 1. The distance to the prototype then depends slightly on the prototype's length, not only the angle. Optionally re-normalise the prototypes. Mention which variant we use.
- **Number of draws:** SimpleShot shows that 10,000 tasks shrink the CI to about ±0.2. Our nearest-centroid step is essentially free once features are cached, so **[Our choice]** use a large number of draws (≥ 1,000) for the prototype method. Fine-tuning variants are costlier, so they may need fewer draws, and that should be reported.

### Likely interview questions
1. **What exactly is CL2N?** Subtract the mean base-class feature (centering), then divide by the L2 norm. Then classify with Euclidean nearest neighbour or nearest centroid (Sec. 2.1, 3.1).
2. **Centering alone doesn't change Euclidean distances, so why does it help?** Correct, alone it doesn't (Sec. 2.1). It matters when combined with L2N, because normalisation then measures directions relative to the data's centre rather than the origin.
3. **How large is the effect?** miniImageNet ResNet-18 1-shot: 56.06 (UN) → 60.16 (L2N) → 62.85 (CL2N). 5-shot: 78.63 → 79.94 → 80.02 (Table 1). Larger at 1-shot.
4. **Why 10,000 test tasks?** It follows LEO [29] and gives tight 95% CIs (about ±0.2 vs ±0.8 with 600 tasks). Tables 1–3 mark which results use 600 vs 10,000 rounds.
5. **Is it meta-learning?** No. The network is trained only with standard cross-entropy on the base classes, then nearest neighbour is applied to the (transformed) features (Sec. 2).

---

## 5. Matching Networks

- **Citation:** Oriol Vinyals, Charles Blundell, Timothy Lillicrap, Koray Kavukcuoglu, Daan Wierstra. "Matching Networks for One Shot Learning." NeurIPS 2016. arXiv:1606.04080 (v2, 29 Dec 2017). https://arxiv.org/abs/1606.04080
- **ACCESS:** Full text read (arXiv HTML, https://arxiv.org/html/1606.04080). Appendices A–D were listed but I only skimmed them; the numbers below are from the main text.

### In one paragraph
Matching Networks map a small labelled support set and an unlabelled query directly to a label, with no fine-tuning for new classes. The prediction is an **attention-weighted sum of the support labels**. The attention is a softmax over cosine similarities between the embedded query and each embedded support example. Optionally, "full context embeddings" (FCE) let the embeddings depend on the whole support set, via LSTMs. The other key idea is the training principle "test and train conditions must match": train on **episodes** that look like the test task. The paper also introduced **miniImageNet**. It reported large gains for one-shot learning on Omniglot and ImageNet, and showed a failure case: fine-grained dog classes in ImageNet.

### Key ideas

1. **Prediction = attention-weighted vote of the support labels (Sec. 2.1, Eq. 1).** ŷ = Σ_i a(x̂, x_i) y_i. In words: the predicted label distribution is a weighted average of the support labels (one-hot), with larger weights for support images more similar to the query. This covers kernel density estimation and k-nearest-neighbours as special cases.
   - *Like you're 5:* Every example photo "votes" for its own label. Photos that look more like the new image get louder votes.

2. **Attention = softmax over cosine similarity (Sec. 2.1.1).** a(x̂, x_i) = exp(c(f(x̂), g(x_i))) / Σ_j exp(c(f(x̂), g(x_j))), where c is cosine similarity and f, g are embedding networks (possibly the same).
   - *Like you're 5:* How loud each vote is depends on how closely the arrows of the two pictures point the same way.

3. **Non-parametric: new classes need no retraining (Sec. 2.1, 2.2).** Since the classifier is built from the support set at test time, "our model does not need any fine tuning on the classes it has never seen". The memory grows with the support set.
   - *Like you're 5:* Rather than rewriting your brain for each new animal, you keep the example photos on the table and compare.

4. **Full Context Embeddings (FCE) (Sec. 2.1.2).** g(x_i, S) uses a bidirectional LSTM over the support set, and f(x̂, S) uses an attention-LSTM, so each embedding takes the other examples into account. On miniImageNet, FCE improved accuracy by "around two percentage points". On Omniglot it "did not seem to help much" (Sec. 4.1).
   - *Like you're 5:* You describe each photo differently depending on what the other photos on the table look like.

5. **Episodic training: "test and train conditions must match" (Sec. 1, Sec. 2.2, Eq. 2).** Sample a label set L (for example {cats, dogs}), then a support set S and a batch B from L, and maximise the log-probability of B's labels given S. This "is a form of meta-learning".
   - *Like you're 5:* To get good at quick quizzes, practise with quick quizzes.

6. **A warning about distribution shift (Sec. 2.2, Sec. 4.1.2).** "As T′ diverges far from the T from which we sampled to learn θ, the model will not work." Their dogs experiment shows this: trained on non-dog ImageNet classes and tested on fine-grained dog classes, Matching Nets did slightly *worse* than the Inception baseline.
   - *Like you're 5:* Practising quizzes on "animal vs vehicle" doesn't fully prepare you for "which dog breed?".

7. **Fine-tuning on the support set "yields massive overfitting" (Sec. 4.1),** although with heavily regularised networks it can give small extra gains.
   - *Like you're 5:* Memorising five flashcards too hard makes you bad at anything slightly different.

8. **miniImageNet introduced (Sec. 4.1.2).** 60,000 colour images, 84×84, 100 classes × 600 images. This paper used 80 training and 20 test classes. Later work (Ravi & Larochelle split, used by Snell, Chen, Tian, SimpleShot) uses 64/16/20, so the numbers in this paper are not directly comparable with later tables.
   - *Like you're 5:* They built a smaller practice version of a huge test so more people could try it.

### Key numbers
- **Omniglot (Table 1):** Matching Nets (cosine, no fine-tune) 98.1% / 98.9% (5-way 1/5-shot), 93.8% / 98.5% (20-way 1/5-shot). Baseline Classifier (cosine, no fine-tune) 80.0 / 95.0 / 69.5 / 89.1. Convolutional Siamese Net (no fine-tune) 96.7 / 98.4 / 88.0 / 96.5.
- **miniImageNet 5-way (Table 2, this paper's 80/20 split):** Matching Nets cosine, no fine-tune 41.2% / 56.2%; cosine (FCE), no fine-tune 44.2% / 57.0%; FCE + fine-tune 46.6% / 60.0%. Baseline Classifier cosine, no fine-tune 36.6% / 46.0%. Pixels 23.0% / 26.6%.
- **Full ImageNet 5-way 1-shot (Table 3):** L_rand: Inception classifier 87.6% → Matching Nets (FCE) 93.2%. **L_dogs: Inception 59.8% vs Matching Nets 58.8%** (about 1% worse, Sec. 4.1.2). The Inception Oracle (trained on all classes) is ≈99%.
- **Omniglot → MNIST (10-way 1-shot, Sec. 4.1.1):** Baseline Classifier ~63%, Siamese 70% (as reported by its authors), Matching Nets 72%.
- **Penn Treebank one-shot language task (Sec. 4.1.3):** 32.4%, 36.1%, 38.2% for k = 1, 2, 3; LSTM-LM oracle 72.8%; chance 20%.
- The paper does **not** state the number of test episodes or give confidence intervals. (Later papers report the CIs for Matching Nets, for example 43.56 ± 0.84 / 55.31 ± 0.73 in Snell Table 2, citing Ravi & Larochelle.)

### What we use from it in our project
- **Vocabulary and framing:** support set, query set ("batch"), N-way k-shot, chance = 1/N, episodes. Our task is 2-way, so chance is 50%.
- **A useful negative result for our discussion:** the L_dogs result (Sec. 4.1.2) is an early example of few-shot methods struggling when test classes are fine-grained or differ from training. Defect vs functional solar cells is a fine-grained, out-of-domain distinction.
- **The fine-tuning warning ("massive overfitting")** supports careful regularisation in our few-shot fine-tuning runs (small learning rate, few steps, possibly fine-tune only the last block).
- **[Our choice]** We do not implement Matching Networks. We cite it for the problem definition and to explain why our prototype classifier is a non-parametric, no-retraining method.

### Likely interview questions
1. **How does a Matching Network classify?** Its prediction is a weighted sum of support labels, with weights from a softmax over cosine similarities between query and support embeddings (Eq. 1, Sec. 2.1.1).
2. **Why train on episodes?** Because "test and train conditions must match". Training on small few-shot tasks teaches the model to learn from small support sets (Sec. 1, 2.2).
3. **How does it relate to prototype classifiers?** Matching Nets compare to every support example. Prototype classifiers compare to one class mean. At 1-shot they are equivalent (Snell Sec. 2.5).
4. **Where did it fail?** On fine-grained dog classes, 58.8% vs 59.8% for the Inception baseline. The authors attribute this to training support sets coming from a random label distribution while the test set is fine-grained (Sec. 4.1.2).
5. **Does it need fine-tuning for new classes?** No, it is non-parametric over the support set (Sec. 2.2). The authors also tried fine-tuning: it "yields massive overfitting" but can give small gains with heavy regularisation (Sec. 4.1).

---

## 6. Grad-CAM

- **Citation:** Ramprasaath R. Selvaraju, Michael Cogswell, Abhishek Das, Ramakrishna Vedantam, Devi Parikh, Dhruv Batra. "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization." ICCV 2017; extended version arXiv:1610.02391 (v4, 3 Dec 2019). https://arxiv.org/abs/1610.02391. Code: https://github.com/ramprs/grad-cam/
- **ACCESS:** Full text read (arXiv HTML v4, https://arxiv.org/html/1610.02391), including Appendices B (ablations) and G (ResNets). Section numbers below refer to v4.

### In one paragraph
Grad-CAM produces a coarse heatmap showing which image regions support a chosen output (for example a class score). Take the gradient of that score with respect to the feature maps of a convolutional layer, usually the last one. **Average the gradients over space** to get one importance weight per feature map (channel). Take the **weighted sum** of the feature maps and apply a **ReLU**. The result is a low-resolution map (for example 14×14 for VGG), which is upsampled and overlaid on the image. It works with any CNN without changing the architecture or retraining, and it generalises CAM. Multiplying it with Guided Backpropagation gives "Guided Grad-CAM", a high-resolution, class-specific view. The paper evaluates localisation, faithfulness (correlation with occlusion maps) and human trust, and shows Grad-CAM uncovering dataset bias.

### Key ideas

1. **Weights = global-average-pooled gradients (Sec. 3, Eq. 1).** α_k^c = (1/Z) Σ_i Σ_j ∂y^c / ∂A^k_ij. In words: for class c, backpropagate the score y^c (taken **before the softmax**) to feature map k of the chosen conv layer. That gives one gradient value per spatial position. Average them all. The single number α_k^c says how important channel k is for class c.
   - *Like you're 5:* Ask every "detector" in the network: "if you got a bit stronger, would the 'defective' score go up?" Average its answers over the whole picture to get its importance.

2. **Heatmap = ReLU(weighted sum of feature maps) (Sec. 3, Eq. 2).** L^c = ReLU(Σ_k α_k^c A^k). In words: add up the channel maps, each scaled by its importance, and keep only positive values. The map has the conv layer's resolution (14×14 for VGG-16/AlexNet last conv) and is upsampled to the image size for display.
   - *Like you're 5:* Stack the detectors' maps, louder detectors counting more, and colour in where the total is positive. That is "where the network looked".

3. **Why the ReLU (Sec. 3; Appendix B Table 3).** Only features with a *positive* influence on the class are wanted. Negative regions "are likely to belong to other categories". Removing the ReLU raised top-1 localisation error from 59.65% to 74.98% in their ablation.
   - *Like you're 5:* We only colour the clues that say "yes, defective", not the clues that say "no".

4. **Why the last convolutional layer (Sec. 3, footnote 3; Appendix B; Appendix G).** Last conv layers balance high-level meaning with spatial detail. Maps get "progressively worse" at earlier layers. For ResNets, Grad-CAM localises well in the last block set but "fails to localize" in earlier block sets with different spatial resolution, with "similar trends" for ResNet-18 and ResNet-50 (Appendix G).
   - *Like you're 5:* Early layers see tiny edges. The last layer sees "this looks like a crack here", and that is the level we want explained.

5. **Grad-CAM generalises CAM (Sec. 3.1, Eqs. 3–11).** For networks where GAP'd feature maps feed straight into a linear layer, the Grad-CAM weights equal the CAM class weights up to a constant 1/Z. Grad-CAM needs no architecture change and no retraining. CAM does need them, and that costs accuracy: CAM's VGG-16 has 2.98% worse top-1 classification (Sec. 4.1).
   - *Like you're 5:* CAM only works on one special kind of machine. Grad-CAM is a universal adaptor that gives the same answer on that machine and also works on others.

6. **Any differentiable output can be explained (Sec. 3).** "y^c need not be the class score … It could be any differentiable activation."
   - *Like you're 5:* You can ask "what made you say X?" for any answer the network gives, as long as you can trace it back with gradients.

7. **Guided Grad-CAM (Sec. 3.2).** Multiply element-wise the (upsampled) Grad-CAM map with Guided Backpropagation. The result is both high-resolution and class-discriminative. Guided Backprop alone is detailed but not class-discriminative (Fig. 1b vs 1h look alike).
   - *Like you're 5:* Grad-CAM says *where* (blurry spotlight). Guided Backprop shows sharp *details*. Multiply them for sharp details only inside the spotlight.

8. **Counterfactual explanations (Sec. 3.3, Eq. 12).** Use *negative* gradients to highlight regions that push the network *away* from the class.
   - *Like you're 5:* "Which parts of the picture make you doubt it's a cat?"

9. **Diagnosing bias (Sec. 6.3).** A VGG-16 fine-tuned for doctor vs nurse used faces and hairstyles (gender) as cues. Grad-CAM revealed this. Rebalancing the training data improved test accuracy and moved attention to relevant regions (white coat, stethoscope).
   - *Like you're 5:* The heatmap caught the network "cheating" by looking at the wrong thing, so the training photos could be fixed.

10. **Faithfulness vs interpretability (Sec. 5.3).** A good explanation should reflect what the model really does (faithful) and be understandable (interpretable). They check faithfulness by rank correlation with occlusion maps (masking image patches and watching the score change).
    - *Like you're 5:* A good excuse is true *and* easy to understand. They tested "true" by covering parts of the picture and seeing if the answer changed where the heatmap said it would.

### Key numbers
- **Weakly-supervised localisation, ILSVRC-15 val (Table 1; maps binarised at 15% of max, box around the largest segment, Sec. 4.1):** VGG-16 top-1 / top-5 localisation error: **Grad-CAM 56.51 / 46.41**, CAM 57.20 / 45.14, c-MWP 70.92 / 63.04, Backprop 61.12 / 51.46. Classification error: VGG-16 30.38 / 10.89 vs CAM-modified 33.40 / 12.20. AlexNet: Grad-CAM 68.3 / 56.6 vs c-MWP 92.6 / 89.2.
- **Weakly-supervised segmentation (Sec. 4.2):** PASCAL VOC 2012 IoU **49.6** with Grad-CAM seeds vs 44.6 with CAM seeds.
- **Pointing game (Sec. 4.3):** **70.58%** for Grad-CAM vs 60.30% for c-MWP.
- **Human class-discrimination study (Sec. 5.1, Table 2):** 43 AMT workers, 90 image-category pairs (360 visualisations), 9 ratings each. Guided Grad-CAM **61.23%** vs Guided Backprop 44.44%. Deconvolution 53.33% → Deconvolution Grad-CAM 60.37%.
- **Trust study (Sec. 5.2):** 54 AMT workers. Relative reliability score for VGG-16 over AlexNet: Guided Backprop +1.00 vs Guided Grad-CAM **+1.27** (scale −2 to +2), using only cases where both models predicted correctly.
- **Faithfulness (Sec. 5.3):** rank correlation with occlusion maps over 2,510 PASCAL 2007 val images: Grad-CAM **0.254**, Guided Grad-CAM **0.261** vs Guided Backprop 0.168, c-MWP 0.220, CAM 0.208.
- **Bias case study (Sec. 6.3):** 250 images per class from an image search engine; biased model **82%** test accuracy; search data were 78% male for "doctor" and 93% female for "nurse"; after rebalancing, **90%** test accuracy.
- **Ablations (Appendix B, Table 3, top-1 localisation error, 10 crops):** Grad-CAM 59.65; without ReLU 74.98; absolute gradients 58.19; GMP instead of GAP 59.96; Deconv-ReLU 83.95; Guided-ReLU 59.14.

### What we use from it in our project
- **Target layer:** the last convolutional block of ResNet-18 (torchvision `layer4`). **[General knowledge]** At 224×224 input its output is 512 channels × 7×7, so maps are coarse (7×7 upsampled). Mention this limitation. Fine cracks may look like blobs. Appendix G supports using the last block set and warns that earlier ResNet blocks localise poorly.
- **What score to explain:**
  - *Fine-tuned models:* the pre-softmax logit of the "defective" class (Sec. 3: y^c before softmax).
  - *Prototype classifier:* **[Our adaptation; the paper allows any differentiable output, Sec. 3]** use the score s_c = −‖f(x) − c_c‖² (the logit inside the prototype softmax), or the margin s_defective − s_functional. Backpropagate through the frozen ResNet-18 to `layer4`. The prototypes are treated as constants.
- **Keep the ReLU and GAP-of-gradients exactly as in Eqs. 1–2** (both are justified by the ablations).
- **Sanity and faithfulness checks [Our choice, inspired by Sec. 5.3 and 6.3]:** look for "shortcut" cues (cell borders, busbars, image edges, brightness) rather than defects. Optionally run a simple occlusion check on a few images. Grad-CAM shows *where* the network looks. It does **not** prove the reason is correct. Say this in the interview.
- **Use Grad-CAM qualitatively** on correct and incorrect predictions (as in Sec. 6.1). Do not claim localisation accuracy unless we have defect masks.

### Likely interview questions
1. **Write the Grad-CAM formula in words.** Backprop the class score (pre-softmax) to the last conv feature maps. Average each channel's gradient over space to get weights α_k. Heatmap = ReLU(Σ_k α_k A^k), then upsample (Eqs. 1–2).
2. **Why the last conv layer?** It mixes high-level semantics with spatial information. Earlier layers give worse maps (Sec. 3, Appendix B). For ResNets, earlier block sets fail to localise (Appendix G).
3. **Why the ReLU?** To keep only regions that increase the class score. Without it, top-1 localisation error rose from 59.65% to 74.98% (Appendix B Table 3).
4. **How is it different from CAM?** CAM needs a GAP → linear architecture and retraining. Grad-CAM works on any CNN and reduces to CAM in that special case (Sec. 3.1).
5. **How can you use Grad-CAM with a prototype classifier that has no class weights?** Grad-CAM only needs a differentiable score (Sec. 3). The negative squared distance to a prototype is differentiable with respect to the features, and so with respect to the layer4 maps. That design choice is ours, not the paper's.

---

## Our project vs these papers

**1. 2-way, not 5-way.** All the benchmark numbers above are 5-way (chance 20%), mostly at 1-shot and 5-shot. Ours is 2-way (chance 50%) at K = 5, 10, 20. Our accuracies will not be comparable with miniImageNet numbers. **[Our choice]** Also report per-class or balanced metrics (for example balanced accuracy, F1 or recall on "defective"), because a 2-class task can show high accuracy from a biased classifier. Check the class balance of our test set and state it.

**2. The "novel classes" are not new object categories.** In miniImageNet the test classes are object categories (dogs, boats…) of the same kind as the training classes. Our classes, "defective" and "functional", are both "a solar cell", and they differ by small local patterns (cracks, dark regions). That makes ours closer to **fine-grained** classification. Matching Networks' dog result (Sec. 4.1.2: 58.8% vs 59.8% for the baseline) and Chen's CUB experiments are the closest analogues.

**3. Domain shift is much larger than in any benchmark here.** Chen et al.'s cross-domain case (mini-ImageNet → CUB) is natural photos → natural photos of birds. Ours is ImageNet colour photos → **grayscale EL images**, a different imaging process. What Chen found (Sec. 4.4–4.5, Table 3, Fig. 4–5):
   - Under domain shift, the plain **Baseline** (frozen features + a new linear classifier trained on the support set) beat all meta-learning methods (65.57% vs ProtoNet 62.02%, MAML 51.34%, 5-shot, ResNet-18).
   - The Baseline's relative advantage **grows as domain difference grows** (Fig. 4). "As the domain difference grows larger, the adaptation based on a few novel class instances becomes more important."
   - Adding test-time adaptation helped MatchingNet and MAML, "particularly in the mini-ImageNet → CUB scenario" (Sec. 4.5).
   - ProtoNet with ResNet-18 dropped from 86.64% (CUB → CUB, Table A5) to 62.02% (mini-ImageNet → CUB, Table 3), both 5-way 5-shot.

   **What this implies for us (a hypothesis, not a result):** a prototype classifier on frozen ImageNet features may lose a lot of accuracy on EL images. Some adaptation (a trained linear head, or carefully regularised fine-tuning) may help more than it does on same-domain benchmarks. Our experiment tests exactly this. Tian et al.'s "fine-tuning hurt" result (Sec. 4.2) was same-domain, so it does not settle the question for us.

**4. Pretraining is different.** Chen and SimpleShot train backbones **from scratch on the base classes** of the benchmark. Their ResNets are also modified for 84×84 inputs (SimpleShot Sec. 3.1). We use standard **ImageNet-1k pretrained** ResNet-18 at its usual input size. **[General knowledge]** Grayscale EL images must be replicated to 3 channels and normalised with ImageNet statistics. State this.

**5. Centering has no obvious "base set".** SimpleShot centers with the base-class mean. For us, choose and state a source (support set, unlabelled ELPV training pool, or ImageNet), and never use test images. Run the ablation UN / L2N / CL2N.

**6. No test-time leakage (inductive).** As in Tian et al. and SimpleShot: build prototypes, normalisation statistics and any classifier only from the support set (plus, if declared, unlabelled non-test training images).

**7. How to report variance (protocols from the papers):**
   - Snell: 600 episodes (miniImageNet) / 1,000 (Omniglot), 95% CI.
   - Chen: 600 episodes, 16 queries per class, 95% CI.
   - Tian: 3 runs × 1,000 tasks (median of runs), 95% CI.
   - SimpleShot: 10,000 tasks, 15 queries per class, 95% CI (about ±0.2).

   **[Our choice]** For each K, draw ≥ 1,000 random support sets for the prototype method (it is cheap with cached features) and evaluate each on a **fixed held-out test set** (or a fixed number of queries per class). Report mean ± std and 95% CI ≈ mean ± 1.96·std/√(number of draws) **[standard statistics; the papers report 95% CIs but do not give the formula]**. Use the **same draws for every method** so the comparison is paired. Report full-data fine-tuning (one training run per seed, a few seeds) as an upper reference.

**8. What "fine-tuning" means.** In Chen et al., "fine-tuning" means **training a new classifier head with the backbone frozen** (Sec. 3.1). Tian et al. and Matching Networks use "fine-tuning" for **updating the network itself** on the support set. In our write-up, name both variants clearly: (a) linear probe / new head only; (b) fine-tuning backbone layers.

**9. Explanations.** Grad-CAM was evaluated on natural-image classifiers (VGG, AlexNet, GoogLeNet, ResNets). For EL images, use it to check whether the model looks at defects or at shortcuts (Sec. 6.3 shows a shortcut-finding example). The ResNet-18 `layer4` map is coarse (7×7), so present it as a qualitative tool.
