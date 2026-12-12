# Paper notes

Study notes for every source in [`../reading-list.md`](../reading-list.md). For each source:
a one-paragraph summary, key ideas, each followed by a **"Like you're 5"** example, exact numbers with
table/section references, what this project uses from it, and likely interview questions.

| File | Sources | Access |
|---|---|---|
| [01-dataset.md](01-dataset.md) | ELPV README; Deitsch et al. 2019 (classification); Buerhop-Lutz et al. 2018 (benchmark); Deitsch et al. 2021 (segmentation) | full text, except Buerhop-Lutz 2018 (abstract + page previews) |
| [02-evaluation-and-baselines.md](02-evaluation-and-baselines.md) | scikit-learn common pitfalls; Kapoor & Narayanan 2022 (leakage); Ojala et al. 2002 (LBP); Dalal & Triggs 2005 (HOG) | full text |
| [03-pytorch-and-cnns.md](03-pytorch-and-cnns.md) | PyTorch Learn the Basics; Transfer Learning tutorial; CS231n notes; He et al. 2015 (ResNet); Yosinski et al. 2014 | full text |
| [04-few-shot-and-gradcam.md](04-few-shot-and-gradcam.md) | Prototypical Networks; A Closer Look at Few-shot Classification; Rethinking Few-Shot; SimpleShot; Matching Networks; Grad-CAM | full text |
| [05-waseda-labs.md](05-waseda-labs.md) | Prof. Hu (8 papers), Prof. Fujimura (2), Assoc. Prof. Ieiri (2) | mixed: see each paper's ACCESS line |

## Read these warnings first

- **Who led which paper.** On several papers the Waseda professor is a middle author (for example Prof. Hu is 5th of 6 on DGFN 2025 and on the ESWA 2026 attention-prompt paper). Papers where Prof. Hu is the **last author**, which usually means the lab led the work: IET CV 2022 and ICPR 2022 (triplet networks), KBS 2021 and PRCV 2026 (MAP / priors for few-shot). Do not describe a co-authored paper as "the lab's method".
- **Abstract-only papers.** Where a note says `ACCESS: abstract only` or `metadata only`, do not describe that paper's method beyond the abstract. Open these in a normal browser (they are open access but blocked automated download): IET CV 2022 (doi:10.1049/cvi2.12109), KBS 2021 (doi:10.1016/j.knosys.2021.107129), IJEPES 2025 (doi:10.1016/j.ijepes.2025.110547).
- **The ELPV authors split randomly by cell, not by module.** Their published numbers (CNN 88.42% accuracy, SVM 82.44%) are therefore not directly comparable with our module-level block split.
- **Dataset discrepancies.** The 2018 benchmark abstract says 2,426 cells; everything else says 2,624. The 2021 segmentation paper swaps the module counts (26 mono / 18 poly); the others say 18 mono / 26 poly, which matches our 18 mono + 26 poly blocks.
- Text marked **[Project note]**, **[Our choice]** or **[General knowledge]** is the note-writer's reasoning, not a claim from the paper.
