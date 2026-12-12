"""Can the WORDS "cracked solar cell" help when we have only K labelled images?

CLIP (Radford et al. 2021) maps images and text into the same space, so a
sentence describing a class gives a guess of where that class's images lie
before any labelled image is seen. PMCE (arXiv 2601.14111, 2026, with
Yuqing Hu) uses class-name embeddings as the prior of a MAP estimate. We
test the simplest version of that idea on ELPV electroluminescence (EL)
images, which look nothing like CLIP's web photos: a hard test for it.

Everything below was FIXED BEFORE RUNNING (2026-12-12); prompts were not
tuned on any result. Per-prompt zero-shot AUCs are reported only to show
how sensitive the result is to wording, never to pick prompts.

Features: CLIP ViT-B/16 image embeddings (src/backbones.py), L2-normalised.
Text: mean of the L2-normalised embeddings of each class's prompts, then
L2-normalised again (standard CLIP prompt ensembling).

Methods (same block folds and same support sets as src/fewshot.py):
  zero_shot        no labels at all: score = cos(image, defective text)
                   - cos(image, functional text)                      (K = 0)
  proto            cosine prototypes from the K support images
  text_map_proto   MAP prototype with the text as prior:
                     p_c = (K * support mean_c + kappa * prior_c) / (K + kappa)
                   CLIP image and text embeddings sit in two separate
                   regions ("modality gap", Liang et al., NeurIPS 2022), so
                   the prior is the text direction moved into the image
                   region: prior_c = t_c - mean(t_0, t_1) + mean image
                   embedding of the unlabelled training pool. kappa = 5,
                   as in src/cross_type.py.
  proto_plus_text  proto score + zero_shot score (equal weights; the
                   "add a text logit" idea of Tip-Adapter, Zhang et al. 2022)
  darkness_rule    label-free reference: "darker cell = defective" (mean intensity,
                   direction fixed by prior knowledge, not learned)                 (K = 0)

Run from the project root (inside WSL):
  ~/venvs/pv-fewshot/bin/python -m src.name_prior
"""

import argparse

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.evaluation import METRICS_DIR, iter_splits
from src.extract_features import load_embeddings
from src.features_classic import FEATURE_DIR
from src.fewshot import K_VALUES, N_EPISODES, SEED, episode_metrics, sample_support
from src.stats import compare

KAPPA = 5.0
PROMPTS = {
    1: ["an electroluminescence image of a defective solar cell",
        "an electroluminescence image of a cracked solar cell",
        "an electroluminescence image of a solar cell with micro-cracks",
        "an electroluminescence image of a solar cell with dark inactive areas",
        "an electroluminescence image of a solar cell with broken fingers"],
    0: ["an electroluminescence image of a functional solar cell",
        "an electroluminescence image of an intact solar cell",
        "an electroluminescence image of a defect-free solar cell",
        "an electroluminescence image of a solar cell with uniform brightness",
        "an electroluminescence image of a normal solar cell"],
}
TEXT_CACHE = FEATURE_DIR / "clip_vitb16_text_prompts.npz"


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-12)


def text_embeddings() -> dict[int, np.ndarray]:
    """(n_prompts, 512) L2-normalised text embeddings per class, cached."""
    if TEXT_CACHE.exists():
        z = np.load(TEXT_CACHE, allow_pickle=False)
        if list(z["prompts"]) == PROMPTS[1] + PROMPTS[0]:  # re-encode if the prompts changed
            return {c: z[f"c{c}"] for c in (0, 1)}
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-16-quickgelu", pretrained="openai")
    tok = open_clip.get_tokenizer("ViT-B-16-quickgelu")
    model.eval()
    out = {}
    with torch.no_grad():
        for c, prompts in PROMPTS.items():
            out[c] = normalize(model.encode_text(tok(prompts)).float().numpy())
    np.savez(TEXT_CACHE, c0=out[0], c1=out[1], prompts=np.array(PROMPTS[1] + PROMPTS[0]))
    return out


def class_text(t: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    return {c: normalize(v.mean(axis=0)) for c, v in t.items()}


def cos_scores(p1: np.ndarray, p0: np.ndarray, q: np.ndarray) -> np.ndarray:
    return q @ normalize(p1) - q @ normalize(p0)


def text_prior(tc: dict[int, np.ndarray], image_mean: np.ndarray) -> dict[int, np.ndarray]:
    mid = (tc[0] + tc[1]) / 2
    return {c: tc[c] - mid + image_mean for c in (0, 1)}


def map_proto(m: np.ndarray, k: int, prior: np.ndarray, kappa: float = KAPPA) -> np.ndarray:
    return (k * m + kappa * prior) / (k + kappa)


def sq_dist_scores(p1, p0, q):
    return ((q - p0) ** 2).sum(1) - ((q - p1) ** 2).sum(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=N_EPISODES)
    args = ap.parse_args()

    x = normalize(load_embeddings("clip_vitb16").astype(np.float64))
    t = text_embeddings()
    tc = class_text(t)

    # Label-free reference: "darker cell = more likely defective" (the brightness shortcut
    # of the baselines, with its direction known in advance instead of learned).
    darkness = -np.load(FEATURE_DIR / "brightness.npy").reshape(len(x), -1)[:, 0]
    rho = spearmanr(cos_scores(tc[1], tc[0], x), darkness)[0]
    print(f"Spearman correlation of zero-shot score with darkness: {rho:.3f}", flush=True)

    rows, prompt_rows = [], []
    for split_name, tab, tr, va, te in iter_splits(include_random=False):
        fold = int(split_name[-1])
        y = tab["defective"].to_numpy()
        pool = np.concatenate([tr, va])
        prior = text_prior(tc, x[pool].mean(axis=0))
        zs0 = cos_scores(tc[1], tc[0], x[te])
        rows.append({"method": "zero_shot", "split": split_name, "k": 0, "episode": 0,
                     **episode_metrics(y[te], zs0)})
        # threshold-free metrics only are meaningful here (darkness has no natural 0 point)
        rows.append({"method": "darkness_rule", "split": split_name, "k": 0, "episode": 0,
                     **episode_metrics(y[te], darkness[te] - np.median(darkness[pool]))})
        for typ in ("mono", "poly"):
            m = tab["type"].to_numpy()[te] == typ
            prompt_rows.append({"split": split_name, "prompt_def": "ENSEMBLE", "prompt_fun": "ENSEMBLE",
                                "type": typ, "roc_auc": roc_auc_score(y[te][m], zs0[m])})
        for i, pd_ in enumerate(PROMPTS[1]):
            for j, pf in enumerate(PROMPTS[0]):
                prompt_rows.append({"split": split_name, "prompt_def": pd_, "prompt_fun": pf, "type": "all",
                                    "roc_auc": roc_auc_score(y[te], cos_scores(t[1][i], t[0][j], x[te]))})
        for k in K_VALUES:
            rng = np.random.default_rng([SEED, fold, k])   # identical support sets to src/fewshot.py
            for ep in range(args.episodes):
                s, ys = sample_support(y[pool], pool, k, rng)
                m1, m0 = x[s][ys == 1].mean(0), x[s][ys == 0].mean(0)
                sp = cos_scores(m1, m0, x[te])
                for method, sc in (("proto", sp),
                                   ("text_map_proto", sq_dist_scores(map_proto(m1, k, prior[1]),
                                                                     map_proto(m0, k, prior[0]), x[te])),
                                   ("proto_plus_text", sp + zs0)):
                    rows.append({"method": method, "split": split_name, "k": k, "episode": ep,
                                 **episode_metrics(y[te], sc)})
        print(f"{split_name} done", flush=True)

    runs = pd.DataFrame(rows)
    runs.to_csv(METRICS_DIR / "name_prior_runs.csv.gz", index=False)
    fold = runs.groupby(["method", "k", "split"])[["roc_auc", "balanced_accuracy"]].mean().reset_index()
    summ = fold.groupby(["method", "k"]).agg(roc_auc_mean=("roc_auc", "mean"), roc_auc_fold_std=("roc_auc", "std"),
                                             balanced_accuracy_mean=("balanced_accuracy", "mean")).reset_index()
    summ.round(4).to_csv(METRICS_DIR / "name_prior_summary.csv", index=False)
    prompts = pd.DataFrame(prompt_rows).groupby(["prompt_def", "prompt_fun", "type"])["roc_auc"].agg(["mean", "std"])
    prompts.round(4).reset_index().to_csv(METRICS_DIR / "name_prior_prompts.csv", index=False)

    # significance: expand zero-shot to every (k, episode) so it can be paired
    zero = runs[runs.k == 0].drop(columns=["k", "episode"])
    shots = runs[runs.k > 0][["split", "k", "episode"]].drop_duplicates()
    paired = pd.concat([runs[runs.k > 0], zero.merge(shots, on="split")], ignore_index=True)
    pairs = [("text_map_proto", "proto"), ("proto_plus_text", "proto"), ("proto", "zero_shot"),
             ("zero_shot", "darkness_rule"),
             ("text_map_proto", "zero_shot")]
    sig = compare(paired, pairs, by=("k",), n_boot=5000)
    sig.to_csv(METRICS_DIR / "name_prior_significance.csv", index=False)
    with pd.option_context("display.width", 200):
        print(summ.round(3).to_string(index=False))
        print(prompts.round(3).reset_index().query("type != 'all'").to_string(index=False))
        print(sig[["k", "method_a", "method_b", "mean_diff", "ci_low", "ci_high", "folds_a_better",
                   "significant"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
