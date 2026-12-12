"""Few-shot transfer to a NEW cell type: learn on one type, adapt with K labels.

The few-shot setting of the Waseda papers: a "base" world with many labels
and a "novel" world with only K labels per class. Here
  base   = one cell type (e.g. mono) with ALL its training labels,
  novel  = the other type (e.g. poly) with only K defective + K functional.
Both directions are run (mono -> poly and poly -> mono).

Leakage rules (same block folds as everywhere else):
  * base labels come only from the base type's cells in the train + val folds;
  * novel support sets come only from the novel type's train + val cells;
  * the query set is every novel-type cell of the test fold.

Feature spaces
  imagenet      frozen ImageNet ResNet-18 (no base training at all)
  basetrained   ResNet-18 fine-tuned on the base type, then frozen
                (trained once per fold and direction; src/finetune.train_model)

Methods on the novel type (features first centred with the novel type's own
UNLABELLED train+val mean and L2-normalised: "domain-wise CL2N")
  base_only      classifier trained on base labels only, no novel labels (K = 0)
  proto          prototypes = mean of the K support features per class
  proto_median   prototypes = geometric median instead of mean (robust to an odd
                 support cell; DGFN's median idea, Wu et al. 2025)
  map_proto      MAP prototype: prior = base class mean, posterior mean
                 = (K * support mean + kappa * base mean) / (K + kappa)
                 (the MAP/prior idea of Wu & Hu, KBS 2021 / CA-MAP 2026,
                 in its simplest Gaussian form)
  calib_logreg   distribution calibration: sample extra features per class from
                 a Gaussian with the MAP mean and the base class variances (diagonal),
                 then logistic regression on real + sampled features
                 (Yang et al., ICLR 2021 "Free Lunch", with a base prior)
  logreg         logistic regression on the K support features
  map_logreg     MAP logistic regression: a Gaussian prior on the classifier WEIGHTS
                 centred on the base-type classifier. Minimises
                   mean log-loss(support) + lam/2 * ||w - w_base||^2
                 lam -> infinity gives base_only; lam -> 0 gives plain logreg.
                 Main setting lam = 1 (fixed in advance); 0.1 and 10 reported as
                 a sensitivity check, never picked on test results.
  triplet_proto  prototypes in a space learned with a triplet loss on base
                 labels (the triplet idea of Wu & Hu, IET CV 2022)

Run from the project root (inside WSL):
  ~/venvs/pv-fewshot/bin/python -m src.cross_type
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

from src.data import load_split
from src.evaluation import METRICS_DIR, iter_splits
from src.extract_features import embed_all, load_embeddings
from src.features_classic import FEATURE_DIR
from src.fewshot import episode_metrics, prototype_scores

K_VALUES = (1, 2, 5, 10, 20)
N_EPISODES = 100
SEED = 0
KAPPA = 5.0          # prior strength of map_proto, in "pseudo-examples"; fixed in advance
N_SAMPLED = 100      # sampled features per class for calib_logreg
DIRECTIONS = (("mono", "poly"), ("poly", "mono"))
MAP_LAMBDAS = (0.1, 1.0, 10.0)


# ----------------------------------------------------------------- geometry
def domain_cl2n(x: np.ndarray, ref_idx: np.ndarray) -> np.ndarray:
    """Centre with the mean of x[ref_idx] (unlabelled), then L2-normalise rows."""
    z = x - x[ref_idx].mean(axis=0)
    return z / np.linalg.norm(z, axis=1, keepdims=True).clip(min=1e-12)


def geometric_median(x: np.ndarray, n_iter: int = 100, eps: float = 1e-8) -> np.ndarray:
    """Weiszfeld's algorithm: the point with the smallest SUM of distances to the rows of x."""
    m = x.mean(axis=0)
    for _ in range(n_iter):
        d = np.linalg.norm(x - m, axis=1).clip(min=eps)
        w = 1.0 / d
        new = (w[:, None] * x).sum(axis=0) / w.sum()
        if np.linalg.norm(new - m) < 1e-10:
            break
        m = new
    return m


def scores_from_prototypes(p_def: np.ndarray, p_fun: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Positive = closer to the defective prototype (squared Euclidean)."""
    return ((query - p_fun) ** 2).sum(axis=1) - ((query - p_def) ** 2).sum(axis=1)


def map_mean(support_mean: np.ndarray, k: int, prior_mean: np.ndarray, kappa: float = KAPPA) -> np.ndarray:
    """Posterior mean of a Gaussian mean with a Gaussian prior worth `kappa` examples."""
    return (k * support_mean + kappa * prior_mean) / (k + kappa)


def map_logreg_scores(xs: np.ndarray, ys: np.ndarray, xq: np.ndarray, w0: np.ndarray, b0: float,
                      lam: float) -> np.ndarray:
    """MAP logistic regression with prior N(w0, 1/lam) on the weights (bias starts at b0, unpenalised)."""
    from scipy.optimize import minimize

    sign = 2 * ys - 1

    def loss_grad(theta):
        w, b = theta[:-1], theta[-1]
        m = sign * (xs @ w + b)
        loss = np.logaddexp(0, -m).mean() + 0.5 * lam * ((w - w0) ** 2).sum()
        g = -sign / (1 + np.exp(m)) / len(ys)
        return loss, np.append(xs.T @ g + lam * (w - w0), g.sum())

    res = minimize(loss_grad, np.append(w0, b0), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    w, b = res.x[:-1], res.x[-1]
    return xq @ w + b


# ----------------------------------------------------------------- triplet head
class TripletHead(nn.Module):
    def __init__(self, dim_in: int, dim_out: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim_in, 256), nn.ReLU(), nn.Linear(256, dim_out))

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


def train_triplet_head(x: np.ndarray, y: np.ndarray, steps: int = 400, batch: int = 128,
                       margin: float = 0.3, seed: int = 0) -> TripletHead:
    """Batch-hard triplet loss (Hermans et al. 2017) on base features: pull same-label cells
    together, push defective and functional apart."""
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    head = TripletHead(x.shape[1]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    xt = torch.tensor(x, dtype=torch.float32, device=dev)
    yt = torch.tensor(y, device=dev)
    pos_idx, neg_idx = torch.where(yt == 1)[0], torch.where(yt == 0)[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        # balanced batch: half defective, half functional
        b = torch.cat([pos_idx[torch.randint(len(pos_idx), (batch // 2,), generator=g).to(dev)],
                       neg_idx[torch.randint(len(neg_idx), (batch // 2,), generator=g).to(dev)]])
        z, lab = head(xt[b]), yt[b]
        d = torch.cdist(z, z)
        same = lab[:, None] == lab[None, :]
        hardest_pos = (d * same).max(dim=1).values
        hardest_neg = (d + 1e3 * same).min(dim=1).values
        loss = F.relu(hardest_pos - hardest_neg + margin).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head.eval()


@torch.no_grad()
def apply_head(head: TripletHead, x: np.ndarray) -> np.ndarray:
    dev = next(head.parameters()).device
    return head(torch.tensor(x, dtype=torch.float32, device=dev)).cpu().numpy()


# ----------------------------------------------------------------- base-trained features
def basetrained_path(src: str, fold: int):
    return FEATURE_DIR / f"basetrained_{src}_fold{fold}.npy"


def make_basetrained_features(tab: pd.DataFrame, tr: np.ndarray, va: np.ndarray, src: str, fold: int,
                              x_uint8, epochs: int = 10) -> np.ndarray:
    """Fine-tune ResNet-18 on the base type only (train labels, val for epoch choice), embed all cells."""
    from src.finetune import train_model
    path = basetrained_path(src, fold)
    if path.exists():
        return np.load(path)
    is_src = (tab["type"] == src).to_numpy()
    y = tab["defective"].to_numpy()
    model, _ = train_model(x_uint8, y, tr[is_src[tr]], va[is_src[va]], epochs=epochs, seed=fold, verbose=False)
    emb = embed_all(model.body, x_uint8)
    np.save(path, emb)
    del model
    torch.cuda.empty_cache()
    return emb


# ----------------------------------------------------------------- one fold, one direction
def run_direction(name: str, x: np.ndarray, tab: pd.DataFrame, split_name: str, tr, va, te,
                  src: str, dst: str, rows: list, k_values, n_episodes: int) -> None:
    y = tab["defective"].to_numpy()
    typ = tab["type"].to_numpy()
    pool = np.concatenate([tr, va])
    base = pool[typ[pool] == src]
    novel_pool = pool[typ[pool] == dst]
    query = te[typ[te] == dst]
    fold = int(split_name[-1])

    # Each type centred with its OWN unlabelled mean -> removes the overall type offset.
    z = np.empty_like(x, dtype=np.float64)
    z[typ == src] = domain_cl2n(x, base)[typ == src]
    z[typ == dst] = domain_cl2n(x, novel_pool)[typ == dst]

    yb = y[base]
    mu_b = {c: z[base][yb == c].mean(axis=0) for c in (0, 1)}
    # Shrunk base covariance (diagonal + small ridge) keeps sampling stable in 512-d.
    var_b = {c: z[base][yb == c].var(axis=0) + 1e-4 for c in (0, 1)}

    head = train_triplet_head(z[base], yb, seed=fold)
    h = apply_head(head, z)
    h_mu_b = {c: h[base][yb == c].mean(axis=0) for c in (0, 1)}

    def add(method, k, ep, sc):
        rows.append({"features": name, "direction": f"{src}->{dst}", "method": method, "split": split_name,
                     "k": k, "episode": ep, **episode_metrics(y[query], sc)})

    # Reference: the 1-number brightness rule (no network), standardised on the novel pool.
    bright = None
    if name == "imagenet":
        b = np.load(FEATURE_DIR / "brightness.npy").reshape(len(y), -1)
        bright = (b - b[novel_pool].mean(axis=0)) / b[novel_pool].std(axis=0)
        bb = (b - b[base].mean(axis=0)) / b[base].std(axis=0)
        clf = LogisticRegression(alpha=1.0, max_iter=2000).fit(bb[base], yb)
        add("brightness_base_only", 0, 0, clf.decision_function(bright[query]))

    # K = 0: base knowledge only
    clf = LogisticRegression(alpha=1.0, max_iter=2000).fit(z[base], yb)
    add("base_only", 0, 0, clf.decision_function(z[query]))
    w_base, b_base = clf.coef_[0].copy(), float(clf.intercept_[0])
    add("base_only_proto", 0, 0, scores_from_prototypes(mu_b[1], mu_b[0], z[query]))
    add("triplet_base_only", 0, 0, scores_from_prototypes(h_mu_b[1], h_mu_b[0], h[query]))

    for k in k_values:
        rng = np.random.default_rng([SEED, fold, k, 0 if src == "mono" else 1])
        for ep in range(n_episodes):
            pos = rng.choice(novel_pool[y[novel_pool] == 1], size=k, replace=False)
            neg = rng.choice(novel_pool[y[novel_pool] == 0], size=k, replace=False)
            s = np.concatenate([pos, neg])
            ys = np.array([1] * k + [0] * k)
            zs, zq = z[s], z[query]
            m1, m0 = zs[ys == 1].mean(axis=0), zs[ys == 0].mean(axis=0)

            add("proto", k, ep, prototype_scores(zs, ys, zq))
            if k >= 3:  # a median of 1-2 points is just the mean
                add("proto_median", k, ep, scores_from_prototypes(
                    geometric_median(zs[ys == 1]), geometric_median(zs[ys == 0]), zq))
            p1, p0 = map_mean(m1, k, mu_b[1]), map_mean(m0, k, mu_b[0])
            add("map_proto", k, ep, scores_from_prototypes(p1, p0, zq))

            xs = [zs]
            ys_aug = [ys]
            for c, pc in ((1, p1), (0, p0)):
                xs.append(rng.normal(pc, np.sqrt(var_b[c]), size=(N_SAMPLED, z.shape[1])))
                ys_aug.append(np.full(N_SAMPLED, c))
            clf = LogisticRegression(alpha=1.0, max_iter=2000).fit(np.vstack(xs), np.concatenate(ys_aug))
            add("calib_logreg", k, ep, clf.decision_function(zq))

            clf = LogisticRegression(alpha=1.0, max_iter=2000).fit(zs, ys)
            add("logreg", k, ep, clf.decision_function(zq))
            for lam in MAP_LAMBDAS:
                tag = "map_logreg" if lam == 1.0 else f"map_logreg_lam{lam:g}"
                add(tag, k, ep, map_logreg_scores(zs, ys, zq, w_base, b_base, lam))
            if bright is not None:
                clf = LogisticRegression(alpha=1.0, max_iter=2000).fit(bright[s], ys)
                add("brightness", k, ep, clf.decision_function(bright[query]))

            hs = h[s]
            hp1 = map_mean(hs[ys == 1].mean(axis=0), k, h_mu_b[1])
            hp0 = map_mean(hs[ys == 0].mean(axis=0), k, h_mu_b[0])
            add("triplet_proto", k, ep, prototype_scores(hs, ys, h[query]))
            add("triplet_map_proto", k, ep, scores_from_prototypes(hp1, hp0, h[query]))


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    fold = (runs.groupby(["features", "direction", "method", "k", "split"])[["roc_auc", "balanced_accuracy"]]
                .mean().reset_index())
    out = fold.groupby(["features", "direction", "method", "k"]).agg(
        roc_auc_mean=("roc_auc", "mean"), roc_auc_fold_std=("roc_auc", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean")).reset_index()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="*", default=["imagenet", "basetrained"],
                    help="imagenet, basetrained, ssl, or any saved embedding name (e.g. dinov2_vitb14)")
    ap.add_argument("--episodes", type=int, default=N_EPISODES)
    args = ap.parse_args()

    table = load_split("block")
    x_uint8 = None
    rows: list = []
    t0 = time.time()
    for split_name, tab, tr, va, te in iter_splits(include_random=False):
        fold = int(split_name[-1])
        for src, dst in DIRECTIONS:
            for feat in args.features:
                if feat == "imagenet":
                    x = load_embeddings("resnet18")
                elif feat == "ssl":
                    x = np.load(FEATURE_DIR / f"ssl_fold{fold}.npy")
                elif feat != "basetrained":
                    x = load_embeddings(feat)  # e.g. dinov2_vitb14, clip_vitb16
                else:
                    if x_uint8 is None and not basetrained_path(src, fold).exists():
                        from src.images import load_images
                        from src.torch_data import to_device_uint8
                        x_uint8 = to_device_uint8(load_images(table["path"]))
                    x = make_basetrained_features(tab, tr, va, src, fold, x_uint8)
                run_direction(feat, x, tab, split_name, tr, va, te, src, dst, rows, K_VALUES, args.episodes)
                print(f"{split_name} {src}->{dst} {feat:12s} done ({time.time() - t0:.0f}s)", flush=True)

    runs = pd.DataFrame(rows)
    out = METRICS_DIR / "cross_type_runs.csv.gz"
    if out.exists():  # keep earlier feature sets, replace the ones just run
        old = pd.read_csv(out)
        runs = pd.concat([old[~old["features"].isin(args.features)], runs], ignore_index=True)
    runs.to_csv(out, index=False)
    summ = summarize(runs)
    summ.to_csv(METRICS_DIR / "cross_type_summary.csv", index=False)
    piv = summ.pivot_table(index=["direction", "features", "method"], columns="k", values="roc_auc_mean").round(3)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(piv)


if __name__ == "__main__":
    main()
