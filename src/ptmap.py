"""PT+MAP (Hu, Gripon & Pateux, ICANN 2021): a method from our target lab.

Paper: "Leveraging the Feature Distribution in Transfer-based Few-Shot
Learning". Official code: github.com/yhu01/PT-MAP (test_standard.py),
which we followed line by line; hyperparameters below are theirs.

Two ideas:
  PT  (power transform). Backbone features after ReLU are non-negative and
      skewed. Raising each value to the power beta=0.5, then scaling each
      vector to length 1, makes class clusters closer to Gaussian, so a
      "distance to class centre" rule works better.
  MAP (transductive). Look at ALL unlabelled query images of an episode at
      once. Repeat 20 times:
        1. soft-assign every query to the class centres with Sinkhorn
           optimal transport, under the constraint that each class gets
           the same number of queries (the episode is balanced: 15 each);
        2. move each centre 20% (alpha) of the way toward the weighted
           mean of its (soft) members.
      Labelled support images keep their true labels throughout.

All functions work on a batch of R episodes at once:
  x       (R, N, D)  support first (n_lab of them), then queries
  y_lab   (R, n_lab) support labels in 0..W-1

One deliberate simplification: the official code applies a QR
decomposition per episode first. That is a rotation of each episode's
data, which changes no distance, mean or norm, so results are identical;
it only makes their code faster. tests/test_ptmap.py checks this.
"""

import torch

BETA = 0.5
LAM = 10.0
ALPHA = 0.2
N_STEPS = 20


def power_transform(x: torch.Tensor, beta: float = BETA) -> torch.Tensor:
    """(x + 1e-6) ** beta, then unit length. Needs non-negative features."""
    z = torch.pow(x + 1e-6, beta)
    return z / z.norm(dim=-1, keepdim=True)


def center_per_part(x: torch.Tensor, n_lab: int) -> torch.Tensor:
    """Official centerDatas: centre and re-normalise support and query parts separately.

    Uses the mean of the episode's own unlabelled queries: transductive.
    """
    out = x.clone()
    for part in (slice(0, n_lab), slice(n_lab, None)):
        z = x[:, part] - x[:, part].mean(dim=1, keepdim=True)
        out[:, part] = z / z.norm(dim=-1, keepdim=True)
    return out


def qr_reduce(x: torch.Tensor) -> torch.Tensor:
    """Official QRreduction: rotate each episode into an N-dimensional basis."""
    return torch.linalg.qr(x.permute(0, 2, 1)).R.permute(0, 2, 1)


def prototypes(x_lab: torch.Tensor, y_lab: torch.Tensor, n_ways: int) -> torch.Tensor:
    onehot = torch.nn.functional.one_hot(y_lab, n_ways).to(x_lab.dtype)  # (R, n_lab, W)
    return onehot.transpose(1, 2) @ x_lab / onehot.sum(1).unsqueeze(2)


def ncm_predict(x: torch.Tensor, y_lab: torch.Tensor, n_ways: int) -> torch.Tensor:
    """Nearest class mean (prototype) prediction for the queries."""
    n_lab = y_lab.shape[1]
    mus = prototypes(x[:, :n_lab], y_lab, n_ways)
    return torch.cdist(x[:, n_lab:], mus).argmin(-1)


def sinkhorn(cost: torch.Tensor, r: torch.Tensor, c: torch.Tensor, lam: float = LAM,
             eps: float = 1e-6, max_iter: int = 1000) -> torch.Tensor:
    """Official compute_optimal_transport: rows sum to r, columns to c."""
    p = torch.exp(-lam * cost)
    p = p / p.sum(dim=(1, 2), keepdim=True)
    u = torch.zeros_like(r)
    for _ in range(max_iter):
        if torch.max(torch.abs(u - p.sum(2))) <= eps:
            break
        u = p.sum(2)
        p = p * (r / u).unsqueeze(2)
        p = p * (c / p.sum(1)).unsqueeze(1)
    return p


def map_probas(x: torch.Tensor, y_lab: torch.Tensor, n_ways: int, n_steps: int = N_STEPS,
               lam: float = LAM, alpha: float = ALPHA, col_sums: torch.Tensor | None = None) -> torch.Tensor:
    """Run the MAP loop; return query soft assignments (R, n_query, W).

    col_sums: how many queries each class is assumed to have. Default = equal
    (the balanced assumption of the paper). Passing the true counts is an
    oracle used only to measure what that assumption costs.
    """
    r_runs, n, _ = x.shape
    n_lab = y_lab.shape[1]
    n_q = n - n_lab
    mus = prototypes(x[:, :n_lab], y_lab, n_ways)
    r = torch.ones(r_runs, n_q, device=x.device, dtype=x.dtype)
    c = col_sums if col_sums is not None else torch.full((r_runs, n_ways), n_q / n_ways,
                                                         device=x.device, dtype=x.dtype)
    lab_onehot = torch.nn.functional.one_hot(y_lab, n_ways).to(x.dtype)
    for _ in range(n_steps):
        dist = torch.cdist(x, mus).pow(2)
        p_q = sinkhorn(dist[:, n_lab:], r, c, lam=lam)
        p = torch.cat([lab_onehot, p_q], dim=1)
        est = p.transpose(1, 2) @ x / p.sum(1).unsqueeze(2)
        mus = mus + alpha * (est - mus)
    # final assignment with the last centres (official code evaluates getProbas after the loop)
    dist = torch.cdist(x, mus).pow(2)
    return sinkhorn(dist[:, n_lab:], r, c, lam=lam)


def pt_map_predict(features: torch.Tensor, y_lab: torch.Tensor, n_ways: int, use_qr: bool = False,
                   col_sums: torch.Tensor | None = None) -> torch.Tensor:
    """Full official pipeline: PT, (QR), unit scale, per-part centring, MAP."""
    n_lab = y_lab.shape[1]
    x = power_transform(features)
    if use_qr:
        x = qr_reduce(x)
        x = x / x.norm(dim=-1, keepdim=True)
    x = center_per_part(x, n_lab)
    return map_probas(x, y_lab, n_ways, col_sums=col_sums).argmax(-1)
