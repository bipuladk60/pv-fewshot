"""Build the interactive demo page: demo/build/index.html (one self-contained file).

The page lets a visitor run the new-cell-type experiment of src/cross_type.py
live in the browser with the real frozen DINOv2 ViT-B/14 features:
pick a test fold, a direction (mono -> poly or poly -> mono) and K, draw K
labelled cells of the new type, and see the ROC AUC of
  base_only   logistic regression trained on the other type (K = 0),
  proto       prototypes from the K new labels only,
  map_proto   prototypes pulled toward the other type's class means (kappa = 5).
The browser re-implements the same steps (domain-wise CL2N, prototypes,
MAP mean, AUC), so it is not a recording. base_only weights are fitted
here in Python exactly as in src/cross_type.py and exported.

Features are stored as int8 (per-dimension scale) to keep the page small;
this script checks that the quantised base_only AUC matches the full-precision
one and prints the largest difference.

Run from the project root (inside WSL):
  ~/venvs/pv-fewshot/bin/python -m demo.build_demo
"""

import base64
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.cross_type import KAPPA, domain_cl2n
from src.data import load_split
from src.extract_features import load_embeddings
from src.images import load_images

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "demo" / "build" / "index.html"
TEMPLATE = ROOT / "demo" / "template.html"
THUMB = 40          # thumbnail size in pixels
COLS = 64           # thumbnails per sprite row
FEATURES = "dinov2_vitb14"


def quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = np.abs(x).max(axis=0).clip(min=1e-8) / 127.0
    return np.round(x / scale).astype(np.int8), scale.astype(np.float32)


def sprite(images: np.ndarray) -> str:
    rows = int(np.ceil(len(images) / COLS))
    sheet = Image.new("L", (COLS * THUMB, rows * THUMB))
    for i, img in enumerate(images):
        t = Image.fromarray(img).resize((THUMB, THUMB), Image.LANCZOS)
        sheet.paste(t, ((i % COLS) * THUMB, (i // COLS) * THUMB))
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=82, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    tab = load_split("block")
    x = load_embeddings(FEATURES).astype(np.float64)
    q, scale = quantize(x)
    xq = q.astype(np.float64) * scale
    typ = tab["type"].to_numpy()
    y = tab["defective"].to_numpy()
    fold = tab["fold"].to_numpy()

    runs = pd.read_csv(ROOT / "results/metrics/cross_type_runs.csv.gz")
    runs = runs[(runs.features == FEATURES) & runs.method.isin(["base_only", "proto", "map_proto"])]
    ref = (runs.groupby(["split", "direction", "method", "k"]).roc_auc.mean().round(4)
               .reset_index().to_dict(orient="records"))

    models, worst = {}, 0.0
    for f in range(5):
        not_test = np.flatnonzero(fold != f)
        test = np.flatnonzero(fold == f)
        for src, dst in (("mono", "poly"), ("poly", "mono")):
            base = not_test[typ[not_test] == src]
            query = test[typ[test] == dst]
            novel_pool = not_test[typ[not_test] == dst]
            for feats, keep in ((x, True), (xq, False)):
                zb = domain_cl2n(feats, base)
                zn = domain_cl2n(feats, novel_pool)
                clf = LogisticRegression(alpha=1.0, max_iter=2000).fit(zb[base], y[base])
                auc = roc_auc_score(y[query], clf.decision_function(zn[query]))
                if keep:
                    models[f"{f}|{src}->{dst}"] = {"w": np.round(clf.coef_[0], 6).tolist(),
                                                   "b": round(float(clf.intercept_[0]), 6)}
                    auc_full = auc
                else:
                    # the page applies the full-precision weights to quantised features
                    w = np.array(models[f"{f}|{src}->{dst}"]["w"])
                    auc_page = roc_auc_score(y[query], zn[query] @ w)
                    worst = max(worst, abs(auc_page - auc_full))
            print(f"fold {f} {src}->{dst}: base_only AUC {auc_full:.4f} (page {auc_page:.4f})")
    print(f"largest |page - full precision| base_only AUC difference: {worst:.4f}")

    imgs = load_images(tab["path"])
    data = {
        "n": len(tab), "d": x.shape[1], "thumb": THUMB, "cols": COLS, "kappa": KAPPA,
        "type": (typ == "poly").astype(int).tolist(), "y": y.tolist(),
        "proba": tab["proba"].round(3).tolist(), "fold": fold.tolist(),
        "scale": np.round(scale, 8).tolist(),
        "feats": base64.b64encode(q.tobytes()).decode(),
        "models": models, "ref": ref,
    }
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    html = html.replace("__SPRITE__", sprite(imgs))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
