"""Build the interactive demo website into demo/build/.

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

Output (file names carry a content hash, so browsers can cache them safely):
  index.html            the page (small; it shows at once and then loads the rest)
  data.<hash>.json      labels, folds, base_only weights, 100-episode averages
  feats.<hash>.bin      DINOv2 features as int8 with a per-dimension scale
  sprite.<hash>.webp    every cell as a 56 px thumbnail, 64 per row
  examples.<hash>.webp  four example cells for the explanation section
  og.png                link-preview image (copied from demo/og.png)

Features are stored as int8 to keep the download small; this script checks
that the quantised base_only AUC matches the full-precision one and prints
the largest difference.

Run from the project root (inside WSL):
  ~/venvs/pv-fewshot/bin/python -m demo.build_demo
"""
import hashlib
import io
import json
import shutil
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
OUT = ROOT / "demo" / "build"
TEMPLATE = ROOT / "demo" / "template.html"
OG_IMAGE = ROOT / "demo" / "og.png"
THUMB = 56          # thumbnail size in pixels in the sprite (shown at about 44 px)
COLS = 64           # thumbnails per sprite row
EXAMPLE = 200       # size of the four example cells
FEATURES = "dinov2_vitb14"


def quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = np.abs(x).max(axis=0).clip(min=1e-8) / 127.0
    return np.round(x / scale).astype(np.int8), scale.astype(np.float32)


def webp(img: Image.Image, quality: int = 70) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "WEBP", quality=quality, method=6)
    return buf.getvalue()


def sprite(images: np.ndarray, size: int = THUMB, cols: int = COLS) -> bytes:
    rows = int(np.ceil(len(images) / cols))
    sheet = Image.new("L", (cols * size, rows * size))
    for i, img in enumerate(images):
        t = Image.fromarray(img).resize((size, size), Image.LANCZOS)
        sheet.paste(t, ((i % cols) * size, (i // cols) * size))
    return webp(sheet)


def example_cells(typ: np.ndarray, proba: np.ndarray) -> list[int]:
    """One functional and one certainly-defective cell of each type (first in file order)."""
    pick = []
    for t in ("mono", "poly"):
        for p in (0.0, 1.0):
            pick.append(int(np.flatnonzero((typ == t) & (proba == p))[EXAMPLE_RANK[t, p]]))
    return pick


# which match to take for each (type, probability); chosen by eye for clearly visible examples
EXAMPLE_RANK = {("mono", 0.0): 4, ("mono", 1.0): 5, ("poly", 0.0): 4, ("poly", 1.0): 2}


def strip(images: np.ndarray, idx: list[int]) -> bytes:
    sheet = Image.new("L", (len(idx) * EXAMPLE, EXAMPLE))
    for j, i in enumerate(idx):
        sheet.paste(Image.fromarray(images[i]).resize((EXAMPLE, EXAMPLE), Image.LANCZOS), (j * EXAMPLE, 0))
    return webp(sheet, quality=80)


def write_hashed(name: str, ext: str, payload: bytes) -> str:
    fname = f"{name}.{hashlib.sha256(payload).hexdigest()[:10]}.{ext}"
    (OUT / fname).write_bytes(payload)
    return fname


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
    proba = tab["proba"].to_numpy()
    ex = example_cells(typ, proba)
    print("example cells:", ex)

    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():
        if old.is_file():
            old.unlink()
    files = {
        "feats": write_hashed("feats", "bin", q.tobytes()),
        "sprite": write_hashed("sprite", "webp", sprite(imgs)),
        "examples": write_hashed("examples", "webp", strip(imgs, ex)),
    }
    data = {
        "n": len(tab), "d": x.shape[1], "thumb": THUMB, "cols": COLS, "kappa": KAPPA,
        "type": (typ == "poly").astype(int).tolist(), "y": y.tolist(),
        "proba": tab["proba"].round(3).tolist(), "fold": fold.tolist(),
        "scale": np.round(scale, 8).tolist(),
        "models": models, "ref": ref, "files": files,
    }
    files["data"] = write_hashed("data", "json", json.dumps(data, separators=(",", ":")).encode())
    html = TEMPLATE.read_text(encoding="utf-8")
    rows = int(np.ceil(len(tab) / COLS))
    html = html.replace("__SPRITE_SIZE__", f"{COLS * 100}% {rows * 100}%")
    for key, fname in files.items():
        html = html.replace(f"__{key.upper()}__", fname)
    (OUT / "index.html").write_text(html, encoding="utf-8")
    if OG_IMAGE.exists():
        shutil.copy(OG_IMAGE, OUT / "og.png")
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name:32s} {f.stat().st_size / 1e3:8.0f} KB")


if __name__ == "__main__":
    main()
