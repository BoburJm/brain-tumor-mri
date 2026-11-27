import re, nbformat as nbf
def src(fn, drop_prefixes=(), repl=()):
    s = open(fn).read()
    s = re.sub(r'^""".*?"""\n', '', s, count=1, flags=re.S)       # drop module docstring
    out = []
    for line in s.split("\n"):
        if any(line.startswith(p) for p in drop_prefixes): continue
        out.append(line)
    s = "\n".join(out)
    for a, b in repl: s = s.replace(a, b)
    return s.strip() + "\n"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []
cells.append(md("""# Brain Tumor Classification Using MRI — Stage 1: data audit and preparation

**Bobur Jamoliddinov · Group 210-25 SIR · TUIT**

This notebook reproduces every number and figure of Report 1:

1. download the *Brain Tumor Classification (MRI)* dataset (Bhuvaji et al., 2020);
2. scan every file (size, format, intensity, sharpness, hashes);
3. audit duplicates, label conflicts and Training/Testing overlap;
4. build the clean set and a leakage-safe, group-aware stratified 70/15/15 split;
5. produce the EDA statistics and figures;
6. define and illustrate the preprocessing and augmentation pipeline.

It needs only a CPU and runs in a few minutes. Outputs are written to `out/` and `figs/`."""))
cells.append(md("""## How to run

**Google Colab:** upload this file (File → Upload notebook), then Runtime → Run all.

**Kaggle:** create a notebook, File → Import notebook, turn on *Internet* in the notebook settings (right panel), then Run All.

**Local machine:** Python 3.10 or newer and `git` are needed. Open the notebook in Jupyter or VS Code and run all cells.

Nothing has to be installed or downloaded by hand: the first cell installs any missing library, and the dataset is cloned automatically into the folder `Brain-Tumor-Classification-DataSet` next to the notebook. If the dataset is already on disk, set the environment variable `BT_DATA_ROOT` to the folder that contains `Training` and `Testing`, or put that folder next to the notebook under the name above.

No GPU is required. A full run takes about one to three minutes. Results are written to `out/` (tables, JSON, the split file) and `figs/` (figures)."""))
cells.append(md("## 0. Setup"))
cells.append(code("""import importlib.util, subprocess, sys
_need = {"imagehash": "imagehash", "cv2": "opencv-python-headless", "sklearn": "scikit-learn", "pandas": "pandas", "matplotlib": "matplotlib", "PIL": "pillow"}
_missing = [pkg for mod, pkg in _need.items() if importlib.util.find_spec(mod) is None]
if _missing:                                   # e.g. imagehash is not preinstalled on Colab / Kaggle
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_missing], check=True)

import os, json, hashlib, glob, platform
import numpy as np, pandas as pd, cv2, imagehash
import matplotlib.pyplot as plt
from PIL import Image
from IPython.display import display, Image as ShowImage

ROOT = os.environ.get("BT_DATA_ROOT", "Brain-Tumor-Classification-DataSet")   # dataset folder
OUT, FIG = "out", "figs"
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
if not os.path.isdir(os.path.join(ROOT, "Training")):
    # the first author's GitHub copy of the Kaggle dataset sartajbhuvaji/brain-tumor-classification-mri
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet.git", ROOT], check=True)
root, out, figd = ROOT, OUT, FIG
print({s: {c: len(os.listdir(os.path.join(ROOT, s, c))) for c in sorted(os.listdir(os.path.join(ROOT, s)))} for s in ["Training", "Testing"]})
import sklearn, matplotlib, PIL
print("Python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__, "| opencv", cv2.__version__,
      "| pillow", PIL.__version__, "| scikit-learn", sklearn.__version__, "| matplotlib", matplotlib.__version__, "| imagehash", imagehash.__version__)"""))
cells.append(md("## 1. Scan every image\nOne row per file: dimensions, storage mode, whether the three channels are identical, MD5 of the file and of the decoded pixels, perceptual hash, brightness, contrast, background share and sharpness (variance of the Laplacian at 256×256)."))
cells.append(code(src("eda_scan.py", drop_prefixes=("import sys", "root, out_csv", "import numpy", "import pandas", "import cv2", "import imagehash", "from PIL"),
                      repl=[("df.to_csv(out_csv, index=False)", 'df.to_csv(f"{OUT}/image_metadata.csv", index=False)'),
                            ('print(len(df), "images scanned ->", out_csv)', 'print(len(df), "images scanned")')])))
cells.append(code("""print(df.groupby(["split", "cls"]).size().unstack())
print("\\nstorage mode:", df["mode"].value_counts().to_dict(), "| grey content in", f"{df.is_gray.mean():.0%}", "of files")
df["size"] = df.width.astype(str) + "x" + df.height.astype(str)
print("distinct sizes:", df["size"].nunique(), "| most common:", df["size"].value_counts().head(5).to_dict())
df[["width", "height", "bytes", "mean", "std", "dark_frac", "lap_var"]].describe().round(1)"""))
cells.append(md("""## 2. Duplicate audit, cleaning and leakage-safe split

Two relations between images, with thresholds chosen after visual inspection of candidate pairs:

* **duplicate** — pixel-identical after decoding, or 64×64 correlation ≥ 0.98 with pHash distance ≤ 2 (re-saved / resized copies);
* **same-scan neighbour** — correlation ≥ 0.90 with pHash distance ≤ 6 (adjacent slices of one examination).

One file is kept per duplicate cluster (majority label wins when labels conflict). Images linked by the neighbour relation form *scan groups* that are never divided between train, validation and test."""))
cells.append(code(src("prepare_split.py", drop_prefixes=("import sys, json", "import numpy", "import pandas", "import cv2", "root, meta, out =", "df = pd.read_csv(meta)"),
                      repl=[("n = len(df)", 'df = pd.read_csv(f"{OUT}/image_metadata.csv")\nn = len(df)', )])))
cells.append(md("## 3. EDA statistics and figures"))
cells.append(code(src("make_figures.py", drop_prefixes=("import sys, json", "import numpy as np, pandas", "import matplotlib; matplotlib.use", "import matplotlib.pyplot", "root, out, figd ="))))
cells.append(code("""for f in ["fig1_class_distribution", "fig2_dimensions", "fig3_intensity_quality", "fig4_samples", "fig5_duplicates", "fig6_test_leakage", "fig7_split"]:
    display(ShowImage(f"{FIG}/{f}.png", width=820))"""))
cells.append(md("""## 4. Acquisition plane (manual labels on a random sample)

The dataset has no metadata, so 48 images per class were drawn at random (seed 123) from the clean set and labelled by eye as axial (A), coronal (C) or sagittal (S)."""))
cells.append(code("""rng = np.random.default_rng(123)
rows = []
for c in ["glioma_tumor", "meningioma_tumor", "pituitary_tumor", "no_tumor"]:
    for k, p in enumerate(rng.choice(sp[sp.label == c].path.values, 48, replace=False)):
        rows.append((c, k + 1, p))
s = pd.DataFrame(rows, columns=["label", "k", "path"])
lab = {
 "glioma_tumor": "A C S C C C A C A C A S S C A A S S S A S C S S S C A A A S A A C A C C C S C S C A S C A S S C",
 "meningioma_tumor": "S C A S A C A C A A C C A A A S A C A A C A S A A S A A A A S A A A S C A A C A C S C C C S A S",
 "pituitary_tumor": "S S S S A S S A C S S A S C C A A C S A S A C S A A S C S A S C A S S C S C A S A C C S A C S A",
 "no_tumor": "A A A A A A A A A A S A A C S S A C C A S S A C A A A A C S A A A A C C S A C A A A A A A S S C",
}
m = {"A": "axial", "C": "coronal", "S": "sagittal"}
s["plane"] = [m[lab[r.label].split()[r.k - 1]] for r in s.itertuples()]
s.to_csv(f"{OUT}/orientation_sample_labels.csv", index=False)
t = s.groupby(["label", "plane"]).size().unstack(fill_value=0); t.loc["Total"] = t.sum()
t"""))
cells.append(md("""## 5. Preprocessing and augmentation

Deterministic preprocessing for all subsets: greyscale → head crop → zero-pad to square → resize to 224×224. In Stage 2 the result is replicated to three channels and normalised with the ImageNet statistics. Augmentation is applied to the training subset only."""))
cells.append(code(src("preprocess_demo.py", drop_prefixes=("import sys, json", "import numpy as np, pandas", "import matplotlib; matplotlib.use", "import matplotlib.pyplot", "root, out, figd ="))))
cells.append(code("""for f in ["fig8_preprocessing", "fig9_orientation"]:
    display(ShowImage(f"{FIG}/{f}.png", width=820))"""))
cells.append(md("""## 6. Planned Stage 2 input pipeline (PyTorch)

For reference — the same steps expressed as `torchvision` transforms, applied after `preprocess()`:

```python
from torchvision import transforms as T
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = T.Compose([
    T.ToPILImage(), T.Grayscale(num_output_channels=3),
    T.RandomHorizontalFlip(0.5),
    T.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.90, 1.10)),
    T.ColorJitter(brightness=0.08, contrast=0.15),
    T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
eval_tf = T.Compose([
    T.ToPILImage(), T.Grayscale(num_output_channels=3),
    T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
```

Files produced: `out/split_seed42.csv` (the split used by all models), `out/image_metadata_groups.csv`, `out/audit.json`, `out/eda_stats.json`, `out/preprocessing_stats.json`, `out/orientation_sample_labels.csv`, and `figs/*.png`."""))
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
nbf.write(nb, "nb/stage1_data_preparation.ipynb")
