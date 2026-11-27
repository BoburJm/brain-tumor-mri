"""Stage 1 - step 3: de-duplication, same-scan grouping and leakage-safe split.

Usage: python prepare_split.py <dataset_root> <metadata_csv> <out_dir>

Rules (chosen after visual inspection of candidate pairs):
  duplicate      : pixel-identical after decoding, OR
                   (64x64 normalised correlation >= 0.98 AND pHash Hamming distance <= 2)
                   -> re-saved / resized copies of the same picture
  same-scan group: correlation >= 0.90 AND pHash distance <= 6
                   -> neighbouring slices of one examination; never separated by the split
"""
import sys, json
import numpy as np
import pandas as pd
import cv2

root, meta, out = sys.argv[1], sys.argv[2], sys.argv[3]
SEED, RATIOS = 42, {"train": 0.70, "val": 0.15, "test": 0.15}
DUP_CORR, DUP_HAM, GRP_CORR, GRP_HAM = 0.98, 2, 0.90, 6

df = pd.read_csv(meta)
n = len(df)

# ---- pairwise similarity -------------------------------------------------
S = np.stack([cv2.resize(cv2.imread(f"{root}/{p}", 0), (64, 64), interpolation=cv2.INTER_AREA)
              .astype(np.float32).ravel() for p in df.path])
S = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-6)
C = (S @ S.T) / S.shape[1]
H = np.array([[int(b) for b in bin(int(h, 16))[2:].zfill(64)] for h in df.phash], dtype=np.int16)
D = (H[:, None, :] != H[None, :, :]).sum(2)

def clusters(mask, extra_keys=None):
    parent = np.arange(n)
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i, j in zip(*np.where(np.triu(mask, 1))):
        ri, rj = find(i), find(j)
        if ri != rj: parent[max(ri, rj)] = min(ri, rj)
    if extra_keys is not None:
        for _, idx in pd.Series(np.arange(n)).groupby(extra_keys.values).indices.items():
            for j in idx[1:]:
                ri, rj = find(idx[0]), find(j)
                if ri != rj: parent[max(ri, rj)] = min(ri, rj)
    return np.array([find(i) for i in range(n)])

df["dup_id"] = clusters((C >= DUP_CORR) & (D <= DUP_HAM), extra_keys=df.pix_md5)
df["scan_group"] = clusters(((C >= GRP_CORR) & (D <= GRP_HAM)) | (df.dup_id.to_numpy()[:, None] == df.dup_id.to_numpy()[None, :]))

# ---- audit ---------------------------------------------------------------
audit = {}
g = df.groupby("dup_id")
size = g.size()
audit["exact_pixel_identical"] = dict(
    groups=int((df.groupby("pix_md5").size() > 1).sum()),
    redundant=int(n - df.pix_md5.nunique()))
audit["duplicate_clusters"] = dict(groups=int((size > 1).sum()), images=int(size[size > 1].sum()),
                                   redundant=int(n - df.dup_id.nunique()))
nsplit, ncls = g["split"].nunique(), g["cls"].nunique()
audit["duplicate_clusters"]["spanning_training_and_testing"] = int((nsplit > 1).sum())
audit["duplicate_clusters"]["with_conflicting_labels"] = int((ncls > 1).sum())
df["dup_cross_split"] = df.dup_id.map(nsplit) > 1
df["dup_label_conflict"] = df.dup_id.map(ncls) > 1
test = df[df.split == "Testing"]
audit["testing_images_with_duplicate_in_training"] = dict(
    count=int(test.dup_cross_split.sum()), of=int(len(test)),
    by_class={c: [int(t.dup_cross_split.sum()), int(len(t))] for c, t in test.groupby("cls")})
sg_split = df.groupby("scan_group")["split"].nunique()
test_leak = test.scan_group.map(sg_split) > 1
audit["testing_images_with_duplicate_or_neighbour_in_training"] = dict(
    count=int(test_leak.sum()), of=int(len(test)),
    by_class={c: [int(test_leak[t.index].sum()), int(len(t))] for c, t in test.groupby("cls")})
audit["label_conflict_files"] = df[df.dup_label_conflict][["path", "cls", "dup_id"]].to_dict("records")

# ---- clean set: one representative per duplicate cluster -----------------
keep = []
for did, t in df.groupby("dup_id"):
    major = t.cls.value_counts().idxmax()          # majority label wins in a conflict
    t = t[t.cls == major].sort_values(["split", "path"], ascending=[False, True])  # prefer Training copy
    keep.append(t.index[0])
clean = df.loc[sorted(keep)].copy()
audit["clean_set"] = dict(images=int(len(clean)), removed=int(n - len(clean)),
                          by_class=clean.cls.value_counts().sort_index().to_dict(),
                          scan_groups=int(clean.scan_group.nunique()),
                          images_in_multi_image_groups=int((clean.scan_group.map(clean.groupby("scan_group").size()) > 1).sum()),
                          largest_group=int(clean.groupby("scan_group").size().max()))
assert clean.groupby("scan_group")["cls"].nunique().max() == 1, "a scan group mixes classes"

# ---- group-aware stratified 70/15/15 split -------------------------------
rng = np.random.default_rng(SEED)
assign = {}
for cls, t in clean.groupby("cls"):
    gs = t.groupby("scan_group").size()
    order = rng.permutation(gs.index.values)
    order = sorted(order, key=lambda k: -gs[k])    # big groups first (stable w.r.t. the permutation)
    target = {k: v * len(t) for k, v in RATIOS.items()}
    have = {k: 0 for k in RATIOS}
    for gid in order:
        k = max(RATIOS, key=lambda s: (target[s] - have[s]) / target[s])
        assign[gid] = k; have[k] += gs[gid]
clean["subset"] = clean.scan_group.map(assign)
assert clean.groupby("scan_group")["subset"].nunique().max() == 1
tab = clean.groupby(["cls", "subset"]).size().unstack()[["train", "val", "test"]]
tab.loc["Total"] = tab.sum()
tab["all"] = tab.sum(axis=1)
audit["split_counts"] = tab.to_dict("index")
audit["split_fractions"] = (tab.loc["Total", ["train", "val", "test"]] / tab.loc["Total", "all"]).round(4).to_dict()
audit["subset_origin"] = clean.groupby(["subset", "split"]).size().unstack(fill_value=0).to_dict("index")
# class weights for the training subset (inverse frequency, normalised to mean 1)
tr = clean[clean.subset == "train"].cls.value_counts().sort_index()
w = (tr.sum() / (len(tr) * tr)); audit["train_class_weights"] = w.round(4).to_dict()
# leakage check on the final split: max cross-subset similarity that satisfies the group rule
ci = clean.index.values
sub = clean.subset.to_numpy(dtype=object)
M = ((C[np.ix_(ci, ci)] >= GRP_CORR) & (D[np.ix_(ci, ci)] <= GRP_HAM)) & (sub[:, None] != sub[None, :])
audit["cross_subset_pairs_violating_group_rule"] = int(np.triu(M, 1).sum())

df.to_csv(f"{out}/image_metadata_groups.csv", index=False)
clean[["path", "cls", "split", "width", "height", "dup_id", "scan_group", "subset"]].rename(
    columns={"split": "origin_folder", "cls": "label"}).to_csv(f"{out}/split_seed42.csv", index=False)
json.dump(audit, open(f"{out}/audit.json", "w"), indent=2, default=int)
print(json.dumps({k: v for k, v in audit.items() if k != "label_conflict_files"}, indent=2, default=int))
print("label conflicts:"); print(df[df.dup_label_conflict][["path", "dup_id"]].to_string())
print(tab)
