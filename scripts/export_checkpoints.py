"""Copy the best checkpoint of every run into one folder for external storage.

    python scripts/export_checkpoints.py --out ../brain-tumor-mri-checkpoints

Each runs/<run>/best.pt becomes <out>/<run>.pt. The list with sizes and SHA-256 checksums is
written to <out>/SHA256SUMS.txt and to results/checkpoints.csv (committed), so that a downloaded
file can be checked and matched to the test evaluation log (results/test_evaluation_log.csv
stores the first 12 hex digits of the same checksum).

To use a downloaded checkpoint, put it back as runs/<run>/best.pt next to the run's config.yaml,
or load it directly:
    model = build_model(name, pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ckpt in sorted((ROOT / "runs").glob("*/best.pt")):
        run = ckpt.parent.name
        if run.startswith("_"):              # smoke tests are not exported
            continue
        sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        dst = out / f"{run}.pt"
        shutil.copy2(ckpt, dst)
        rows.append({"run": run, "file": dst.name, "size_mb": round(ckpt.stat().st_size / 2**20, 1), "sha256": sha})
        print(f"{run:28s} {rows[-1]['size_mb']:7.1f} MB  {sha[:12]}")
    df = pd.DataFrame(rows)
    (out / "SHA256SUMS.txt").write_text("".join(f"{r.sha256}  {r.file}\n" for r in df.itertuples()))
    df.to_csv(ROOT / "results" / "checkpoints.csv", index=False)
    log = pd.read_csv(ROOT / "results" / "test_evaluation_log.csv")
    match = {r.run: r.checkpoint_sha256_12 for r in log.itertuples()}
    bad = [r.run for r in df.itertuples() if match.get(r.run) != r.sha256[:12]]
    print(f"{len(df)} checkpoints -> {out}; checksum mismatch with the test log: {bad or 'none'}")


if __name__ == "__main__":
    main()
