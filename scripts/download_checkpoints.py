"""Download the three checkpoints used by the application from the GitHub Release and verify them.

    python scripts/download_checkpoints.py                 # -> checkpoints/ (git-ignored)
    python scripts/download_checkpoints.py --dir D:/ckpt   # other folder (then: app.py --ckpt-dir D:/ckpt)

Release: https://github.com/BoburJm/brain-tumor-mri/releases/tag/checkpoints-v1 (about 433 MB).
Each file is checked against the SHA-256 in results/checkpoints.csv; a file that is already present
and correct is not downloaded again. Only the Python standard library is used.
"""
import argparse
import csv
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "https://github.com/BoburJm/brain-tumor-mri/releases/download/checkpoints-v1"
FILES = ["efficientnet_b0_s43.pt", "resnet50_s42.pt", "vit_b_16_s44.pt"]   # app/predictor.py RUNS


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest):
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total, done = int(r.headers.get("Content-Length", 0)), 0
        while block := r.read(1 << 20):
            f.write(block)
            done += len(block)
            if total:
                print(f"\r  {dest.name}: {done / 2**20:6.1f} / {total / 2**20:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "checkpoints"))
    args = ap.parse_args()
    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "results" / "checkpoints.csv", newline="") as f:
        expected = {r["file"]: r["sha256"] for r in csv.DictReader(f)}

    failed = []
    for name in FILES:
        dest = out / name
        if dest.exists() and sha256_of(dest) == expected[name]:
            print(f"  {name}: already present, checksum OK")
            continue
        try:
            download(f"{RELEASE}/{name}", dest)
        except Exception as e:                       # network error, 404, ...
            print(f"  {name}: download failed ({e})")
            failed.append(name)
            continue
        if sha256_of(dest) != expected[name]:
            print(f"  {name}: CHECKSUM MISMATCH - file deleted, please retry")
            dest.unlink()
            failed.append(name)
        else:
            print(f"  {name}: checksum OK")
    if failed:
        sys.exit(f"Failed: {', '.join(failed)}. Manual download: {RELEASE.replace('/download/', '/tag/')} "
                 f"-> put the files into {out}")
    print(f"All checkpoints in {out}. Start the app with: python app/app.py"
          + ("" if out == ROOT / "checkpoints" else f" --ckpt-dir {out}"))


if __name__ == "__main__":
    main()
