"""Shared helpers for the Word paper and the PowerPoint presentation (Stage 3).

Every result number comes from generated files, never from this code:
  results/numbers.tex          (scripts/aggregate.py)            -> R(key)
  data/metadata/*.json, *.csv  (Stage 1 audit)                    -> AUDIT[key]
  results/tables/*.tex         (scripts/aggregate.py)            -> latex_table(name)
"""
import csv
import json
import re
import subprocess
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC3 = ROOT / "docs/03_stage3"
FIG = ROOT / "results/figures"
GC = FIG / "gradcam"
TITLE = ("Leakage-Controlled Comparison of CNNs and a Vision Transformer for Brain Tumor MRI Classification, "
         "with a Grad-CAM Shortcut Analysis")
AUTHOR = "Bobur Jamoliddinov"
EMAIL = "boburjmb@gmail.com"
GROUP = "Group 210-25 SIR"
UNIVERSITY = "Tashkent University of Information Technologies"
CLASS_COLOURS = {"glioma": "2a78d6", "meningioma": "eb6834", "pituitary": "1baf7a", "no tumor": "eda100"}

_missing = []


def latex_to_text(s):
    for a, b in [("$\\pm$", "±"), ("\\_", "_"), ("\\%", "%"), ("$-$", "−"), ("--", "–"), ("$\\times$", "×"),
                 ("$r$", "r"), ("$\\rightarrow$", "→")]:
        s = s.replace(a, b)
    return s.strip()


def _load_numbers():
    t = (ROOT / "results/numbers.tex").read_text(encoding="utf-8")
    return {k: latex_to_text(v) for k, v in re.findall(r"\\@namedef\{R@([^}]*)\}\{(.*)\}\s*$", t, re.M)}


NUMBERS = _load_numbers()


def R(key):
    """A generated number; a missing key gives a visible TODO marker (and is reported by missing())."""
    if key not in NUMBERS:
        _missing.append(key)
        return f"[TODO:{key}]"
    return NUMBERS[key]


def _round(x, nd):
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def _load_audit():
    meta = ROOT / "data/metadata"
    a = json.loads((meta / "audit.json").read_text(encoding="utf-8"))
    eda = json.loads((meta / "eda_stats.json").read_text(encoding="utf-8"))
    with open(meta / "image_metadata_groups.csv", encoding="utf-8") as f:
        folders = [row["split"] for row in csv.DictReader(f)]
    files = len(folders)
    dup = a["duplicate_clusters"]
    leak = a["testing_images_with_duplicate_in_training"]
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
    return {
        "files": f"{files:,}",
        "n.training": f"{folders.count('Training'):,}",
        "n.testing": f"{folders.count('Testing'):,}",
        "dup.redundant": f"{dup['redundant']:,}",
        "dup.share": _round(100 * dup["redundant"] / files, 1),
        "leak.n": f"{leak['count']:,}",
        "leak.of": f"{leak['of']:,}",
        "leak.share": _round(100 * leak["count"] / leak["of"], 1),
        "leak.notumor": str(leak["by_class"]["no_tumor"][0]),
        "leak.notumor.all": str(leak["by_class"]["no_tumor"][1]),
        "conflict.word": words.get(dup["with_conflicting_labels"], str(dup["with_conflicting_labels"])),
        "clean": f"{a['clean_set']['images']:,}",
        "groups": f"{a['clean_set']['scan_groups']:,}",
        "size.bacc": _round(eda["metadata_only_baseline"]["tumor_vs_no_tumor_balanced_accuracy"], 3),
        "w.notumor": _round(a["train_class_weights"]["no_tumor"], 2),
        "w.tumor.min": _round(min(v for k, v in a["train_class_weights"].items() if k != "no_tumor"), 2),
        "w.tumor.max": _round(max(v for k, v in a["train_class_weights"].items() if k != "no_tumor"), 2),
    }


AUDIT = _load_audit()


def A(key):
    return AUDIT[key]


def latex_table(name):
    """Rows (list of cell lists) of a generated results/tables/<name>.tex booktabs table."""
    t = (ROOT / "results/tables" / f"{name}.tex").read_text(encoding="utf-8")
    body = t.split("\\toprule", 1)[1].split("\\bottomrule", 1)[0].replace("\\midrule", "")
    rows = []
    for line in body.split("\\\\"):
        line = line.strip()
        if line:
            rows.append([latex_to_text(c) for c in line.split("&")])
    return rows


def supervisor():
    """Supervisor name from docs/03_stage3/meta.tex; None while it is still a TODO."""
    t = (DOC3 / "meta.tex").read_text(encoding="utf-8")
    m = re.search(r"\\newcommand\{\\supervisor\}\{(.*)\}\s*$", t, re.M)
    value = m.group(1) if m else ""
    return None if ("TODO" in value or not value.strip()) else value.strip()


def docdate():
    t = (DOC3 / "meta.tex").read_text(encoding="utf-8")
    m = re.search(r"\\newcommand\{\\docdate\}\{(.*)\}\s*$", t, re.M)
    return m.group(1).strip() if m else ""


def missing():
    return sorted(set(_missing))


def export_pdf(path, out=None):
    """Export a .docx (Word) or .pptx (PowerPoint) to PDF with Microsoft Office on Windows."""
    path = Path(path).resolve()
    out = Path(out).resolve() if out else path.with_suffix(".pdf")
    if path.suffix == ".docx":
        ps = (f"$w = New-Object -ComObject Word.Application; $w.Visible = $false; $w.DisplayAlerts = 0; "
              f"try {{ $d = $w.Documents.Open('{path}', $false, $true); $d.Fields.Update() | Out-Null; "
              f"$d.ExportAsFixedFormat('{out}', 17); $d.Close($false) }} finally {{ $w.Quit() }}")
    else:
        ps = (f"$p = New-Object -ComObject PowerPoint.Application; "
              f"try {{ $pr = $p.Presentations.Open('{path}', $true, $false, $false); $pr.SaveAs('{out}', 32); "
              f"$pr.Close() }} finally {{ $p.Quit() }}")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps], check=True)
    return out
