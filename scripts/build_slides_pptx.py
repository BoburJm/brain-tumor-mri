"""Build the final presentation (PowerPoint, 16:9): 15 slides + 2 backup slides.

Numbers come from generated files via scripts/docgen.py; figures from results/figures and docs/01_stage1/figures.

Usage:
  python scripts/build_slides_pptx.py          # -> docs/03_stage3/slides3.pptx
  python scripts/build_slides_pptx.py --pdf    # also slides3.pdf (needs Microsoft PowerPoint)
"""
import argparse
import re
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docgen import (AUTHOR, DOC3, FIG, GC, GROUP, ROOT, UNIVERSITY, A, R, docdate, export_pdf,  # noqa: E402
                    latex_table, missing, supervisor)

OUT = DOC3 / "slides3.pptx"
STAGE1 = ROOT / "docs/01_stage1/figures"

# ---- design tokens ------------------------------------------------------------------------------
NAVY = RGBColor(0x13, 0x23, 0x3A)      # title slide, badges, table headers
INK = RGBColor(0x1B, 0x24, 0x33)       # body text
MUTED = RGBColor(0x5B, 0x64, 0x72)     # secondary text
RULE = RGBColor(0xDD, 0xE1, 0xE6)      # hairlines
SAND = RGBColor(0xF3, 0xF1, 0xEC)      # tiles and panels
TINT = RGBColor(0xE8, 0xEE, 0xF6)      # boxes that come from the training code
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BAD = RGBColor(0xB3, 0x26, 0x1E)       # wrong predictions
TODO = RGBColor(0xF2, 0xA0, 0x3D)      # visible placeholder on the dark title slide
CLASSES = [("Glioma", "2A78D6"), ("Meningioma", "EB6834"), ("Pituitary", "1BAF7A"), ("No tumor", "EDA100")]
FONT, FONT_SB, MONO = "Segoe UI", "Segoe UI Semibold", "Consolas"
W, H = Inches(13.333), Inches(7.5)
LM = Inches(0.6)
CW = W - 2 * LM          # content width
TOP = Inches(1.75)       # content top
N_MAIN = 15


def rgb(hexstr):
    return RGBColor.from_string(hexstr)


# ---- inline markup: {R:key} {A:key} **bold** *italic* `code` ^{sup} _{sub} -----------------------
TOKEN = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+`|\^\{[^}]*\}|_\{[^}]*\})")


def expand(text):
    text = re.sub(r"\{R:([^}]+)\}", lambda m: R(m.group(1)), text)
    return re.sub(r"\{A:([^}]+)\}", lambda m: A(m.group(1)), text)


def add_runs(par, text, size, color=INK, bold=False, font=FONT):
    for part in TOKEN.split(expand(text)):
        if not part:
            continue
        r = par.add_run()
        f = r.font
        f.size, f.color.rgb, f.name, f.bold = Pt(size), color, font, bold
        if part.startswith("**"):
            r.text = part[2:-2]
            f.name = FONT_SB if font == FONT else font
            f.bold = font != FONT
        elif part.startswith("*"):
            r.text, f.italic = part[1:-1], True
        elif part.startswith("`"):
            r.text, f.name = part[1:-1], MONO
        elif part.startswith("^{") or part.startswith("_{"):
            r.text = part[2:-1]
            r._r.get_or_add_rPr().set("baseline", "30000" if part[0] == "^" else "-25000")
        else:
            r.text = part


def textbox(slide, x, y, w, h, paras, size=16, color=INK, font=FONT, align=PP_ALIGN.LEFT,
            anchor=MSO_ANCHOR.TOP, bullets=False, numbered=False, spacing=6, line=1.1, bold=False):
    """paras: list of strings (or (string, dict(size=, color=, bold=, font=, level=)))."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, item in enumerate(paras):
        text, opt = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = opt.get("align", align)
        p.space_after = Pt(opt.get("spacing", spacing))
        p.line_spacing = line
        if (bullets or numbered or opt.get("bullet")) and not opt.get("plain"):
            _bullet(p, opt.get("size", size), numbered=numbered, level=opt.get("level", 0))
        add_runs(p, text, opt.get("size", size), opt.get("color", color), opt.get("bold", bold),
                 opt.get("font", font))
    return tb


def _bullet(p, size, numbered=False, level=0):
    pPr = p._p.get_or_add_pPr()
    indent = int(Pt(size) * (1.25 if numbered else 0.95))
    pPr.set("marL", str(indent * (level + 1)))
    pPr.set("indent", str(-indent))
    clr = pPr.makeelement(qn("a:buClr"), {})
    srgb = clr.makeelement(qn("a:srgbClr"), {"val": "13233A" if level == 0 else "5B6472"})
    clr.append(srgb)
    pPr.append(clr)
    if numbered:
        pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": FONT_SB}))
        pPr.append(pPr.makeelement(qn("a:buAutoNum"), {"type": "arabicPeriod"}))
    else:
        pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•" if level == 0 else "–"}))


def rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None):
    s = slide.shapes.add_shape(shape, x, y, w, h)
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(0.75)
    s.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def shape_text(s, text, size, color=WHITE, bold=True, align=PP_ALIGN.CENTER, font=None):
    tf = s.text_frame
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    add_runs(p, text, size, color, False, font or (FONT_SB if bold else FONT))


def picture(slide, path, x, y, w, h, align="center"):
    """Fit an image into the box (x, y, w, h), keeping its aspect ratio."""
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = int(iw * scale), int(ih * scale)
    px = x + (w - pw) // 2 if align == "center" else x
    pic = slide.shapes.add_picture(str(path), px, y + (h - ph) // 2 if align == "center" else y, pw, ph)
    return pic


def badge(slide, x, y, text, w=Inches(0.62), h=Inches(0.34), fill=NAVY, size=12):
    b = rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.3)
    shape_text(b, text, size)
    return b


def stat_tile(slide, x, y, w, h, label, value, note=None, marker=None):
    """Stat tile: label (sentence case), value (semibold), optional note; text in text inks only."""
    rect(slide, x, y, w, h, SAND)
    if marker is not None:
        rect(slide, x, y, Inches(0.07), h, marker)
    pad = Inches(0.22)
    textbox(slide, x + pad, y + Inches(0.16), w - 2 * pad, Inches(0.3), [label], size=12, color=MUTED)
    textbox(slide, x + pad, y + Inches(0.42), w - 2 * pad, Inches(0.6), [value], size=28, font=FONT_SB)
    if note:
        textbox(slide, x + pad, y + Inches(1.0), w - 2 * pad, h - Inches(1.05), [note], size=11, color=MUTED,
                line=1.05)


def table(slide, x, y, w, rows, col_w=None, size=12, row_h=Inches(0.36), first_bold=True, highlight=None,
          left_cols=(0,)):
    """Native table: navy header, hairline rows, optional highlighted row index."""
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, x, y, w, row_h * nr)
    tbl = gt.table
    tblPr = tbl._tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = tblPr.makeelement(qn("a:tableStyleId"), {})
        tblPr.append(sid)
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # "No Style, No Grid"
    if col_w:
        total = sum(col_w)
        for j, cw in enumerate(col_w):
            tbl.columns[j].width = int(w * cw / total)
    for i, row in enumerate(rows):
        tbl.rows[i].height = row_h
        for j, text in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if i == 0 else (SAND if highlight == i else WHITE)
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j in left_cols else PP_ALIGN.CENTER
            c.text_frame.word_wrap = True
            if i == 0:
                add_runs(p, text, size - 1, WHITE, False, FONT_SB)
            else:
                add_runs(p, text, size, INK, False, FONT_SB if (j == 0 and first_bold) else FONT)
            _cell_border(c, bottom=i > 0)
    return gt


def _cell_border(cell, bottom=True):
    """Hairline under the cell, no other borders. The line elements must precede the cell fill in a:tcPr."""
    tcPr = cell._tc.get_or_add_tcPr()
    for k, tag in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
        ln = tcPr.makeelement(qn(tag), {"w": "9525" if (tag == "a:lnB" and bottom) else "0"})
        if tag == "a:lnB" and bottom:
            sf = ln.makeelement(qn("a:solidFill"), {})
            sf.append(sf.makeelement(qn("a:srgbClr"), {"val": "DDE1E6"}))
            ln.append(sf)
        else:
            ln.append(ln.makeelement(qn("a:noFill"), {}))
        tcPr.insert(k, ln)


def arrow(slide, x1, y1, x2, y2, color=MUTED):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
    c.line.color.rgb = color
    c.line.width = Pt(1.25)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return c


# ---- slide frame ---------------------------------------------------------------------------------
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = W, H
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    def slide(self, kicker, title, backup=False):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        textbox(s, LM, Inches(0.42), CW, Inches(0.3), [kicker.upper()], size=11, color=MUTED, font=FONT_SB)
        textbox(s, LM, Inches(0.68), CW, Inches(0.7), [title], size=28, color=INK, font=FONT_SB)
        rect(s, LM, Inches(1.36), Inches(0.7), Emu(45720), NAVY)
        # footer
        rect(s, LM, Inches(6.98), CW, Emu(9525), RULE)
        textbox(s, LM, Inches(7.06), Inches(8), Inches(0.3),
                [f"{AUTHOR}  ·  Brain tumor MRI classification  ·  Final presentation"], size=10, color=MUTED)
        num = f"B{self.n - N_MAIN}" if backup else f"{self.n:02d} / {N_MAIN}"
        textbox(s, W - LM - Inches(2), Inches(7.06), Inches(2), Inches(0.3), [num], size=10, color=MUTED,
                align=PP_ALIGN.RIGHT, font=FONT_SB)
        return s

    def save(self):
        self.prs.core_properties.title = "Brain Tumor Classification Using MRI - final presentation"
        self.prs.core_properties.author = AUTHOR
        self.prs.save(str(OUT))


# ---- slides --------------------------------------------------------------------------------------
def s01_title(d):
    s = d.prs.slides.add_slide(d.blank)
    d.n += 1
    rect(s, 0, 0, W, H, NAVY)
    textbox(s, LM, Inches(0.7), CW, Inches(0.3), [UNIVERSITY.upper()], size=12, color=rgb("AFC2DA"), font=FONT_SB)
    textbox(s, LM, Inches(1.75), Inches(11.5), Inches(1.0), ["Brain Tumor Classification Using MRI"], size=44,
            color=WHITE, font=FONT_SB)
    textbox(s, LM, Inches(2.75), Inches(11.5), Inches(0.9),
            ["Leakage-controlled comparison of ResNet50, EfficientNet-B0 and ViT-B/16, Grad-CAM explainability "
             "and a working application"], size=20, color=rgb("D6DFEA"))
    textbox(s, LM, Inches(3.75), Inches(8), Inches(0.4), ["Final project presentation  ·  Stage 3"], size=16,
            color=rgb("AFC2DA"))
    x = LM
    for name, col in CLASSES:  # the four classes as the deck motif, always labelled
        rect(s, x, Inches(4.55), Inches(0.42), Inches(0.08), rgb(col))
        textbox(s, x, Inches(4.7), Inches(1.6), Inches(0.3), [name], size=12, color=rgb("D6DFEA"))
        x += Inches(1.75)
    textbox(s, LM, Inches(5.7), Inches(9), Inches(0.4), [f"**{AUTHOR}**  ·  {GROUP}  ·  {docdate()}"], size=16,
            color=WHITE)
    sup = supervisor()
    textbox(s, LM, Inches(6.15), Inches(9), Inches(0.4),
            [("Supervisor: " + (sup or "TODO: supervisor name"), dict(color=WHITE if sup else TODO))], size=14,
            color=WHITE)


def s02_problem(d):
    s = d.slide("Introduction", "Research problem and objectives")
    textbox(s, LM, TOP, Inches(5.6), Inches(1.6),
            ["**Problem.** Classify one 2D brain MRI slice as glioma, meningioma, pituitary tumor or no tumor.",
             "Published models report 95–99% on public Kaggle collections — but are the test images independent "
             "of the training images?"], size=16, spacing=10)
    textbox(s, LM, Inches(3.55), Inches(5.6), Inches(0.4), ["**Objectives**"], size=16)
    textbox(s, LM, Inches(4.0), Inches(5.6), Inches(2.6),
            ["audit the data and build a leakage-free protocol", "compare three model families fairly",
             "explain the predictions with Grad-CAM", "deploy the best trade-off in an application"],
            size=16, bullets=True, spacing=6)
    qs = [("RQ1", "How much is duplicated, and how much of the official test folder is in training?"),
          ("RQ2", "ResNet50 vs EfficientNet-B0 vs ViT-B/16 on a clean split: macro-F1, errors, cost?"),
          ("RQ3", "How much does a naive image-level split inflate the score?"),
          ("RQ4", "Do the models look at the head and lesion, or at shortcuts (borders, padding)?")]
    x0, y = Inches(6.75), TOP
    for tag, q in qs:
        rect(s, x0, y, Inches(5.98), Inches(1.12), SAND)
        badge(s, x0 + Inches(0.2), y + Inches(0.38), tag)
        textbox(s, x0 + Inches(1.0), y + Inches(0.12), Inches(4.8), Inches(0.9), [q], size=15,
                anchor=MSO_ANCHOR.MIDDLE)
        y += Inches(1.24)


def s03_related(d):
    s = d.slide("Background", "Related work and gap")
    textbox(s, LM, TOP, Inches(6.4), Inches(4.8),
            ["**CNN transfer learning** on Figshare (3 classes): 91% with hand-crafted features (2015) → 98.7% "
             "with fine-tuned VGG16",
             "**Four-class Kaggle collections:** ViT 96.9–98.7%, Swin > 98.8%; on this dataset **98.73%** with an "
             "image-level split and no de-duplication (Rasheed et al., 2025)",
             "**Leakage:** “Clever Hans” bias in a brain MRI dataset (Wallis & Buvat, 2022); 28.8% of test images "
             "duplicated in a public corpus (Vangala et al., 2026)"], size=16, bullets=True, spacing=14)
    x0 = Inches(7.45)
    textbox(s, x0, TOP, Inches(5.2), Inches(0.4), ["**Gap addressed by this project**"], size=16)
    gaps = ["High scores on *unaudited* splits", "Few controlled comparisons of model families that include cost",
            "Grad-CAM shown as an illustration, not used as a *test* for shortcuts"]
    y = TOP + Inches(0.55)
    for i, g in enumerate(gaps, 1):
        rect(s, x0, y, Inches(5.28), Inches(1.15), SAND)
        textbox(s, x0 + Inches(0.25), y + Inches(0.1), Inches(0.6), Inches(0.9), [str(i)], size=30, font=FONT_SB,
                color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
        textbox(s, x0 + Inches(0.9), y + Inches(0.1), Inches(4.2), Inches(0.95), [g], size=16,
                anchor=MSO_ANCHOR.MIDDLE)
        y += Inches(1.3)


def s04_dataset(d):
    s = d.slide("RQ1 · Dataset audit (Stage 1)", "Dataset audit: duplicates and test leakage")
    tiles = [("Redundant copies", "{A:dup.redundant}", "{A:dup.share}% of {A:files} files (perceptual hash + "
              "correlation)"),
             ("Official test images also in training", "{A:leak.share}%",
              "{A:leak.n} of {A:leak.of}, including all {A:leak.notumor} no-tumor test images"),
             ("Clean set after de-duplication", "{A:clean}",
              "{A:groups} scan groups, split 70/15/15 by group: {R:n.train} / {R:n.val} / {R:n.test}")]
    x, tw = LM, Inches(3.9)
    for label, value, note in tiles:
        stat_tile(s, x, TOP, tw, Inches(1.75), label, value, note)
        x += tw + Inches(0.17)
    textbox(s, LM, Inches(3.8), Inches(5.0), Inches(3.0),
            ["Kaggle *Brain Tumor Classification (MRI)*: {A:files} JPEG slices, no patient IDs",
             "{A:conflict.word} duplicate clusters with conflicting labels",
             "Image size alone separates tumor from no tumor with {A:size.bacc} balanced accuracy ⇒ "
             "**shortcut risk**, removed by head crop and padding"], size=15, bullets=True, spacing=8)
    picture(s, STAGE1 / "fig6_test_leakage.png", Inches(5.85), Inches(3.75), Inches(6.88), Inches(3.0))


def s05_preprocessing(d):
    s = d.slide("Method", "Preprocessing and augmentation")
    textbox(s, LM, TOP, Inches(4.6), Inches(0.4), ["**All subsets (deterministic)**"], size=16)
    textbox(s, LM, TOP + Inches(0.5), Inches(4.6), Inches(2.6),
            ["greyscale decoding", "head crop (largest bright component, threshold 15, 3% margin)",
             "zero-pad to a square", "resize to 224 × 224", "3 channels, ImageNet normalisation"],
            size=15, numbered=True, spacing=5)
    textbox(s, LM, Inches(4.75), Inches(4.6), Inches(1.0),
            ["**Training only:** flip, rotation ±15°, zoom 0.9–1.1, shift ±5%, contrast, brightness"], size=15)
    rect(s, LM, Inches(5.75), Inches(4.6), Inches(0.95), SAND)
    textbox(s, LM + Inches(0.2), Inches(5.83), Inches(4.25), Inches(0.8),
            ["The same functions run in training and in the app (`src/preprocess.py`); a test checks pixel "
             "identity."], size=13, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    picture(s, STAGE1 / "fig8_preprocessing.png", Inches(5.5), TOP, Inches(7.2), Inches(5.0))


def s06_models(d):
    s = d.slide("Method", "Three architectures, one protocol")
    rows = [["Model", "Key idea", "Activation", "Params (M)", "GMACs"],
            ["EfficientNet-B0", "MBConv: depthwise convolution, squeeze-and-excitation, compound scaling",
             "SiLU (Swish); sigmoid in SE", "{R:eff.params}", "{R:eff.gmacs}"],
            ["ResNet50", "Bottleneck residual blocks, y = σ(F(x) + x)", "ReLU", "{R:res.params}", "{R:res.gmacs}"],
            ["ViT-B/16", "196 patches of 16 × 16 px, 12 layers of softmax(QK^{T}/√d)V", "GELU (MLP); softmax in "
             "attention", "{R:vit.params}", "{R:vit.gmacs}"]]
    table(s, LM, TOP, CW, rows, col_w=[2.0, 5.6, 2.9, 1.3, 1.1], size=14, row_h=Inches(0.62), left_cols=(0, 1, 2))
    textbox(s, LM, Inches(4.55), CW, Inches(2.2),
            ["torchvision, ImageNet-1k weights for all three; **the whole network is fine-tuned**",
             "New head: a linear layer with 4 outputs (logits *z*) → **softmax** *p*_{c} = exp(*z*_{c}) / "
             "Σ_{k} exp(*z*_{k}) (inside the loss in training, explicit in the app)",
             "Same data, preprocessing, loss, schedule and early stopping for every model"],
            size=16, bullets=True, spacing=10)


def s07_training(d):
    s = d.slide("Method", "Training configuration (identical for all models)")
    textbox(s, LM, TOP, Inches(5.4), Inches(0.4), ["**Class-weighted cross-entropy**"], size=16)
    rect(s, LM, TOP + Inches(0.55), Inches(5.4), Inches(1.5), SAND)
    textbox(s, LM + Inches(0.3), TOP + Inches(0.62), Inches(4.9), Inches(1.4),
            ["*L* = − Σᵢ *w*(*y*ᵢ) log *p*ᵢ(*y*ᵢ) / Σᵢ *w*(*y*ᵢ)",
             "*w*_{c} = *N* / (*K* · *n*_{c})"], size=20, font="Cambria Math", spacing=10,
            anchor=MSO_ANCHOR.MIDDLE)
    textbox(s, LM, TOP + Inches(2.3), Inches(5.4), Inches(2.0),
            ["= the mean of the per-class losses: every class weighs the same, as macro-F1 assumes.",
             "No tumor *w* = {A:w.notumor}; tumor classes {A:w.tumor.min}–{A:w.tumor.max}."], size=15,
            color=MUTED, spacing=8)
    rows = [["Setting", "Value"],
            ["Optimiser", "AdamW; lr 10^{−4} (ViT 5·10^{−5})"],
            ["Schedule", "2 warm-up epochs, cosine to 0 at epoch 30"],
            ["Stopping", "validation macro-F1, patience 5, best kept"],
            ["Batch, precision", "32; mixed precision"],
            ["Seeds", "42, 43, 44 → mean ± sd"],
            ["Hardware", "{R:env.gpu}"],
            ["Test subset", "**once per run**, logged; a second run is refused"]]
    table(s, Inches(6.5), TOP, Inches(6.23), rows, col_w=[2.0, 4.2], size=14, row_h=Inches(0.52), left_cols=(0, 1))


def s08_results(d):
    s = d.slide("RQ2 · Results", "Comparative results: {R:n.test} test images, 3 seeds")
    tiles = [("ViT-B/16 · test macro-F1", "{R:vit.macro_f1}", "{R:vit.latcpu} ms per image on a CPU"),
             ("EfficientNet-B0 · test macro-F1", "{R:eff.macro_f1}", "{R:eff.latcpu} ms per image on a CPU · "
              "deployed"),
             ("ResNet50 · test macro-F1", "{R:res.macro_f1}", "{R:res.latcpu} ms per image on a CPU")]
    x, tw = LM, Inches(3.9)
    for i, (label, value, note) in enumerate(tiles):
        stat_tile(s, x, TOP, tw, Inches(1.45), label, value, note, marker=NAVY if i == 1 else None)
        x += tw + Inches(0.17)
    rows = latex_table("test_performance")
    table(s, LM, Inches(3.4), CW, rows, col_w=[2.2] + [1.6] * 6, size=13, row_h=Inches(0.4), highlight=1)
    textbox(s, LM, Inches(5.2), CW, Inches(1.7),
            ["ViT-B/16 best in every seed, but by {R:diff.vit.eff.f1} / {R:diff.vit.res.f1} macro-F1 — inside "
             "single-run 95% CIs (ViT seed 42: {R:vit.s42.testf1ci}); McNemar significant in {R:mc.nsig} of "
             "{R:mc.n} tests; validation ranked EfficientNet-B0 first ({R:eff.valf1})",
             "EfficientNet-B0 needs {R:ratio.vit.eff.gmacs}× less compute and is {R:ratio.vit.eff.cpu}× faster "
             "on a CPU than ViT-B/16 ⇒ **deployed model**"], size=15, bullets=True, spacing=6)


def s09_errors(d):
    s = d.slide("RQ2 errors · RQ3 naive split", "Errors and the naive split")
    picture(s, FIG / "fig_confusion.png", LM, TOP, Inches(6.0), Inches(2.6))
    textbox(s, LM, Inches(4.45), Inches(6.0), Inches(2.3),
            ["Main confusion: **glioma ↔ meningioma** ({R:eff.glimenshare}% / {R:res.glimenshare}% / "
             "{R:vit.glimenshare}% of the errors of EfficientNet-B0 / ResNet50 / ViT-B/16)",
             "{R:n.test.testing.gli} glioma images from the official Testing folder cause many of them"],
            size=15, bullets=True, spacing=6)
    x0 = Inches(6.95)
    picture(s, FIG / "fig_rq3.png", x0, TOP, Inches(5.78), Inches(1.9))
    stat_tile(s, x0, Inches(3.85), Inches(2.8), Inches(1.4), "Naive − clean macro-F1", "{R:rq3.diff.macro_f1} pp")
    stat_tile(s, x0 + Inches(2.98), Inches(3.85), Inches(2.8), Inches(1.4), "Leaked test images correct",
              "{R:rq3.group.n} / {R:rq3.group.n}")
    textbox(s, x0, Inches(5.45), Inches(5.78), Inches(1.4),
            ["The model exploits the leakage completely, yet the headline score rises only slightly: "
             "**the headline number hides the leakage.**"], size=15)


def s10_gradcam(d):
    s = d.slide("RQ4 · Explainability", "Grad-CAM: where do the models look?")
    picture(s, GC / "gradcam_compare.png", LM, TOP - Inches(0.1), Inches(3.3), Inches(5.15), align="left")
    x0 = Inches(4.35)
    textbox(s, x0, TOP, Inches(8.3), Inches(0.4), ["**Share of the heat map** ({R:n.test} test images)"], size=15)
    rows = [["", "Inside the head", "In the 10% border"],
            ["EfficientNet-B0", "{R:gc.eff.head}", "{R:gc.eff.border}"],
            ["ResNet50", "{R:gc.res.head}", "{R:gc.res.border}"],
            ["ViT-B/16", "{R:gc.vit.head}", "{R:gc.vit.border}"],
            ["ViT-B/16, attention rollout", "{R:gc.roll.head}", "{R:gc.roll.border}"],
            ["Uniform map (chance level)", "{R:gc.headarea}", "{R:gc.borderarea}"]]
    table(s, x0, TOP + Inches(0.45), Inches(8.38), rows, col_w=[3.4, 2.4, 2.4], size=14, row_h=Inches(0.4),
          highlight=5)
    textbox(s, x0, Inches(4.75), Inches(8.38), Inches(2.1),
            ["CNNs: maps on the head and the lesion, not on borders or padding, for correct and wrong "
             "predictions alike ⇒ **no shortcut visible**",
             "Testing-folder gliomas: the CNNs look at the lesion but call it meningioma ⇒ label/source problem",
             "ViT-B/16: chance level with both methods ⇒ inconclusive; sanity checks passed (backup B2)"],
            size=14, bullets=True, spacing=5)


def s11_app(d):
    s = d.slide("Application", "Application: architecture and user interface")
    steps = [("Upload file → decode greyscale", False), ("Head crop, pad, 224², normalise  (src/)", True),
             ("Model: EfficientNet-B0 / ResNet50 / ViT-B/16", True), ("Softmax → 4 class probabilities", False),
             ("Grad-CAM for the predicted class  (src/)", True), ("Gradio UI: class, bars, overlay, time", False)]
    x, y, bw, bh, gap = LM, TOP - Inches(0.1), Inches(4.6), Inches(0.5), Inches(0.2)
    for i, (label, from_src) in enumerate(steps):
        b = rect(s, x, y, bw, bh, TINT if from_src else WHITE, line=RULE if not from_src else None,
                 shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.15)
        shape_text(b, label, 14, INK, bold=False)
        if i < len(steps) - 1:
            arrow(s, x + bw // 2, y + bh, x + bw // 2, y + bh + gap)
        y += bh + gap
    textbox(s, LM, y, Inches(4.6), Inches(0.9),
            ["Tinted: imported from the training code. Checkpoints from the GitHub release, SHA-256 checked, "
             "loaded once. CPU: {R:app.eff.ms} ms per image (EfficientNet-B0), {R:app.vit.ms} ms (ViT-B/16)."],
            size=12, color=MUTED)
    pic = picture(s, FIG / "app_screenshot.png", Inches(5.6), TOP - Inches(0.15), Inches(7.13), Inches(5.2))
    pic.line.color.rgb = RULE
    pic.line.width = Pt(0.75)


def s12_demo(d):
    s = d.slide("Application", "Live demonstration")
    steps = ["`python app/app.py` → open http://127.0.0.1:7860",
             "Example image → EfficientNet-B0 → **Predict**: class, probability, time",
             "Grad-CAM overlay; switch to ViT-B/16 and compare the maps",
             "Upload an invalid file → error message, the app keeps running",
             "Code: `app/predictor.py` — where the checkpoint is loaded, preprocessing imported from `src/`, softmax "
             "and Grad-CAM computed"]
    y = TOP
    for i, st in enumerate(steps, 1):
        c = rect(s, LM, y, Inches(0.62), Inches(0.62), NAVY, shape=MSO_SHAPE.OVAL)
        shape_text(c, str(i), 18)
        textbox(s, LM + Inches(0.9), y, Inches(10.8), Inches(0.62), [st], size=18, anchor=MSO_ANCHOR.MIDDLE)
        y += Inches(0.86)
    textbox(s, LM, Inches(6.25), CW, Inches(0.5),
            ["Backup B1: two correct and two incorrect predictions with Grad-CAM (all four are in the app’s example "
             "list)."], size=14, color=MUTED)


def s13_github(d):
    s = d.slide("Reproducibility", "GitHub repository and how to run it")
    tree = ["app/        Gradio app + prediction core", "src/        preprocess, data, models, train,",
            "            evaluate, metrics, gradcam", "scripts/    queue, aggregate, figures, gradcam,",
            "            download_checkpoints, documents", "configs/    one YAML per model",
            "tests/      unit + application tests", "results/    tables, figures, numbers.tex, test log",
            "data/       split CSV, audit metadata", "docs/       reports, paper, slides, decisions"]
    rect(s, LM, TOP, Inches(5.9), Inches(3.75), SAND)
    textbox(s, LM + Inches(0.3), TOP + Inches(0.25), Inches(5.4), Inches(4.5), tree, size=14, font=MONO, spacing=3)
    x0 = Inches(6.85)
    textbox(s, x0, TOP, Inches(5.88), Inches(0.4), ["**Run on a CPU — no dataset needed**"], size=16)
    code = rect(s, x0, TOP + Inches(0.5), Inches(5.88), Inches(1.45), NAVY)
    code.text_frame.margin_left = Inches(0.25)
    textbox(s, x0 + Inches(0.25), TOP + Inches(0.62), Inches(5.5), Inches(1.3),
            ["pip install -r requirements.txt", "python scripts/download_checkpoints.py", "python app/app.py"],
            size=14, font=MONO, color=WHITE, spacing=4)
    textbox(s, x0, TOP + Inches(2.25), Inches(5.88), Inches(2.6),
            ["github.com/BoburJm/brain-tumor-mri (public)", "checkpoints: release `checkpoints-v1`, SHA-256 checked",
             "no images, checkpoints or secrets in git", "every number generated by `scripts/aggregate.py`"],
            size=15, bullets=True, spacing=6)


def s14_conclusions(d):
    s = d.slide("Conclusions", "Paper contributions and conclusions")
    rows = [("RQ1", "{A:dup.share}% of the files are duplicates; {A:leak.share}% of the official test folder is in "
                    "training ⇒ clean split of {A:clean} images"),
            ("RQ2", "ViT-B/16 {R:vit.macro_f1}, EfficientNet-B0 {R:eff.macro_f1}, ResNet50 {R:res.macro_f1}: "
                    "differences inside the CIs, compute differs {R:ratio.vit.eff.gmacs}× ⇒ H2a not supported, "
                    "H2b and H2c supported"),
            ("RQ3", "Leakage fully exploited (all leaked images correct) but hidden in the headline score ⇒ "
                    "H3 partly supported"),
            ("RQ4", "CNN maps on the head ({R:gc.eff.head}, {R:gc.res.head} vs {R:gc.headarea} for a uniform map), "
                    "not on borders; ViT-B/16 inconclusive")]
    y = TOP
    for tag, text in rows:
        badge(s, LM, y + Inches(0.12), tag)
        textbox(s, LM + Inches(0.9), y, Inches(11.2), Inches(0.85), [text], size=16, anchor=MSO_ANCHOR.MIDDLE)
        rect(s, LM, y + Inches(0.95), CW, Emu(9525), RULE)
        y += Inches(1.08)
    rect(s, LM, y + Inches(0.1), CW, Inches(0.72), SAND)
    textbox(s, LM + Inches(0.25), y + Inches(0.1), CW - Inches(0.5), Inches(0.72),
            ["**Deliverables:** IEEE-format paper, final report, tested Gradio application, public reproducible "
             "repository"], size=16, anchor=MSO_ANCHOR.MIDDLE)


def s15_limits(d):
    s = d.slide("Closing", "Limitations and future work")
    textbox(s, LM, TOP, Inches(5.9), Inches(0.4), ["**Limitations**"], size=16)
    textbox(s, LM, TOP + Inches(0.5), Inches(5.9), Inches(4.4),
            ["no patient IDs ⇒ an upper bound on patient-level performance",
             "small test subset (about 4 images per macro-F1 point)",
             "one dataset of 2D slices; labels not checked by experts",
             "Grad-CAM is coarse; no tumor masks; ViT maps uninterpretable",
             "research demo, not a medical device; cannot reject non-MRI input"], size=15, bullets=True, spacing=7)
    x0 = Inches(6.85)
    textbox(s, x0, TOP, Inches(5.88), Inches(0.4), ["**Future work**"], size=16)
    textbox(s, x0, TOP + Inches(0.5), Inches(5.88), Inches(2.6),
            ["interventional shortcut test (alter background and padding)", "expert review of Testing-folder gliomas",
             "external test set with patient IDs", "calibration and out-of-distribution check in the app"],
            size=15, bullets=True, spacing=7)
    q = rect(s, x0, Inches(5.25), Inches(5.88), Inches(1.4), NAVY)
    shape_text(q, "Thank you — questions?", 26)


def b1_cases(d):
    s = d.slide("Backup · Defense cases", "Two correct and two incorrect predictions (EfficientNet-B0)", backup=True)
    picture(s, GC / "defense_cases.png", LM, TOP - Inches(0.1), CW, Inches(4.0))
    textbox(s, LM, Inches(5.85), CW, Inches(1.0),
            ["1 meningioma — map on the mass.   2 pituitary — broad map above the skull base.",
             ("3 meningioma → no tumor — CT-like image, small frontal lesion missed.   4 glioma → meningioma — map on "
              "a well-delimited mass (Testing folder).", dict(color=BAD))], size=13, spacing=4,
            align=PP_ALIGN.CENTER)


def b2_sanity(d):
    s = d.slide("Backup · Explainability checks", "Grad-CAM sanity checks and ViT attention rollout", backup=True)
    picture(s, GC / "gradcam_sanity.png", LM, TOP - Inches(0.1), Inches(6.6), Inches(4.2))
    picture(s, GC / "gradcam_vit_rollout.png", Inches(7.6), TOP - Inches(0.2), Inches(5.1), Inches(5.1))
    textbox(s, LM, Inches(5.95), Inches(6.6), Inches(0.9),
            ["Predicted vs second class: mean r = {R:gc.eff.corr2} / {R:gc.res.corr2} / {R:gc.vit.corr2}; random "
             "vs trained weights: r = {R:gc.eff.corrrnd} / {R:gc.res.corrrnd} / {R:gc.vit.corrrnd}; repeated "
             "runs identical."], size=13, color=MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true", help="export slides3.pdf with Microsoft PowerPoint")
    args = ap.parse_args()
    d = Deck()
    for f in (s01_title, s02_problem, s03_related, s04_dataset, s05_preprocessing, s06_models, s07_training,
              s08_results, s09_errors, s10_gradcam, s11_app, s12_demo, s13_github, s14_conclusions, s15_limits,
              b1_cases, b2_sanity):
        f(d)
    d.save()
    print("written", OUT, "slides:", d.n)
    if missing():
        print("WARNING: missing number keys:", missing())
    if args.pdf:
        print("PDF:", export_pdf(OUT))


if __name__ == "__main__":
    main()
