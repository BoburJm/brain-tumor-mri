"""Build the final presentation (PowerPoint, 16:9): 15 slides + 2 backup slides, with speaker notes.

Style: sober research-report look that matches the application (app/app.py): white slides, a thin dark-blue
rule on top, Bahnschrift headings, figures with their source, charts drawn from the generated numbers.
The deployed model (EfficientNet-B0) carries the accent colour, the other two models are grey; the four
classes keep their colours from all documents. Every number comes from generated files via scripts/docgen.py.

Usage:
  python scripts/build_slides_pptx.py          # -> docs/03_stage3/slides3.pptx
  python scripts/build_slides_pptx.py --pdf    # also slides3.pdf (needs Microsoft PowerPoint)
"""
import argparse
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import qrcode
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docgen import AUTHOR, DOC3, FIG, GC, GROUP, ROOT, UNIVERSITY, A, R, docdate, export_pdf, missing  # noqa: E402

OUT = DOC3 / "slides3.pptx"
STAGE1 = ROOT / "docs/01_stage1/figures"
REPO = "https://github.com/BoburJm/brain-tumor-mri"
TMP = Path(tempfile.mkdtemp(prefix="slides_"))


def C(h):
    return RGBColor.from_string(h)


# ---- design tokens (same as the application) -------------------------------------------------------------
INK, INK2, MUTED, RULE, PANEL, WHITE = C("1B2430"), C("5B6573"), C("8A94A3"), C("D9DEE5"), C("F3F5F7"), C("FFFFFF")
ACCENT, ACCENT_L = C("1F4E79"), C("E8EEF5")
RED, AMBER, GREEN = C("B42318"), C("9A5B00"), C("1E7B4F")
MODEL = {"EfficientNet-B0": ACCENT, "ResNet50": C("6F7C8D"), "ViT-B/16": C("A3B1C2")}
CLASSES = [("Glioma", "2A78D6"), ("Meningioma", "EB6834"), ("Pituitary", "1BAF7A"), ("No tumor", "EDA100")]
HEAD, HEAD_R, BODY, BODY_SB, MONO, MATH = ("Bahnschrift SemiBold", "Bahnschrift", "Segoe UI", "Segoe UI Semibold",
                                           "Consolas", "Cambria Math")
W, H = Inches(13.333), Inches(7.5)
IN = Inches
N_MAIN = 15
LEFT, RIGHT = IN(0.8), IN(12.75)                      # content margins
SECTION_OF = {1: "Introduction", 2: "Introduction", 3: "Introduction", 4: "Data", 5: "Data", 6: "Method",
              7: "Method", 8: "Results", 9: "Results", 10: "Explainability", 11: "Application", 12: "Application",
              13: "Application", 14: "Conclusion", 15: "Conclusion"}


def num(key):
    """First number in a generated value, e.g. '0.958 ± 0.006' -> 0.958, '1,973' -> 1973."""
    return float(re.search(r"-?[\d,]*\.?\d+", R(key)).group(0).replace(",", ""))


def mean_sd(key):
    m, sd = (float(v) for v in re.findall(r"\d+\.\d+", R(key))[:2])
    return m, sd


# ---- inline markup: {R:key} {A:key} **bold** *italic* `code` ^{sup} _{sub} ---------------------------------
TOKEN = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+`|\^\{[^}]*\}|_\{[^}]*\})")


def expand(t):
    t = re.sub(r"\{R:([^}]+)\}", lambda m: R(m.group(1)), t)
    return re.sub(r"\{A:([^}]+)\}", lambda m: A(m.group(1)), t)


def add_runs(par, t, size, color=INK, font=BODY):
    for part in TOKEN.split(expand(t)):
        if not part:
            continue
        f_name, italic, baseline = font, False, None
        if part.startswith("**"):
            part, f_name = part[2:-2], (BODY_SB if font == BODY else font)
        elif part.startswith("*"):
            part, italic = part[1:-1], True
        elif part.startswith("`"):
            part, f_name = part[1:-1], MONO
        elif part.startswith("^{"):
            part, baseline = part[2:-1], "30000"
        elif part.startswith("_{"):
            part, baseline = part[2:-1], "-25000"
        if f_name in (BODY, BODY_SB):
            part = part.replace("ViT-B/16", "ViT\u2011B/16").replace("EfficientNet-B0", "EfficientNet\u2011B0")
        r = par.add_run()
        r.text = part
        r.font.size, r.font.color.rgb, r.font.name, r.font.italic = Pt(size), color, f_name, italic
        if baseline:
            r._r.get_or_add_rPr().set("baseline", baseline)


# ---- primitives -------------------------------------------------------------------------------------------
def rect(s, x, y, w, h, fill=None, line=None, lw=0.75, kind=MSO_SHAPE.RECTANGLE, radius=None, dash=None):
    sh = s.shapes.add_shape(kind, int(x), int(y), int(w), int(h))
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb, sh.line.width = line, Pt(lw)
        if dash:
            sh.line.dash_style = dash
    if radius is not None:
        sh.adjustments[0] = radius
    sh.shadow.inherit = False
    return sh


def text(s, x, y, w, h, paras, size=16, color=INK, font=BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         spacing=4, line=1.1, bullet=None):
    """paras: strings or (string, dict(size, color, font, align, bullet, spacing))."""
    tb = s.shapes.add_textbox(int(x), int(y), int(w), int(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, item in enumerate(paras):
        t, o = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = o.get("align", align)
        p.space_after = Pt(o.get("spacing", spacing))
        p.line_spacing = line
        sz = o.get("size", size)
        glyph = o.get("bullet", bullet)
        if glyph:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(int(Pt(sz) * 1.15)))
            pPr.set("indent", str(-int(Pt(sz) * 1.15)))
            add_runs(p, glyph + " ", sz, o.get("gcolor", ACCENT), BODY)
        add_runs(p, t, sz, o.get("color", color), o.get("font", font))
    return tb


def _line(s, x1, y1, x2, y2):
    """Straight connector without the theme style (the default theme would add a shadow to it)."""
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, int(x1), int(y1), int(x2), int(y2))
    style = c._element.find(qn("p:style"))
    if style is not None:
        c._element.remove(style)
    return c


def hline(s, x1, x2, y, color=RULE, width=0.75, dash=None):
    c = _line(s, x1, y, x2, y)
    c.line.color.rgb, c.line.width = color, Pt(width)
    if dash:
        c.line.dash_style = dash
    return c


def vline(s, x, y1, y2, color=RULE, width=0.75, dash=None):
    c = _line(s, x, y1, x, y2)
    c.line.color.rgb, c.line.width = color, Pt(width)
    if dash:
        c.line.dash_style = dash
    return c


def arrow(s, x1, y1, x2, y2, color=MUTED, width=1.25):
    c = _line(s, x1, y1, x2, y2)
    c.line.color.rgb, c.line.width = color, Pt(width)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "sm", "len": "sm"}))
    return c


def figure(s, path, x, y, w, h, source=None, align="left", border=True):
    """Picture fitted into the box (x, y, w, h), thin border, source line below. Returns the picture box."""
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih)
    pw, ph = int(iw * sc), int(ih * sc)
    px = x + (w - pw) / 2 if align == "center" else (x + w - pw if align == "right" else x)
    s.shapes.add_picture(str(path), int(px), int(y), pw, ph)
    if border:
        rect(s, px, y, pw, ph, None, line=RULE, lw=0.75)
    if source:
        text(s, px, y + ph + IN(0.06), max(pw, x + w - px), IN(0.3), [source], size=10, color=INK2)
    return px, y, pw, ph


def panel(s, x, y, w, h, fill=PANEL, rule=None):
    """Quiet grey area; with rule=colour it gets a 4-pt left rule (used for the one key message of a slide)."""
    rect(s, x, y, w, h, fill)
    if rule is not None:
        rect(s, x, y, IN(0.055), h, rule)


def heading(s, x, y, w, t, size=16, color=INK):
    return text(s, x, y, w, IN(0.4), [t], size=size, font=HEAD, color=color)


def numbered(s, x, y, n, size=13, fill=ACCENT, d=IN(0.3)):
    c = rect(s, x, y, d, d, fill, kind=MSO_SHAPE.OVAL)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    add_runs(tf.paragraphs[0], str(n), size, WHITE, HEAD)
    return c


# ---- assets: single MRI tiles cut out of the Grad-CAM figures, QR code ------------------------------------
def make_assets():
    a = {}

    def tiles(path):
        im = np.asarray(Image.open(path).convert("RGB")).astype(int)
        lab, _ = ndimage.label(np.abs(im - 255).sum(2) > 60)
        boxes = []
        for sl in ndimage.find_objects(lab):
            hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if hh > 150 and ww > 150 and abs(hh - ww) < 6:
                boxes.append((sl[0].start, sl[1].start, ww, hh))
        return [(x0, y0, ww, hh) for (y0, x0, ww, hh) in sorted(boxes, key=lambda b: (round(b[0] / 50), b[1]))]

    for prefix, fig in (("case", "defense_cases.png"), ("cmp", "gradcam_compare.png")):
        src = Image.open(GC / fig).convert("RGB")
        for i, (x0, y0, ww, hh) in enumerate(tiles(GC / fig)):
            a[f"{prefix}{i}"] = TMP / f"{prefix}{i}.png"
            src.crop((x0, y0, x0 + ww, y0 + hh)).save(a[f"{prefix}{i}"])
    qr = qrcode.QRCode(border=1, box_size=12)
    qr.add_data(REPO)
    qr.make(fit=True)
    a["qr"] = TMP / "qr.png"
    qr.make_image(fill_color="#1B2430", back_color="white").save(a["qr"])
    return a


# ---- deck frame -------------------------------------------------------------------------------------------
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = W, H
        self.blank = self.prs.slide_layouts[6]
        self.n = 0
        self.a = make_assets()

    def base(self):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        rect(s, 0, 0, W, IN(0.07), ACCENT)                        # the thin rule on top of every slide
        trans = s._element.makeelement(qn("p:transition"), {"spd": "med"})
        trans.append(trans.makeelement(qn("p:fade"), {}))
        s._element.append(trans)
        return s

    def slide(self, title, notes, lead=None, backup=False):
        s = self.base()
        rect(s, LEFT, IN(0.52), IN(0.06), IN(0.5), ACCENT)
        text(s, LEFT + IN(0.2), IN(0.42), IN(11.8), IN(0.7), [title], size=28, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
        if lead:
            text(s, LEFT + IN(0.2), IN(1.1), IN(11.6), IN(0.5), [lead], size=15, color=INK2)
        hline(s, LEFT, RIGHT, IN(7.0))
        text(s, LEFT, IN(7.07), IN(7), IN(0.3), [f"{AUTHOR}, Brain tumor classification using MRI"], size=10,
             color=INK2)
        right = "Backup " + f"B{self.n - N_MAIN}" if backup else f"{SECTION_OF[self.n]}      {self.n} / {N_MAIN}"
        text(s, RIGHT - IN(4), IN(7.07), IN(4), IN(0.3), [right], size=10, color=INK2, align=PP_ALIGN.RIGHT)
        s.notes_slide.notes_text_frame.text = expand(notes)
        return s

    def save(self, out=OUT):
        cp = self.prs.core_properties
        cp.title, cp.author = "Brain Tumor Classification Using MRI - final presentation", AUTHOR
        self.prs.save(str(out))


# ---- slides -----------------------------------------------------------------------------------------------
def s01_title(d):
    s = d.base()
    a = d.a
    text(s, LEFT, IN(0.95), IN(6.8), IN(0.4), [UNIVERSITY], size=15, color=INK2)
    text(s, LEFT, IN(1.45), IN(6.6), IN(2.0), ["Brain Tumor Classification", "Using MRI"], size=38, font=HEAD,
         spacing=0, line=1.0)
    rect(s, LEFT, IN(3.35), IN(1.3), IN(0.06), ACCENT)
    text(s, LEFT, IN(3.6), IN(6.5), IN(1.1),
         ["A leakage-controlled comparison of ResNet50, EfficientNet-B0 and ViT-B/16, with Grad-CAM explanations "
          "and a working application"], size=18, color=INK2, line=1.15)
    x = LEFT
    for (name, col), wd in zip(CLASSES, (1.15, 1.5, 1.25, 1.2)):    # the four classes, always labelled
        rect(s, x, IN(4.98), IN(0.16), IN(0.16), C(col))
        text(s, x + IN(0.24), IN(4.9), IN(1.4), IN(0.3), [name], size=13, color=INK)
        x += IN(wd)
    text(s, LEFT, IN(5.65), IN(6.5), IN(0.9), [(f"**{AUTHOR}**", dict(size=18)), f"{GROUP}, {docdate()}"],
         size=15, color=INK2, spacing=2)
    # an MRI slice and the Grad-CAM map of the deployed model
    for i, (tile, cap) in enumerate((("case0", "Test image, meningioma"), ("case1", "Grad-CAM, EfficientNet-B0"))):
        x0 = IN(7.75) + i * IN(2.55)
        figure(s, a[tile], x0, IN(0.95), IN(2.45), IN(2.45))
        text(s, x0, IN(3.47), IN(2.45), IN(0.3), [cap], size=11, color=INK2)
    rows = [("{A:leak.share}%", "of the official test images were copies of training images"),
            (mean_sd("eff.macro_f1")[0].__format__(".3f"), "test macro-F1 of the deployed EfficientNet-B0"),
            ("{R:eff.latcpu} ms", "per image on a CPU")]
    y = IN(4.15)
    for v, t in rows:
        hline(s, IN(7.75), RIGHT, y)
        text(s, IN(7.75), y + IN(0.12), IN(1.45), IN(0.45), [v], size=20, font=HEAD, color=ACCENT)
        text(s, IN(9.25), y + IN(0.15), IN(3.5), IN(0.5), [t], size=13, color=INK)
        y += IN(0.72)
    hline(s, IN(7.75), RIGHT, y)
    s.notes_slide.notes_text_frame.text = expand(
        "Good afternoon. My project classifies brain tumors from a single MRI slice into four classes: glioma, "
        "meningioma, pituitary tumor and no tumor. I compared three model families under leakage control, explained "
        "them with Grad-CAM and built a working application.")


def s02_problem(d):
    s = d.slide("Research problem and objectives",
                "Papers report 95 to 99 percent on these Kaggle collections. My question was whether the test images "
                "are really independent of the training images. Four research questions, four objectives.",
                lead="Published models report 95–99% accuracy on public Kaggle collections. Are their test images "
                     "really independent of the training images?")
    panel(s, LEFT, IN(1.85), IN(5.55), IN(1.3), rule=ACCENT)
    text(s, LEFT + IN(0.3), IN(2.0), IN(5.05), IN(1.1),
         ["**Task.** Classify one 2-D brain MRI slice into one of four classes: glioma, meningioma, pituitary "
          "tumor or no tumor."], size=16, line=1.15)
    heading(s, LEFT, IN(3.45), IN(5.5), "Objectives", size=17)
    text(s, LEFT, IN(3.95), IN(5.55), IN(2.6),
         ["Audit the data and build a leakage-free split", "Compare three model families under one protocol",
          "Explain the predictions with Grad-CAM", "Deploy the best accuracy-cost trade-off as an application"],
         size=16, bullet="•", spacing=8)
    rqs = [("RQ1", "How many images are duplicated, and how much of the official test folder also appears in "
                   "training?"),
           ("RQ2", "How do ResNet50, EfficientNet-B0 and ViT-B/16 compare on a clean split in macro-F1, errors "
                   "and cost?"),
           ("RQ3", "How much does a naive image-level split inflate the reported score?"),
           ("RQ4", "Do the models look at the head and the lesion, or at shortcuts such as borders and padding?")]
    y = IN(1.85)
    for tag, q in rqs:
        hline(s, IN(6.95), RIGHT, y)
        text(s, IN(6.95), y + IN(0.2), IN(0.9), IN(0.5), [tag], size=20, font=HEAD, color=ACCENT)
        text(s, IN(7.9), y + IN(0.2), IN(4.85), IN(0.95), [q], size=15, line=1.15)
        y += IN(1.18)
    hline(s, IN(6.95), RIGHT, y)


def s03_related(d):
    s = d.slide("Related work and the gap",
                "High accuracies are reported everywhere, up to 98.7 percent on exactly this dataset, but with "
                "image-level splits and no de-duplication. Leakage has been shown in similar datasets. The gap: "
                "unaudited splits, few fair comparisons with cost, and Grad-CAM used only as illustration.")
    y0 = IN(2.45)
    hline(s, LEFT, RIGHT, y0, color=RULE, width=2)
    events = [("2015", "Figshare, three classes", "91% with hand-crafted features (Cheng et al.)"),
              ("2019–2020", "Fine-tuned CNNs", "98.7% with VGG16 (Rehman et al.)"),
              ("2024–2025", "Four-class Kaggle sets", "ViT 96.9–98.7%, ViT/DeiT/Swin above 98.8%"),
              ("2025", "This dataset", "98.73% with an image-level split and no de-duplication")]
    for i, (yr, what, res) in enumerate(events):
        x = LEFT + IN(3.0) * i
        rect(s, x, y0 - IN(0.1), IN(0.2), IN(0.2), ACCENT if i == 3 else MODEL["ResNet50"], kind=MSO_SHAPE.OVAL)
        text(s, x, IN(1.75), IN(2.8), IN(0.5), [yr], size=20, font=HEAD, color=ACCENT if i == 3 else INK)
        text(s, x, y0 + IN(0.3), IN(2.75), IN(1.2), [f"**{what}**", (res, dict(color=INK2))], size=14, spacing=3)
    panel(s, LEFT, IN(4.2), IN(5.6), IN(2.45))
    heading(s, LEFT + IN(0.3), IN(4.4), IN(5.0), "Warning signs in the literature")
    text(s, LEFT + IN(0.3), IN(4.95), IN(5.05), IN(1.7),
         ["A widely used brain MRI dataset allows high accuracy without tumor information (Wallis and Buvat, 2022)",
          "Near-duplicates for 28.8% of the test images of a public corpus (Vangala et al., 2026)"],
         size=14, bullet="•", spacing=8, line=1.12)
    heading(s, IN(6.95), IN(4.4), IN(5.8), "Gap addressed by this project")
    text(s, IN(6.95), IN(4.95), IN(5.8), IN(1.7),
         ["High scores reported on splits that were never audited", "Few fair comparisons of model families that "
          "also report cost", "Grad-CAM shown as an illustration, not used to test for shortcuts"],
         size=15, bullet="•", spacing=8, line=1.12)


def s04_dataset(d):
    s = d.slide("The official test set overlaps with the training set",
                "The Kaggle dataset has {A:files} slices. With perceptual hashing I found {A:dup.redundant} redundant "
                "copies, and {A:leak.share} percent of the official test images also sit in the training folder. So I "
                "rebuilt a clean, group-aware split.")
    text(s, LEFT, IN(1.5), IN(4.5), IN(1.1), ["{A:leak.share}%"], size=64, font=HEAD, color=RED)
    text(s, LEFT, IN(2.7), IN(5.6), IN(0.9),
         ["of the official test images have a near-duplicate in the training folder ({A:leak.n} of {A:leak.of}, "
          "including all {A:leak.notumor} no-tumor test images)"], size=15, line=1.15)
    rows = [("{A:dup.redundant}", "redundant copies, {A:dup.share}% of {A:files} files"),
            (A("conflict.word").capitalize(), "duplicate clusters with conflicting labels"),
            ("{A:size.bacc}", "balanced accuracy for tumor vs no tumor from image size alone, a shortcut risk")]
    y = IN(3.75)
    for v, t in rows:
        hline(s, LEFT, IN(6.4), y)
        text(s, LEFT, y + IN(0.1), IN(1.15), IN(0.45), [v], size=19, font=HEAD)
        text(s, LEFT + IN(1.25), y + IN(0.12), IN(4.35), IN(0.5), [t], size=13.5, line=1.1)
        y += IN(0.6)
    hline(s, LEFT, IN(6.4), y)
    figure(s, STAGE1 / "fig6_test_leakage.png", IN(6.95), IN(1.6), IN(5.8), IN(2.4),
           source="Official test images with a duplicate in training, per class (Stage 1 audit)")
    text(s, IN(6.95), IN(3.95), IN(5.8), IN(1.2),
         ["**Fix.** A clean set of {A:clean} images in {A:groups} scan groups; every group is assigned to exactly one "
          "subset."], size=15, line=1.15)
    parts = [("Train", num("n.train"), ACCENT, WHITE), ("Validation", num("n.val"), MODEL["ResNet50"], WHITE),
             ("Test", num("n.test"), MODEL["ViT-B/16"], INK)]
    total = sum(p[1] for p in parts)
    x, bw, gap = LEFT, RIGHT - LEFT, IN(0.03)
    for name, v, fill, fg in parts:
        w = (bw - 2 * gap) * v / total
        seg = rect(s, x, IN(5.9), w, IN(0.5), fill)
        tf = seg.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        add_runs(tf.paragraphs[0], f"{name}  {int(v):,}", 14, fg, BODY_SB)
        x += w + gap
    text(s, LEFT, IN(6.47), IN(8), IN(0.3), ["Images per subset of the clean, group-aware split"], size=10,
         color=INK2)


def s05_preprocessing(d):
    s = d.slide("Preprocessing: same steps in training and in the app",
                "Every image goes through the same five deterministic steps: greyscale, head crop, padding to a "
                "square, resize to 224, ImageNet normalisation. Augmentation only during training. The app imports "
                "exactly the same functions, and a unit test checks pixel identity.")
    steps = [("Greyscale", "decode as one channel"), ("Head crop", "largest bright region, threshold 15, 3% margin"),
             ("Pad", "zero padding to a square"), ("Resize", "224 × 224 pixels"),
             ("Normalise", "three channels, ImageNet statistics")]
    bw, gap = IN(2.2), IN(0.24)
    for i, (name, sub) in enumerate(steps):
        x = LEFT + (bw + gap) * i
        panel(s, x, IN(1.7), bw, IN(1.15))
        numbered(s, x + IN(0.15), IN(1.85), i + 1)
        text(s, x + IN(0.55), IN(1.84), bw - IN(0.65), IN(0.35), [name], size=15, font=BODY_SB)
        text(s, x + IN(0.15), IN(2.25), bw - IN(0.3), IN(0.6), [sub], size=12, color=INK2, line=1.05)
        if i < len(steps) - 1:
            arrow(s, x + bw + IN(0.03), IN(2.27), x + bw + gap - IN(0.03), IN(2.27))
    figure(s, STAGE1 / "fig8_preprocessing.png", LEFT, IN(3.2), IN(6.3), IN(3.3),
           source="Original, crop, pad, resize and an augmented version, one row per class (Stage 1)")
    heading(s, IN(6.6), IN(3.2), IN(6.1), "Augmentation, training only")
    text(s, IN(6.6), IN(3.7), IN(6.1), IN(1.1),
         ["Horizontal flip, rotation ±15°, zoom 0.9–1.1, shift ±5%, contrast and brightness changes"], size=15,
         line=1.15)
    heading(s, IN(6.6), IN(4.75), IN(6.1), "One implementation")
    text(s, IN(6.6), IN(5.25), IN(6.1), IN(1.3),
         ["The application imports the same functions from `src/preprocess.py`. A unit test checks that training "
          "and application produce identical pixels."], size=15, line=1.15)


def s06_models(d):
    s = d.slide("Three architectures, one training recipe",
                "Three families: EfficientNet-B0, a small and efficient CNN; ResNet50, the classic residual CNN; and "
                "ViT-B/16, a vision transformer. All start from ImageNet weights, get a new four-class head and are "
                "fully fine-tuned. The small heat maps are their Grad-CAM maps on the same glioma test image.")
    a = d.a
    cols = [("EfficientNet-B0", "Compact convolutional network", "eff", "cmp1",
             "MBConv: depthwise convolution with squeeze-and-excitation", "SiLU (Swish); sigmoid gates in SE"),
            ("ResNet50", "Residual convolutional network", "res", "cmp2",
             "Bottleneck residual block, y = σ(F(x) + x)", "ReLU"),
            ("ViT-B/16", "Vision transformer", "vit", "cmp3",
             "196 patches of 16 × 16 pixels, 12 self-attention layers", "GELU in the MLP; softmax in attention")]
    cw, gap, y0 = IN(3.85), IN(0.2), IN(1.7)
    for i, (name, kind, key, tile, block, act) in enumerate(cols):
        x = LEFT + (cw + gap) * i
        rect(s, x, y0, cw, IN(4.25), WHITE, line=RULE)
        rect(s, x, y0, cw, IN(0.07), MODEL[name])
        text(s, x + IN(0.25), y0 + IN(0.22), cw - IN(0.5), IN(0.4), [name], size=20, font=HEAD)
        text(s, x + IN(0.25), y0 + IN(0.65), cw - IN(0.5), IN(0.3), [kind], size=13, color=INK2)
        figure(s, a[tile], x + IN(0.25), y0 + IN(1.1), IN(1.3), IN(1.3))
        mx, my = x + IN(1.75), y0 + IN(1.08)
        for label, val in (("Parameters", R(f"{key}.params") + " M"), ("Compute", R(f"{key}.gmacs") + " GMACs"),
                           ("CPU time", R(f"{key}.latcpu") + " ms")):
            text(s, mx, my, IN(0.9), IN(0.3), [label], size=11.5, color=INK2)
            text(s, mx + IN(0.88), my, IN(1.2), IN(0.3), [val], size=12.5, font=BODY_SB)
            my += IN(0.44)
        text(s, x + IN(0.25), y0 + IN(2.65), cw - IN(0.5), IN(1.5),
             [("Building block", dict(size=11.5, color=INK2, spacing=1)), (block, dict(spacing=8)),
              ("Activation", dict(size=11.5, color=INK2, spacing=1)), act], size=13.5, line=1.08)
    text(s, LEFT, IN(6.02), IN(11.9), IN(0.3),
         ["Heat maps: Grad-CAM of each model on the same glioma test image. CPU time: forward pass, batch 1."],
         size=10, color=INK2)
    panel(s, LEFT, IN(6.35), RIGHT - LEFT, IN(0.5))
    text(s, LEFT + IN(0.25), IN(6.35), RIGHT - LEFT - IN(0.5), IN(0.5),
         ["All three: ImageNet-1k weights, whole network fine-tuned, new four-class head followed by softmax"],
         size=14, anchor=MSO_ANCHOR.MIDDLE)


def s07_training(d):
    s = d.slide("Training setup, identical for all models",
                "All models get the same recipe. The loss is class-weighted cross-entropy, so every class counts "
                "equally, like macro-F1. AdamW, warm-up and cosine schedule, early stopping on validation macro-F1, "
                "three seeds. The test subset was used exactly once per run, enforced by the evaluation script.")
    panel(s, LEFT, IN(1.7), IN(5.75), IN(3.45))
    heading(s, LEFT + IN(0.3), IN(1.9), IN(5.2), "Loss: class-weighted cross-entropy")
    text(s, LEFT + IN(0.3), IN(2.5), IN(5.2), IN(1.3),
         ["*L* = − Σ_{i} *w*(*y*_{i}) log *p*_{i}(*y*_{i}) / Σ_{i} *w*(*y*_{i})", "*w*_{c} = *N* / (*K* · *n*_{c})"],
         size=21, font=MATH, spacing=12)
    text(s, LEFT + IN(0.3), IN(3.85), IN(5.2), IN(1.2),
         ["Each class contributes equally, as in macro-F1. Weights in the training subset: no tumor {A:w.notumor}, "
          "tumor classes {A:w.tumor.min}–{A:w.tumor.max}."], size=14, color=INK2, line=1.15)
    rows = [("Optimizer", "AdamW, learning rate 10^{−4} (ViT 5·10^{−5})"),
            ("Weight decay", "10^{−4} (ViT 0.05)"),
            ("Schedule", "2 warm-up epochs, then cosine decay over 30"),
            ("Early stopping", "validation macro-F1, patience 5"),
            ("Batch", "32, mixed precision"),
            ("Seeds", "42, 43, 44; results as mean ± sd"),
            ("Hardware", "{R:env.gpu}")]
    y = IN(1.7)
    for k, v in rows:
        hline(s, IN(6.95), RIGHT, y)
        text(s, IN(6.95), y + IN(0.1), IN(1.65), IN(0.35), [k], size=13.5, color=INK2)
        text(s, IN(8.65), y + IN(0.1), IN(4.1), IN(0.35), [v], size=14)
        y += IN(0.49)
    hline(s, IN(6.95), RIGHT, y)
    panel(s, LEFT, IN(5.55), RIGHT - LEFT, IN(0.95), fill=ACCENT_L, rule=ACCENT)
    text(s, LEFT + IN(0.35), IN(5.55), RIGHT - LEFT - IN(0.6), IN(0.95),
         ["**The test subset was evaluated once per run.** The evaluation script logs every test evaluation and "
          "refuses a second one; model selection used only the validation subset."], size=15,
         anchor=MSO_ANCHOR.MIDDLE, line=1.15)


def s08_results(d):
    s = d.slide("Accuracy is similar, cost is not",
                "ViT-B/16 has the best mean test macro-F1, EfficientNet-B0 is second, ResNet50 third. But the gaps "
                "are inside the 95 percent confidence intervals, and only {R:mc.nsig} of {R:mc.n} McNemar tests is "
                "significant. On a CPU EfficientNet-B0 is {R:ratio.vit.eff.cpu} times faster than ViT, so it is the "
                "model in the application.")
    heading(s, LEFT, IN(1.65), IN(6), "Test macro-F1, mean ± sd over three seeds", size=16)
    text(s, LEFT, IN(2.02), IN(6), IN(0.3), ["{R:n.test} test images of the clean split"], size=12, color=INK2)
    lo, hi = 0.93, 0.98
    ax0, ax1 = IN(2.55), IN(5.55)
    sx = lambda v: ax0 + (ax1 - ax0) * (v - lo) / (hi - lo)  # noqa: E731
    top, bottom = IN(2.45), IN(4.45)
    for k in range(6):
        v = lo + 0.01 * k
        vline(s, sx(v), top, bottom, color=C("E6EAEF"))
        text(s, sx(v) - IN(0.3), bottom + IN(0.05), IN(0.6), IN(0.25), [f"{v:.2f}"], size=10, color=INK2,
             align=PP_ALIGN.CENTER)
    models = [("ViT-B/16", "vit"), ("EfficientNet-B0", "eff"), ("ResNet50", "res")]
    for i, (name, key) in enumerate(models):
        yc = top + IN(0.35) + IN(0.65) * i
        m, sd = mean_sd(f"{key}.macro_f1")
        text(s, LEFT, yc - IN(0.16), IN(1.7), IN(0.32), [name], size=14,
             font=BODY_SB if name == "EfficientNet-B0" else BODY)
        hline(s, sx(m - sd), sx(m + sd), yc, color=INK2, width=1.5)
        for e in (m - sd, m + sd):
            vline(s, sx(e), yc - IN(0.07), yc + IN(0.07), color=INK2, width=1.5)
        rect(s, sx(m) - IN(0.09), yc - IN(0.09), IN(0.18), IN(0.18), MODEL[name], kind=MSO_SHAPE.OVAL)
        text(s, ax1 + IN(0.2), yc - IN(0.15), IN(1.3), IN(0.3), [R(f"{key}.macro_f1")], size=12.5)
    text(s, LEFT, IN(4.85), IN(6.2), IN(0.6),
         ["Differences lie inside the 95% confidence intervals; McNemar tests: {R:mc.nsig} of {R:mc.n} pairwise "
          "comparisons significant."], size=13, color=INK2, line=1.12)
    heading(s, IN(7.6), IN(1.65), IN(5.1), "Time per image on a CPU", size=16)
    text(s, IN(7.6), IN(2.02), IN(5.1), IN(0.3), ["batch 1, forward pass, float32"], size=12, color=INK2)
    bars = [("ViT-B/16", "vit"), ("ResNet50", "res"), ("EfficientNet-B0", "eff")]
    vmax = max(num(f"{k}.latcpu") for _, k in bars)
    b0, bwid = IN(9.35), IN(2.45)
    for i, (name, key) in enumerate(bars):
        y = IN(2.6) + IN(0.58) * i
        text(s, IN(7.6), y, IN(1.7), IN(0.36), [name], size=14, font=BODY_SB if name == "EfficientNet-B0" else BODY,
             anchor=MSO_ANCHOR.MIDDLE)
        w = bwid * num(f"{key}.latcpu") / vmax
        rect(s, b0, y + IN(0.05), w, IN(0.26), MODEL[name])
        text(s, b0 + w + IN(0.1), y, IN(1.0), IN(0.36), [R(f"{key}.latcpu") + " ms"], size=13,
             anchor=MSO_ANCHOR.MIDDLE)
    text(s, IN(7.6), IN(4.4), IN(5.15), IN(0.8),
         ["Parameters: {R:vit.params} M, {R:res.params} M and {R:eff.params} M; compute: {R:vit.gmacs}, "
          "{R:res.gmacs} and {R:eff.gmacs} GMACs per image (same order)."], size=13, color=INK2, line=1.12)
    panel(s, LEFT, IN(5.6), RIGHT - LEFT, IN(1.0), fill=ACCENT_L, rule=ACCENT)
    text(s, LEFT + IN(0.35), IN(5.6), RIGHT - LEFT - IN(0.6), IN(1.0),
         ["**Deployed model: EfficientNet-B0.** It is {R:ratio.vit.eff.cpu} times faster than ViT-B/16 on a CPU, "
          "needs {R:ratio.vit.eff.gmacs} times less compute and had the best validation macro-F1 ({R:eff.valf1})."],
         size=15, anchor=MSO_ANCHOR.MIDDLE, line=1.15)


def s09_errors(d):
    s = d.slide("Errors, and what a naive split would hide",
                "The most frequent error is glioma versus meningioma for all models, and many errors come from "
                "{R:n.test.testing.gli} glioma images of the official Testing folder. With a naive split, macro-F1 "
                "would change by only {R:rq3.diff.macro_f1} points, yet every leaked test image is classified "
                "correctly: the headline hides the leakage.")
    figure(s, FIG / "fig_confusion.png", LEFT, IN(1.65), IN(6.55), IN(2.7),
           source="Confusion matrices, test subset, summed over three seeds")
    text(s, LEFT, IN(4.6), IN(6.5), IN(1.9),
         ["Most frequent error for all three models: glioma and meningioma confused with each other "
          "({R:eff.glimenshare}%, {R:res.glimenshare}% and {R:vit.glimenshare}% of the errors of EfficientNet-B0, "
          "ResNet50 and ViT-B/16).",
          ("{R:n.test.testing.gli} glioma images from the official Testing folder account for many of these "
           "errors.", dict(color=INK2, size=14))], size=15, line=1.15, spacing=10)
    px = IN(7.75)
    panel(s, px, IN(1.65), RIGHT - px, IN(5.0))
    heading(s, px + IN(0.3), IN(1.85), IN(4.4), "Naive image-level split (RQ3)")
    text(s, px + IN(0.3), IN(2.35), IN(2.0), IN(0.7), ["{R:rq3.diff.macro_f1}"], size=34, font=HEAD)
    text(s, px + IN(0.3), IN(3.05), IN(2.1), IN(0.6), ["macro-F1 points compared with the clean split"], size=12,
         color=INK2, line=1.1)
    ok = int(num("rq3.group.n") - num("rq3.group.err"))
    text(s, px + IN(2.55), IN(2.35), IN(2.4), IN(0.7), [f"{ok} of {R('rq3.group.n')}"], size=34, font=HEAD,
         color=RED)
    text(s, px + IN(2.55), IN(3.05), IN(2.3), IN(0.6), ["leaked test images classified correctly"], size=12,
         color=INK2, line=1.1)
    hline(s, px + IN(0.3), RIGHT - IN(0.3), IN(3.85))
    text(s, px + IN(0.3), IN(4.05), RIGHT - px - IN(0.6), IN(1.4),
         ["In a naive split, copies of the same scan end up in training and in test. The model has already seen "
          "these test images, so it gets every one of them right."], size=14, line=1.15)
    text(s, px + IN(0.3), IN(5.55), RIGHT - px - IN(0.6), IN(0.9),
         ["**The headline score barely changes, so it hides the leakage.**"], size=15, line=1.15)


def s10_gradcam(d):
    s = d.slide("Grad-CAM: the CNNs look at the head",
                "Grad-CAM shows which regions increased the predicted class score. For the CNNs {R:gc.eff.head} and "
                "{R:gc.res.head} of the map lie inside the head and almost nothing on the border, for correct and "
                "wrong predictions: no shortcut. The ViT maps are at the level of a uniform map with both methods, so "
                "for the ViT the explanation is inconclusive.")
    figure(s, GC / "gradcam_compare.png", LEFT, IN(1.6), IN(3.0), IN(4.95),
           source="Input, EfficientNet-B0, ResNet50, ViT-B/16")
    x = IN(4.35)
    heading(s, x, IN(1.65), IN(8.4), "Share of the heat map inside the head", size=16)
    text(s, x, IN(2.02), IN(8.4), IN(0.3), ["mean over the {R:n.test} test images; a uniform map gives "
                                            "{R:gc.headarea}"], size=12, color=INK2)
    bars = [("EfficientNet-B0", "gc.eff.head", MODEL["EfficientNet-B0"]),
            ("ResNet50", "gc.res.head", MODEL["ResNet50"]),
            ("ViT-B/16", "gc.vit.head", MODEL["ViT-B/16"]),
            ("ViT-B/16, rollout", "gc.roll.head", C("C9D3DF"))]
    x0, bw = IN(6.35), IN(5.5)
    for i, (name, key, col) in enumerate(bars):
        y = IN(2.5) + IN(0.5) * i
        text(s, x, y, IN(1.95), IN(0.34), [name], size=13.5, anchor=MSO_ANCHOR.MIDDLE,
             font=BODY_SB if name == "EfficientNet-B0" else BODY)
        rect(s, x0, y + IN(0.06), bw, IN(0.24), PANEL)
        rect(s, x0, y + IN(0.06), bw * num(key), IN(0.24), col)
        text(s, x0 + bw + IN(0.1), y, IN(0.7), IN(0.34), [R(key)], size=13, anchor=MSO_ANCHOR.MIDDLE)
    ux = x0 + bw * num("gc.headarea")
    vline(s, ux, IN(2.42), IN(4.5), color=INK, width=1.25, dash=MSO_LINE.DASH)
    text(s, ux - IN(1.0), IN(4.52), IN(2.0), IN(0.3), ["uniform map"], size=11, color=INK, align=PP_ALIGN.CENTER)
    text(s, x, IN(4.95), IN(8.4), IN(0.5),
         ["Share in the 10% border frame: {R:gc.eff.border}, {R:gc.res.border}, {R:gc.vit.border} and "
          "{R:gc.roll.border} (same order; uniform map {R:gc.borderarea})."], size=12.5, color=INK2)
    rows = [("CNNs", "Maps lie on the head for correct and wrong predictions: no shortcut found."),
            ("ViT-B/16", "Maps at the level of a uniform map with both methods: inconclusive."),
            ("Checks", "Maps change with the target class and with random weights (backup B2).")]
    y = IN(5.45)
    for k, v in rows:
        hline(s, x, RIGHT, y)
        text(s, x, y + IN(0.08), IN(1.3), IN(0.3), [k], size=13.5, font=BODY_SB)
        text(s, x + IN(1.35), y + IN(0.08), IN(7.0), IN(0.3), [v], size=13.5)
        y += IN(0.43)
    hline(s, x, RIGHT, y)


def s11_app(d):
    s = d.slide("From trained model to application",
                "The application is built with Gradio. Upload an image; it is preprocessed with the training code, "
                "the selected model predicts, softmax gives four probabilities and Grad-CAM shows the evidence. "
                "Checkpoints come from the GitHub release with a checksum check. On a CPU one image takes about "
                "{R:app.eff.ms} ms with EfficientNet-B0.")
    steps = ["Upload a slice (JPEG, PNG, BMP or TIFF)", "Preprocess with the training code (`src/`)",
             "Run the selected model", "Softmax: four class probabilities", "Grad-CAM for the predicted class",
             "Show the result in the Gradio interface"]
    y = IN(1.7)
    for i, t in enumerate(steps):
        numbered(s, LEFT, y + IN(0.07), i + 1)
        text(s, LEFT + IN(0.45), y + IN(0.05), IN(5.3), IN(0.4), [t], size=15)
        if i < len(steps) - 1:
            vline(s, LEFT + IN(0.15), y + IN(0.4), y + IN(0.6), color=RULE, width=1.25)
        y += IN(0.6)
    text(s, LEFT, IN(5.45), IN(5.6), IN(1.3),
         ["{R:app.eff.ms} ms per image on a CPU with EfficientNet-B0, including preprocessing and Grad-CAM",
          "Checkpoints downloaded from the GitHub release and verified with SHA-256",
          "Research demo, not a medical device"], size=13, color=INK2, bullet="•", spacing=4, line=1.08)
    figure(s, FIG / "app_screenshot.png", IN(6.85), IN(1.6), RIGHT - IN(6.85), IN(5.0), align="center",
           source="The application after a prediction (app/app.py, CPU)")


def s12_demo(d):
    s = d.slide("Live demonstration",
                "Now the live demo: start the app, choose an example image, read the result and the Grad-CAM map, "
                "switch to ViT, try an invalid file, and finally show the code where the checkpoint is loaded.")
    steps = ["Start the application with `run_app.bat` (or `python app/app.py`); it opens 127.0.0.1:7860",
             "Choose the example gg (194).jpg; it is analysed with EfficientNet-B0",
             "Read the class, the probabilities and the Grad-CAM map; switch to ViT-B/16",
             "Upload a file that is not an image: the application reports the error and keeps running",
             "Show `app/predictor.py`: checkpoint loading, preprocessing, softmax, Grad-CAM"]
    y = IN(1.75)
    for i, t in enumerate(steps):
        hline(s, LEFT, IN(8.3), y)
        text(s, LEFT, y + IN(0.18), IN(0.5), IN(0.5), [str(i + 1)], size=22, font=HEAD, color=ACCENT)
        text(s, LEFT + IN(0.55), y + IN(0.2), IN(6.95), IN(0.7), [t], size=15, line=1.12)
        y += IN(0.9)
    hline(s, LEFT, IN(8.3), y)
    panel(s, IN(8.85), IN(1.75), RIGHT - IN(8.85), IN(2.4))
    heading(s, IN(9.15), IN(1.95), IN(3.35), "If something fails")
    text(s, IN(9.15), IN(2.45), IN(3.35), IN(1.3),
         ["The application runs offline: the checkpoints are already on this laptop.",
          "Backup slide B1 shows two correct and two wrong predictions with Grad-CAM."], size=14, line=1.12,
         spacing=8)


def s13_github(d):
    s = d.slide("Reproducibility: everything is on GitHub",
                "Everything is public on GitHub: code, configs, tests, results and documents. Three commands are "
                "enough to run the app on any CPU. Checkpoints are in a GitHub release, and every number in my "
                "documents is generated by a script, nothing typed by hand.")
    rect(s, LEFT, IN(1.7), IN(6.2), IN(1.9), PANEL, line=RULE)
    text(s, LEFT + IN(0.25), IN(1.82), IN(5.8), IN(0.3), ["Run the application on any computer"], size=12,
         color=INK2)
    text(s, LEFT + IN(0.25), IN(2.25), IN(5.8), IN(1.3),
         ["pip install -r requirements.txt", "python scripts/download_checkpoints.py", "python app/app.py"],
         size=14.5, font=MONO, spacing=6)
    folders = [("app/", "Gradio application and prediction core"), ("src/", "preprocessing, models, training, "
               "evaluation, Grad-CAM"), ("scripts/", "aggregation, figures, documents"), ("configs/", "one YAML "
               "file per model"), ("tests/", "unit and application tests"), ("results/", "tables, figures, "
               "generated numbers"), ("docs/", "reports, paper, presentations")]
    y = IN(3.85)
    for f, what in folders:
        text(s, LEFT, y, IN(1.2), IN(0.32), [f], size=13, font=MONO)
        text(s, LEFT + IN(1.25), y, IN(4.9), IN(0.32), [what], size=13, color=INK2)
        y += IN(0.39)
    figure(s, d.a["qr"], IN(7.6), IN(1.7), IN(2.0), IN(2.0))
    text(s, IN(9.85), IN(1.8), IN(2.9), IN(1.2), ["Repository", ("github.com/BoburJm/", dict(
        size=16, color=ACCENT, font=BODY_SB, spacing=0)), ("brain-tumor-mri", dict(size=16, color=ACCENT,
                                                                                   font=BODY_SB))],
         size=12, color=INK2, spacing=2)
    text(s, IN(7.6), IN(4.15), IN(5.15), IN(2.5),
         ["Public repository with code, configurations, tests, results and documents",
          "Checkpoints in the release `checkpoints-v1`, verified with SHA-256",
          "No images, checkpoints or secrets in git", "Every number in the documents generated by "
          "`scripts/aggregate.py`"], size=14, bullet="•", spacing=8, line=1.1)


def s14_conclusions(d):
    s = d.slide("Conclusions",
                "To sum up: the dataset is heavily duplicated; on a clean split the three models are within "
                "{R:diff.vit.res.f1} macro-F1 while compute differs a lot; a naive split hides leakage in the "
                "headline score; and the CNNs look at the head, not at borders. Hypothesis H2a is not supported, H2b "
                "and H2c are, H3 partly.")
    head_y = IN(1.65)
    for x, t in ((LEFT, "Question"), (IN(3.2), "Finding"), (IN(10.2), "Verdict")):
        text(s, x, head_y, IN(2), IN(0.3), [t], size=12, color=INK2)
    rows = [("RQ1", "Duplicates and leakage",
             "{A:dup.share}% of the files are redundant copies; {A:leak.share}% of the official test images are in "
             "training. Clean group-aware split of {A:clean} images.", [("Leakage found", RED)]),
            ("RQ2", "Model comparison",
             "Test macro-F1: ViT-B/16 {R:vit.macro_f1}, EfficientNet-B0 {R:eff.macro_f1}, ResNet50 {R:res.macro_f1}. "
             "Gaps inside the 95% CIs; compute differs {R:ratio.vit.eff.gmacs} times.",
             [("H2a not supported", RED), ("H2b, H2c supported", GREEN)]),
            ("RQ3", "Naive split",
             "All leaked test images are classified correctly, yet the headline macro-F1 changes by only "
             "{R:rq3.diff.macro_f1} points.", [("H3 partly supported", AMBER)]),
            ("RQ4", "Shortcuts",
             "CNN maps lie on the head ({R:gc.eff.head} and {R:gc.res.head}; uniform map {R:gc.headarea}); ViT maps "
             "are inconclusive.", [("No shortcut found (CNNs)", GREEN)])]
    y = IN(2.0)
    for tag, what, finding, verdicts in rows:
        hline(s, LEFT, RIGHT, y)
        text(s, LEFT, y + IN(0.15), IN(2.3), IN(0.8), [(tag, dict(size=18, font=HEAD, color=ACCENT, spacing=0)),
                                                       (what, dict(size=12.5, color=INK2))], size=12.5)
        text(s, IN(3.2), y + IN(0.15), IN(6.7), IN(0.85), [finding], size=14.5, line=1.12)
        vy = y + IN(0.17)
        for v, col in verdicts:
            rect(s, IN(10.2), vy + IN(0.06), IN(0.12), IN(0.12), col)
            text(s, IN(10.42), vy, IN(2.35), IN(0.3), [v], size=13, font=BODY_SB, color=col)
            vy += IN(0.34)
        y += IN(1.0)
    hline(s, LEFT, RIGHT, y)
    text(s, LEFT, IN(6.3), IN(11.9), IN(0.4),
         ["Delivered: final report, IEEE-format paper, tested Gradio application and a public, reproducible "
          "repository."], size=14, color=INK2)


def s15_end(d):
    s = d.slide("Limitations and next steps",
                "Limitations: no patient IDs, a small test subset, one dataset of 2-D slices, coarse Grad-CAM, and the "
                "app is a research demo. Next steps: an interventional shortcut test, expert review of the Testing "
                "gliomas, an external test set. Thank you, I am happy to take questions.")
    heading(s, LEFT, IN(1.7), IN(5.6), "Limitations", size=18)
    text(s, LEFT, IN(2.25), IN(5.7), IN(3.0),
         ["No patient IDs, so results are an upper bound for patient-level performance",
          "Small test subset: about 4 images per macro-F1 point", "One dataset of 2-D slices; labels not checked by "
          "experts", "Grad-CAM is coarse, no tumor masks; ViT maps not interpretable",
          "Research demo, not a medical device"], size=15, bullet="•", spacing=7, line=1.1)
    heading(s, IN(6.95), IN(1.7), IN(5.8), "Next steps", size=18)
    text(s, IN(6.95), IN(2.25), IN(5.8), IN(3.0),
         ["Interventional shortcut test: change background and padding", "Expert review of the Testing-folder "
          "gliomas", "External test set with patient IDs", "Calibration and an out-of-distribution check in the "
          "application"], size=15, bullet="•", spacing=7, line=1.1)
    hline(s, LEFT, RIGHT, IN(5.5))
    text(s, LEFT, IN(5.75), IN(8), IN(0.7), ["Thank you. Questions are welcome."], size=28, font=HEAD)
    text(s, IN(8.75), IN(5.88), IN(4.0), IN(0.5), ["github.com/BoburJm/brain-tumor-mri"], size=14, color=ACCENT,
         font=BODY_SB, align=PP_ALIGN.RIGHT)


def b1_cases(d):
    s = d.slide("Backup: two correct and two wrong predictions",
                "Case 1: meningioma, the map is on the mass. Case 2: pituitary, a broad map above the skull base. "
                "Case 3: meningioma predicted as no tumor, a CT-like image with a small frontal lesion that is missed. "
                "Case 4: glioma predicted as meningioma, the map is on a well-delimited mass from the Testing folder.",
                lead="EfficientNet-B0 on test images; left the input, right the Grad-CAM map of the predicted class",
                backup=True)
    a = d.a
    items = [("case0", "case1", "Correct: meningioma", "The map lies on the mass.", GREEN),
             ("case2", "case3", "Correct: pituitary tumor", "Broad map above the skull base.", GREEN),
             ("case4", "case5", "Wrong: meningioma predicted as no tumor",
              "CT-like image; the small frontal lesion is missed.", RED),
             ("case6", "case7", "Wrong: glioma predicted as meningioma",
              "The map lies on a well-delimited mass (official Testing folder).", RED)]
    for i, (img, cam, head, why, col) in enumerate(items):
        x = LEFT + IN(6.1) * (i % 2)
        y = IN(1.8) + IN(2.55) * (i // 2)
        figure(s, a[img], x, y, IN(1.85), IN(1.85))
        figure(s, a[cam], x + IN(1.95), y, IN(1.85), IN(1.85))
        text(s, x + IN(4.0), y + IN(0.05), IN(1.95), IN(2.0), [(head, dict(font=BODY_SB, color=col, spacing=6)),
                                                              (why, dict(color=INK2))], size=13, line=1.1)


def b2_sanity(d):
    s = d.slide("Backup: sanity checks of the heat maps",
                "Sanity checks: maps for the predicted and the second class differ, maps of a randomly initialised "
                "network differ from the trained ones, and repeated runs are identical. On the right: ViT Grad-CAM "
                "versus attention rollout; both spread over the background.", backup=True)
    figure(s, GC / "gradcam_sanity.png", LEFT, IN(1.6), IN(5.9), IN(4.9),
           source="Predicted class, second class and random weights, per model")
    figure(s, GC / "gradcam_vit_rollout.png", IN(7.0), IN(1.6), IN(2.3), IN(4.9),
           source="ViT-B/16: Grad-CAM and rollout")
    x = IN(9.75)
    heading(s, x, IN(1.65), IN(3.0), "Correlation between maps")
    rows = [("Predicted vs second class", "{R:gc.eff.corr2}, {R:gc.res.corr2}, {R:gc.vit.corr2}"),
            ("Random vs trained weights", "{R:gc.eff.corrrnd}, {R:gc.res.corrrnd}, {R:gc.vit.corrrnd}")]
    y = IN(2.2)
    for k, v in rows:
        hline(s, x, RIGHT, y)
        text(s, x, y + IN(0.1), IN(3.0), IN(0.8), [(k, dict(color=INK2, size=12.5, spacing=2)), f"r = {v}"],
             size=14)
        y += IN(0.85)
    hline(s, x, RIGHT, y)
    text(s, x, y + IN(0.2), IN(3.0), IN(2.0),
         ["Order: EfficientNet-B0, ResNet50, ViT-B/16. Low correlations show that the maps depend on the class and "
          "on the trained weights, as a valid explanation should."], size=12.5, color=INK2, line=1.12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true", help="export slides3.pdf with Microsoft PowerPoint")
    ap.add_argument("--out", type=Path, default=OUT, help="output .pptx (default docs/03_stage3/slides3.pptx)")
    args = ap.parse_args()
    d = Deck()
    for f in (s01_title, s02_problem, s03_related, s04_dataset, s05_preprocessing, s06_models, s07_training,
              s08_results, s09_errors, s10_gradcam, s11_app, s12_demo, s13_github, s14_conclusions, s15_end,
              b1_cases, b2_sanity):
        f(d)
    d.save(args.out)
    print("written", args.out, "slides:", d.n)
    if missing():
        print("WARNING: missing number keys:", missing())
    if args.pdf:
        print("PDF:", export_pdf(args.out))


if __name__ == "__main__":
    main()
