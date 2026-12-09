"""Build the final presentation (PowerPoint, 16:9): 15 slides + 2 backup slides, with speaker notes.

Style: notebook-paper background, bright section colours, sticky notes, polaroid photos with tape,
handwritten annotations and arrows. Every number comes from generated files via scripts/docgen.py;
figures from results/figures and docs/01_stage1/figures (single MRI tiles are cut out of the Grad-CAM figures).

Usage:
  python scripts/build_slides_pptx.py          # -> docs/03_stage3/slides3.pptx
  python scripts/build_slides_pptx.py --pdf    # also slides3.pdf (needs Microsoft PowerPoint)
"""
import argparse
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import qrcode
from PIL import Image, ImageDraw, ImageFilter
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docgen import AUTHOR, DOC3, FIG, GC, GROUP, ROOT, A, R, docdate, export_pdf, missing  # noqa: E402

OUT = DOC3 / "slides3.pptx"
STAGE1 = ROOT / "docs/01_stage1/figures"
REPO = "https://github.com/BoburJm/brain-tumor-mri"
TMP = Path(tempfile.mkdtemp(prefix="slides_"))

# ---- palette -------------------------------------------------------------------------------------
def C(h):
    return RGBColor.from_string(h)


INK, INK2, WHITE = C("1F2937"), C("4B5563"), C("FFFFFF")
PEN, RED = C("1D4ED8"), C("E11D48")                       # blue pen, red pen
STICKY = {"yellow": C("FFE066"), "pink": C("FFC2D1"), "blue": C("BDE0FE"), "green": C("C7F9CC"),
          "orange": C("FFD6A5"), "purple": C("E0C3FC")}
HILITE = C("FFE45C")
SECTION = {"Intro": C("EC4899"), "Data": C("F59E0B"), "Method": C("6366F1"), "Results": C("F97316"),
           "Grad-CAM": C("10B981"), "App": C("8B5CF6"), "Wrap-up": C("EF4444")}
MODEL = {"EfficientNet-B0": C("14B8A6"), "ResNet50": C("6366F1"), "ViT-B/16": C("EC4899")}
CLASSES = [("Glioma", "2A78D6"), ("Meningioma", "EB6834"), ("Pituitary", "1BAF7A"), ("No tumor", "EDA100")]
TITLE, BODY, BODY_SB, HAND, EMOJI, MONO, MATH = ("Segoe UI Black", "Segoe UI", "Segoe UI Semibold", "Segoe Print",
                                                 "Segoe UI Emoji", "Consolas", "Cambria Math")
W, H = Inches(13.333), Inches(7.5)
N_MAIN = 15
IN = Inches


def num(key):
    """First number in a generated value, e.g. '0.958 ± 0.006' -> 0.958, '1,973' -> 1973."""
    return float(re.search(r"-?[\d,]*\.?\d+", R(key)).group(0).replace(",", ""))


# ---- inline markup: {R:key} {A:key} **bold** *italic* `code` ^{sup} _{sub}; emoji get the emoji font ---
TOKEN = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+`|\^\{[^}]*\}|_\{[^}]*\})")
EMO = re.compile("([\U0001F300-\U0001FAFF☀-➿⭐⏱⌛️‍]+)")


def expand(text):
    text = re.sub(r"\{R:([^}]+)\}", lambda m: R(m.group(1)), text)
    return re.sub(r"\{A:([^}]+)\}", lambda m: A(m.group(1)), text)


def add_runs(par, text, size, color=INK, font=BODY, bold=False):
    for part in TOKEN.split(expand(text)):
        if not part:
            continue
        style = {}
        if part.startswith("**"):
            part, style = part[2:-2], {"bold": True}
        elif part.startswith("*"):
            part, style = part[1:-1], {"italic": True}
        elif part.startswith("`"):
            part, style = part[1:-1], {"font": MONO}
        elif part.startswith("^{"):
            part, style = part[2:-1], {"baseline": "30000"}
        elif part.startswith("_{"):
            part, style = part[2:-1], {"baseline": "-25000"}
        for piece in EMO.split(part):
            if not piece:
                continue
            r = par.add_run()
            r.text = piece
            f = r.font
            f.size, f.color.rgb = Pt(size), color
            f.name = EMOJI if EMO.fullmatch(piece) else style.get("font", font)
            if style.get("bold") and f.name == BODY:
                f.name = BODY_SB
            elif style.get("bold") or bold:
                f.bold = True
            if style.get("italic"):
                f.italic = True
            if "baseline" in style:
                r._r.get_or_add_rPr().set("baseline", style["baseline"])


# ---- primitives ------------------------------------------------------------------------------------
def _alpha(shape, alpha):
    for clr in shape._element.spPr.iter(qn("a:srgbClr")):
        clr.append(clr.makeelement(qn("a:alpha"), {"val": str(int(alpha * 100000))}))
        break


def _shadow(shape, blur=6, dist=3, alpha=0.28):
    spPr = shape._element.spPr
    eff = spPr.makeelement(qn("a:effectLst"), {})
    sh = eff.makeelement(qn("a:outerShdw"), {"blurRad": str(int(Pt(blur))), "dist": str(int(Pt(dist))),
                                             "dir": "5400000", "algn": "t", "rotWithShape": "0"})
    clr = sh.makeelement(qn("a:srgbClr"), {"val": "000000"})
    clr.append(clr.makeelement(qn("a:alpha"), {"val": str(int(alpha * 100000))}))
    sh.append(clr)
    eff.append(sh)
    spPr.append(eff)


def rect(s, x, y, w, h, fill=None, kind=MSO_SHAPE.RECTANGLE, rot=0, alpha=None, line=None, lw=1.0, shadow=False,
         radius=None, dash=None):
    sh = s.shapes.add_shape(kind, int(x), int(y), int(w), int(h))
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
        if alpha is not None:
            _alpha(sh, alpha)
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(lw)
        if dash:
            sh.line.dash_style = dash
    if radius is not None:
        sh.adjustments[0] = radius
    sh.rotation = rot
    if shadow:
        _shadow(sh)
    return sh


def text(s, x, y, w, h, paras, size=16, color=INK, font=BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         rot=0, spacing=4, line=1.05, bullets=None, bold=False):
    """paras: strings or (string, dict(size, color, font, align, bullet)). bullets: None or a glyph like '•'."""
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
        glyph = o.get("bullet", bullets)
        if glyph:
            sz = o.get("size", size)
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(int(Pt(sz) * 1.3)))
            pPr.set("indent", str(-int(Pt(sz) * 1.3)))
            add_runs(p, glyph + " ", sz, o.get("gcolor", o.get("color", color)), o.get("gfont", font))
        add_runs(p, t, o.get("size", size), o.get("color", color), o.get("font", font), o.get("bold", bold))
    tb.rotation = rot
    return tb


def hand(s, x, y, w, h, t, size=15, color=PEN, rot=0, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    return text(s, x, y, w, h, [t], size=size, color=color, font=HAND, rot=rot, align=align, anchor=anchor, line=0.95)


def sticky(s, x, y, w, h, t, color="yellow", rot=-2, size=15, font=HAND, tcolor=INK, align=PP_ALIGN.LEFT):
    note = rect(s, x, y, w, h, STICKY[color], rot=rot, shadow=True)
    tf = note.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = IN(0.18)
    tf.margin_top = tf.margin_bottom = IN(0.12)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(t if isinstance(t, list) else [t]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(3)
        p.line_spacing = 0.95
        add_runs(p, line, size, tcolor, font)
    return note


def tape(s, cx, cy, w=IN(1.0), rot=-8):
    return rect(s, cx - w / 2, cy - IN(0.14), w, IN(0.28), C("F1E3C4"), rot=rot, alpha=0.78)


def polaroid(s, img, x, y, w, h, rot=0, pad=IN(0.1), caption=None, tape_rot=-6, tapes=1, ccolor=INK):
    """Image in a white frame with a shadow, optional handwritten caption below and tape on top."""
    iw, ih = Image.open(img).size
    sc = min((w - 2 * pad) / iw, (h - 2 * pad) / ih)
    pw, ph = int(iw * sc), int(ih * sc)
    fx, fy = x + (w - pw - 2 * pad) / 2, y + (h - ph - 2 * pad) / 2
    rect(s, fx, fy, pw + 2 * pad, ph + 2 * pad, WHITE, rot=rot, shadow=True, line=C("E5E7EB"), lw=0.5)
    pic = s.shapes.add_picture(str(img), int(fx + pad), int(fy + pad), pw, ph)
    pic.rotation = rot
    if tapes:
        tape(s, fx + (pw + 2 * pad) / 2, fy + IN(0.02), rot=tape_rot)
    if tapes > 1:
        tape(s, fx + pw + 2 * pad - IN(0.2), fy + ph + 2 * pad - IN(0.05), w=IN(0.8), rot=38)
    if caption:
        hand(s, fx, fy + ph + 2 * pad + IN(0.04), pw + 2 * pad, IN(0.45), caption, size=13, color=ccolor,
             align=PP_ALIGN.CENTER, rot=rot)
    return fx, fy, pw + 2 * pad, ph + 2 * pad


def freeform(s, pts, color, width=2.25, arrow=False, fill=None):
    b = s.shapes.build_freeform(int(pts[0][0]), int(pts[0][1]), scale=1.0)
    b.add_line_segments([(int(a), int(c)) for a, c in pts[1:]], close=False)
    sh = b.convert_to_shape()
    if fill is None:
        sh.fill.background()
    sh.line.color.rgb = color
    sh.line.width = Pt(width)
    ln = sh.line._get_or_add_ln()
    ln.set("cap", "rnd")
    if arrow:
        ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return sh


def hand_arrow(s, x1, y1, x2, y2, color=PEN, bend=0.25, width=2.25):
    """Curved arrow (quadratic Bézier) from (x1, y1) to (x2, y2)."""
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    dx, dy = x2 - x1, y2 - y1
    cx, cy = mx - dy * bend, my + dx * bend
    pts = [((1 - t) ** 2 * x1 + 2 * (1 - t) * t * cx + t * t * x2, (1 - t) ** 2 * y1 + 2 * (1 - t) * t * cy + t * t * y2)
           for t in [i / 24 for i in range(25)]]
    return freeform(s, pts, color, width, arrow=True)


def squiggle(s, x, y, w, color, amp=IN(0.045), waves=None, width=3.0):
    waves = waves or max(3, int(w / IN(0.55)))
    pts = [(x + w * i / 120, y + amp * math.sin(2 * math.pi * waves * i / 120)) for i in range(121)]
    return freeform(s, pts, color, width)


def scribble_circle(s, x, y, w, h, color=RED, width=2.5, turns=1.15, rot=-4):
    """Hand-drawn ellipse: a bit more than one turn with a drifting radius."""
    cx, cy = x + w / 2, y + h / 2
    pts = []
    for i in range(0, 121):
        t = 2 * math.pi * turns * i / 120 + math.radians(rot * 10)
        k = 1 + 0.06 * math.sin(3 * t) + 0.04 * i / 120
        pts.append((cx + w / 2 * k * math.cos(t), cy + h / 2 * k * math.sin(t)))
    return freeform(s, pts, color, width)


def pill(s, x, y, t, fill, color=WHITE, size=12, h=IN(0.36), w=None, rot=0):
    w = w or IN(0.22 + 0.105 * len(t) * size / 12)
    p = rect(s, x, y, w, h, fill, kind=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5, rot=rot)
    tf = p.text_frame
    tf.margin_left = tf.margin_right = IN(0.08)
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.word_wrap = False
    q = tf.paragraphs[0]
    q.alignment = PP_ALIGN.CENTER
    add_runs(q, t, size, color, BODY_SB)
    return p


def stamp(s, x, y, w, h, t, color, rot=-8, size=16):
    st = rect(s, x, y, w, h, None, kind=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.15, rot=rot, line=color, lw=2.75)
    tf = st.text_frame
    tf.margin_left = tf.margin_right = IN(0.05)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.word_wrap = True
    q = tf.paragraphs[0]
    q.alignment = PP_ALIGN.CENTER
    add_runs(q, t, size, color, TITLE)
    return st


def star(s, x, y, size, color, rot=0):
    return rect(s, x, y, size, size, color, kind=MSO_SHAPE.STAR_5_POINT, rot=rot)


def circle_num(s, x, y, d, n, fill, size=18):
    c = rect(s, x, y, d, d, fill, kind=MSO_SHAPE.OVAL)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    q = tf.paragraphs[0]
    q.alignment = PP_ALIGN.CENTER
    add_runs(q, str(n), size, WHITE, TITLE)
    return c


def connector(s, x1, y1, x2, y2, color, width=1.5, dash=None):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, int(x1), int(y1), int(x2), int(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if dash:
        c.line.dash_style = dash
    return c


# ---- assets ----------------------------------------------------------------------------------------
def make_assets():
    a = {}
    w, h = 1600, 900

    def paper(path, blobs=False):
        im = Image.new("RGB", (w, h), (255, 251, 240))
        d = ImageDraw.Draw(im)
        for gx in range(0, w, 32):
            d.line([(gx, 0), (gx, h)], fill=(228, 237, 247), width=1)
        for gy in range(0, h, 32):
            d.line([(0, gy), (w, gy)], fill=(228, 237, 247), width=1)
        d.line([(86, 0), (86, h)], fill=(247, 196, 196), width=2)  # notebook margin
        if blobs:
            layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ld = ImageDraw.Draw(layer)
            for (cx, cy, r, col) in [(1480, 110, 260, (236, 72, 153, 70)), (1560, 760, 300, (245, 158, 11, 70)),
                                     (1180, 860, 180, (16, 185, 129, 60)), (40, 880, 200, (99, 102, 241, 55)),
                                     (1300, 330, 120, (139, 92, 246, 50))]:
                ld.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
            layer = layer.filter(ImageFilter.GaussianBlur(28))
            im = Image.alpha_composite(im.convert("RGBA"), layer).convert("RGB")
        im.save(path)
        return path

    a["bg"] = paper(TMP / "paper.png")
    a["bg_title"] = paper(TMP / "paper_title.png", blobs=True)

    def tiles(path):
        im = np.asarray(Image.open(path).convert("RGB")).astype(int)
        lab, _ = ndimage.label(np.abs(im - 255).sum(2) > 60)
        boxes = []
        for sl in ndimage.find_objects(lab):
            hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if hh > 150 and ww > 150 and abs(hh - ww) < 6:
                boxes.append((sl[0].start, sl[1].start, ww, hh))
        rows = sorted(boxes)
        return [(x0, y0, ww, hh) for (y0, x0, ww, hh) in sorted(rows, key=lambda b: (round(b[0] / 50), b[1]))]

    src = Image.open(GC / "defense_cases.png").convert("RGB")
    for i, (x0, y0, ww, hh) in enumerate(tiles(GC / "defense_cases.png")):
        a[f"case{i}"] = TMP / f"case{i}.png"
        src.crop((x0, y0, x0 + ww, y0 + hh)).save(a[f"case{i}"])
    src = Image.open(GC / "gradcam_compare.png").convert("RGB")
    for i, (x0, y0, ww, hh) in enumerate(tiles(GC / "gradcam_compare.png")):
        a[f"cmp{i}"] = TMP / f"cmp{i}.png"
        src.crop((x0, y0, x0 + ww, y0 + hh)).save(a[f"cmp{i}"])
    qr = qrcode.QRCode(border=1, box_size=12)
    qr.add_data(REPO)
    qr.make(fit=True)
    a["qr"] = TMP / "qr.png"
    qr.make_image(fill_color="#1F2937", back_color="white").save(a["qr"])
    return a


# ---- deck frame ------------------------------------------------------------------------------------
SECTIONS = list(SECTION)


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = W, H
        self.blank = self.prs.slide_layouts[6]
        self.n = 0
        self.a = make_assets()

    def _base(self, bg):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        s.shapes.add_picture(str(self.a[bg]), 0, 0, W, H)
        trans = s._element.makeelement(qn("p:transition"), {"spd": "med"})
        trans.append(trans.makeelement(qn("p:fade"), {}))
        s._element.append(trans)
        return s

    def slide(self, section, kicker, title, notes, backup=False, title_size=30):
        s = self._base("bg")
        col = SECTION[section]
        pill(s, IN(0.55), IN(0.32), kicker, col, size=12)
        # where are we? little progress trail at the top right
        x = W - IN(0.5) - IN(0.82) * len(SECTIONS)
        for i, name in enumerate(SECTIONS):
            here = name == section
            dot = rect(s, x + IN(0.82) * i + IN(0.33), IN(0.3), IN(0.15), IN(0.15),
                       SECTION[name] if here else C("D1D5DB"), kind=MSO_SHAPE.OVAL)
            dot.rotation = 0
            text(s, x + IN(0.82) * i, IN(0.47), IN(0.82), IN(0.25), [name], size=9,
                 color=SECTION[name] if here else C("9CA3AF"), font=BODY_SB if here else BODY, align=PP_ALIGN.CENTER)
        text(s, IN(0.55), IN(0.78), IN(12.2), IN(0.8), [title], size=title_size, font=TITLE, color=INK)
        est = min(IN(11.5), IN(len(expand(title)) * title_size * 0.62 / 72))
        squiggle(s, IN(0.58), IN(0.78) + IN(title_size / 72 * 1.38), est, col)
        # footer
        hand(s, IN(0.55), IN(7.0), IN(6), IN(0.35), f"{AUTHOR.split()[0]} J. · brain tumor MRI · TUIT 2026", size=11,
             color=INK2)
        label = f"B{self.n - N_MAIN}" if backup else str(self.n)
        c = rect(s, W - IN(1.05), IN(6.88), IN(0.5), IN(0.5), col, kind=MSO_SHAPE.OVAL)
        tf = c.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        add_runs(tf.paragraphs[0], label, 13, WHITE, TITLE)
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        s.notes_slide.notes_text_frame.text = expand(notes)
        return s

    def save(self):
        cp = self.prs.core_properties
        cp.title, cp.author = "Brain Tumor Classification Using MRI - final presentation", AUTHOR
        self.prs.save(str(OUT))


# ---- slides ----------------------------------------------------------------------------------------
def s01_title(d):
    s = d._base("bg_title")
    a = d.a
    pill(s, IN(0.7), IN(0.55), "TUIT · Final project · Stage 3 🎓", SECTION["Intro"], size=13)
    text(s, IN(0.7), IN(1.15), IN(7.6), IN(2.6), ["Brain Tumor", "Classification"], size=54, font=TITLE, line=0.92,
         spacing=0)
    rect(s, IN(0.62), IN(3.35), IN(4.6), IN(0.55), HILITE, rot=-1.5, alpha=0.75)
    text(s, IN(0.7), IN(2.95), IN(7.0), IN(1.0), ["Using MRI 🧠"], size=54, font=TITLE)
    text(s, IN(0.72), IN(4.15), IN(6.9), IN(1.0),
         ["A leakage-controlled comparison of ResNet50, EfficientNet-B0 and ViT-B/16 — with Grad-CAM and a "
          "working app"], size=18, color=INK2)
    x = IN(0.72)
    for i, (name, col) in enumerate(CLASSES):  # the four classes, always labelled
        p = pill(s, x, IN(5.2), name, C(col), size=13, rot=(-3, 2, -2, 3)[i])
        x += p.width + IN(0.15)
    text(s, IN(0.72), IN(6.25), IN(8), IN(0.4), [f"**{AUTHOR}**  ·  {GROUP}  ·  {docdate()}"], size=17)
    hand(s, IN(0.72), IN(6.7), IN(6), IN(0.4), "trained on my laptop's {R:env.gpu} 🖥️", size=13, color=INK2)
    # two polaroids: an MRI slice and what the model looked at
    polaroid(s, a["case0"], IN(8.05), IN(0.95), IN(2.55), IN(2.55), rot=-5, caption="a meningioma slice",
             tape_rot=-12)
    polaroid(s, a["case1"], IN(10.25), IN(2.45), IN(2.55), IN(2.55), rot=4, caption="…and where the model looked 👀",
             tape_rot=8)
    hand_arrow(s, IN(9.6), IN(4.15), IN(10.35), IN(4.45), color=RED, bend=-0.35)
    sticky(s, IN(8.3), IN(5.55), IN(3.3), IN(1.05), ["Spoiler: the CNNs really", "look at the tumor ✓"],
           color="green", rot=-3, size=14)
    for (sx, sy, sz, col, r) in [(7.7, 0.5, 0.28, "F59E0B", 10), (12.6, 1.1, 0.22, "EC4899", -8),
                                 (7.65, 4.9, 0.2, "6366F1", 20), (12.4, 6.1, 0.3, "10B981", 0)]:
        star(s, IN(sx), IN(sy), IN(sz), C(col), rot=r)
    s.notes_slide.notes_text_frame.text = (
        "Hello! My project: classifying brain tumors from a single MRI slice. Four classes: glioma, meningioma, "
        "pituitary tumor and no tumor. I compared three model families under leakage control, explained them with "
        "Grad-CAM and built a working app.")


def s02_problem(d):
    s = d.slide("Intro", "🎯 The question", "Can we trust 95–99%? 🤔",
                "Papers report 95 to 99 percent on these Kaggle collections. My question was whether the test images "
                "are really independent of the training images. Four research questions, four objectives.")
    sticky(s, IN(0.6), IN(1.85), IN(5.6), IN(1.25),
           ["**The task:** one 2D brain MRI slice →", "glioma · meningioma · pituitary · no tumor"],
           color="yellow", rot=-1.5, size=17)
    text(s, IN(0.65), IN(3.35), IN(5.6), IN(0.9),
         ["Published models report **95–99%** accuracy on public Kaggle collections…"], size=17)
    hand(s, IN(0.65), IN(4.05), IN(5.7), IN(0.6), "…but has the model maybe seen the test images already? 🧐",
         size=16, color=RED, rot=-1)
    text(s, IN(0.65), IN(4.85), IN(5.6), IN(0.4), ["**My objectives**"], size=16)
    text(s, IN(0.65), IN(5.25), IN(5.8), IN(1.7),
         ["audit the data, build a leakage-free split", "compare 3 model families fairly",
          "explain the predictions (Grad-CAM)", "ship the best trade-off as an app"],
         size=15, bullets="✅", spacing=3)
    cards = [("RQ1", "🔍", "How much is duplicated — and how much of the official test folder is in training?",
              "pink", -2.0),
             ("RQ2", "⚖️", "ResNet50 vs EfficientNet-B0 vs ViT-B/16 on a clean split: macro-F1, errors, cost?",
              "blue", 1.5),
             ("RQ3", "🧪", "How much does a naive image-level split inflate the score?", "green", -1.0),
             ("RQ4", "🔥", "Do the models look at the head and the lesion — or at shortcuts (borders, padding)?",
              "purple", 2.0)]
    y = IN(1.75)
    for tag, emo, q, col, rot in cards:
        card = rect(s, IN(6.75), y, IN(5.95), IN(1.12), STICKY[col], rot=rot, shadow=True)
        text(s, IN(6.95), y + IN(0.13), IN(1.1), IN(0.9), [f"{emo}", (tag, dict(size=15, font=TITLE))], size=22,
             align=PP_ALIGN.CENTER, rot=rot, spacing=0, line=0.9)
        text(s, IN(8.05), y + IN(0.12), IN(4.5), IN(0.9), [q], size=15, anchor=MSO_ANCHOR.MIDDLE, rot=rot)
        y += IN(1.25)


def s03_related(d):
    s = d.slide("Intro", "📚 Related work", "What others did — and what they missed",
                "High accuracies are reported everywhere, up to 98.7 percent on exactly this dataset, but with "
                "image-level splits and no de-duplication. Leakage has been shown in similar datasets. The gap: "
                "unaudited splits, few fair comparisons with cost, and Grad-CAM used only as decoration.")
    y0 = IN(2.55)
    connector(s, IN(0.8), y0, IN(12.5), y0, INK2, width=3)
    events = [("2015", "Figshare, 3 classes", "91% with hand-crafted features", "2A78D6"),
              ("2019–20", "fine-tuned CNNs", "98.7% with VGG16", "6366F1"),
              ("2024–25", "4-class Kaggle sets", "ViT 96.9–98.7%, Swin > 98.8%", "EC4899"),
              ("2025", "this very dataset", "98.73% — image-level split, no de-duplication", "F97316")]
    for i, (yr, what, res, col) in enumerate(events):
        x = IN(0.9 + 3.0 * i)
        rect(s, x + IN(0.95), y0 - IN(0.17), IN(0.34), IN(0.34), C(col), kind=MSO_SHAPE.OVAL, shadow=True)
        text(s, x, IN(1.8), IN(2.3), IN(0.5), [yr], size=22, font=TITLE, color=C(col), align=PP_ALIGN.CENTER)
        text(s, x - IN(0.1), y0 + IN(0.35), IN(2.5), IN(1.0), [f"**{what}**", res], size=14, align=PP_ALIGN.CENTER)
    sticky(s, IN(0.7), IN(4.25), IN(5.7), IN(1.95),
           ["⚠️ **Warning signs**", "“Clever Hans” bias in a brain MRI dataset (Wallis & Buvat, 2022)",
            "28.8% of the test images duplicated in a public corpus (Vangala et al., 2026)"],
           color="pink", rot=-1.5, size=14, font=BODY)
    text(s, IN(7.0), IN(4.15), IN(5.5), IN(0.5), ["The gap I wanted to close 🧩"], size=18, font=TITLE)
    gaps = ["high scores on *unaudited* splits", "few fair comparisons of model families that include cost",
            "Grad-CAM shown as decoration, not used as a *test* for shortcuts"]
    for i, g in enumerate(gaps):
        circle_num(s, IN(7.0), IN(4.75 + 0.62 * i), IN(0.42), i + 1, SECTION["Intro"], size=15)
        text(s, IN(7.6), IN(4.78 + 0.62 * i), IN(5.0), IN(0.5), [g], size=15, anchor=MSO_ANCHOR.MIDDLE)


def s04_dataset(d):
    s = d.slide("Data", "🔍 RQ1 · Dataset audit", "Plot twist: the test set was already in training 😱",
                "The Kaggle dataset has {A:files} slices. With perceptual hashing I found {A:dup.redundant} redundant "
                "copies, and {A:leak.share} percent of the official test images also sit in the training folder. So I rebuilt a clean, "
                "group-aware split.", title_size=28)
    text(s, IN(0.6), IN(1.75), IN(4.6), IN(1.6), ["{A:leak.share}%"], size=88, font=TITLE, color=SECTION["Intro"])
    scribble_circle(s, IN(0.35), IN(1.75), IN(4.4), IN(1.55), color=RED)
    hand(s, IN(0.65), IN(3.3), IN(4.6), IN(0.9),
         "of the official test images are copies of training images!", size=16, color=RED)
    text(s, IN(0.65), IN(4.15), IN(4.6), IN(0.4), ["({A:leak.n} of {A:leak.of} — including all {A:leak.notumor} "
                                                   "no-tumor test images)"], size=13, color=INK2)
    chips = [("📑 {A:dup.redundant} redundant copies ({A:dup.share}% of {A:files} files)", "orange", -1),
             ("⚔️ {A:conflict.word} duplicate clusters with conflicting labels", "blue", 1),
             ("🚨 image size alone → tumor vs no tumor with {A:size.bacc} balanced accuracy = shortcut risk", "pink",
              -0.5)]
    y = IN(1.85)
    for t, col, rot in chips:
        sticky(s, IN(5.45), y, IN(3.55), IN(1.05), t, color=col, rot=rot, size=13, font=BODY)
        y += IN(1.2)
    polaroid(s, STAGE1 / "fig6_test_leakage.png", IN(9.25), IN(1.8), IN(3.6), IN(2.4), rot=2,
             caption="per class: test images found in training")
    # the fix: clean set and its split, drawn as one segmented bar
    text(s, IN(0.65), IN(5.35), IN(8), IN(0.4),
         ["My fix ✂️  clean set of **{A:clean}** images, {A:groups} scan groups, split by group:"], size=15)
    parts = [("train", num("n.train"), "6366F1"), ("val", num("n.val"), "F59E0B"), ("test", num("n.test"), "10B981")]
    total = sum(p[1] for p in parts)
    x, bw = IN(0.65), IN(11.9)
    for name, v, col in parts:
        w = bw * v / total - IN(0.03)
        seg = rect(s, x, IN(5.9), w, IN(0.6), C(col), kind=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
        tf = seg.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        add_runs(tf.paragraphs[0], f"{name}  {int(v):,}", 15, WHITE, BODY_SB)
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        x += w + IN(0.03)


def s05_preprocessing(d):
    s = d.slide("Data", "✂️ Preprocessing", "Cleaning up the input",
                "Every image goes through the same five deterministic steps: greyscale, head crop, padding to a "
                "square, resize to 224, ImageNet normalisation. Augmentation only during training. The app imports "
                "exactly the same functions, a unit test checks pixel identity.")
    steps = [("greyscale", "decode as 1 channel"), ("head crop", "largest bright blob, thr 15, +3%"),
             ("pad", "zero-pad to a square"), ("resize", "224 × 224"), ("normalise", "3 ch + ImageNet stats")]
    cols = ["2A78D6", "EB6834", "1BAF7A", "8B5CF6", "EC4899"]
    for i, (name, sub) in enumerate(steps):
        x = IN(0.75 + 2.5 * i)
        circle_num(s, x + IN(0.55), IN(1.8), IN(0.62), i + 1, C(cols[i]), size=20)
        text(s, x - IN(0.2), IN(2.5), IN(2.2), IN(0.9), [f"**{name}**", (sub, dict(size=12, color=INK2))],
             size=16, align=PP_ALIGN.CENTER, spacing=1)
        if i < 4:
            hand_arrow(s, x + IN(1.3), IN(2.05), x + IN(2.9), IN(2.05), color=INK2, bend=0.18, width=1.75)
    polaroid(s, STAGE1 / "fig8_preprocessing.png", IN(0.6), IN(3.4), IN(6.3), IN(3.05), rot=-1.2,
             caption="original → crop → pad → resize → augmented", tape_rot=-4, tapes=2)
    sticky(s, IN(7.45), IN(3.75), IN(4.9), IN(1.45),
           ["🏋️ **training only:**", "flip · rotation ±15° · zoom 0.9–1.1 · shift ±5% · contrast · brightness"],
           color="yellow", rot=1.5, size=14, font=BODY)
    sticky(s, IN(7.7), IN(5.45), IN(4.7), IN(1.2),
           ["the app imports the SAME code ", "(`src/preprocess.py`) — a test checks pixel identity ✓"],
           color="green", rot=-1.5, size=14)


def s06_models(d):
    s = d.slide("Method", "🥊 Architectures", "Meet the three contestants",
                "Three families: EfficientNet-B0, a small, efficient CNN; ResNet50, the classic residual CNN; and "
                "ViT-B/16, a vision transformer. All start from ImageNet weights, get a new four-way head and are "
                "fully fine-tuned. The small heat maps are their Grad-CAM maps on the same glioma test image.")
    a = d.a
    cards = [("EfficientNet-B0", "⚡", "MBConv blocks: depthwise convolution + squeeze-and-excitation",
              "SiLU (Swish), sigmoid in SE", "eff", "cmp1", -1.5),
             ("ResNet50", "🏛️", "bottleneck residual blocks: y = σ(F(x) + x)", "ReLU", "res", "cmp2", 1.0),
             ("ViT-B/16", "🔭", "196 patches of 16 × 16 px, 12 self-attention layers", "GELU (MLP), softmax in "
              "attention", "vit", "cmp3", -1.0)]
    for i, (name, emo, idea, act, key, tile, rot) in enumerate(cards):
        x = IN(0.6 + 4.15 * i)
        col = MODEL[name]
        rect(s, x, IN(1.75), IN(3.85), IN(4.15), WHITE, rot=rot, shadow=True, line=C("E5E7EB"), lw=0.5)
        rect(s, x, IN(1.75), IN(3.85), IN(0.62), col, rot=rot)
        text(s, x + IN(0.2), IN(1.82), IN(3.5), IN(0.5), [f"{emo} {name}"], size=19, font=TITLE, color=WHITE,
             rot=rot, anchor=MSO_ANCHOR.MIDDLE)
        pic = s.shapes.add_picture(str(a[tile]), int(x + IN(0.25)), int(IN(2.6)), int(IN(1.35)), int(IN(1.35)))
        pic.rotation = rot
        text(s, x + IN(1.75), IN(2.55), IN(1.95), IN(1.5),
             [(R(f"{key}.params") + " M", dict(size=24, font=TITLE, color=col)), ("parameters", dict(size=12)),
              (R(f"{key}.gmacs") + " GMACs", dict(size=16, font=BODY_SB)), ("per image", dict(size=12))],
             size=12, color=INK2, rot=rot, spacing=0, line=0.95)
        text(s, x + IN(0.25), IN(4.1), IN(3.4), IN(1.45),
             [f"💡 {idea}", f"〰️ activation: **{act}**"], size=14, rot=rot, spacing=6)
        pill(s, x + IN(0.25), IN(5.4), f"⏱️ {R(key + '.latcpu')} ms / image on a CPU", C("F3F4F6"), color=INK,
             size=12, w=IN(3.3), rot=rot)
    rect(s, IN(0.6), IN(6.15), IN(12.15), IN(0.62), C("EEF2FF"), kind=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.3)
    text(s, IN(0.8), IN(6.15), IN(11.8), IN(0.62),
         ["same for all three: ImageNet-1k weights · whole network fine-tuned · new 4-way head → softmax"], size=15,
         anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    hand(s, IN(9.6), IN(1.25), IN(3.5), IN(0.4), "{R:vit.params} M vs {R:eff.params} M params 😮", size=13,
         color=RED, rot=-2)


def s07_training(d):
    s = d.slide("Method", "📏 Training", "Same rules for everyone",
                "All models get the same recipe. The loss is class-weighted cross-entropy, so every class counts "
                "equally, like macro-F1. AdamW, warm-up and cosine schedule, early stopping on validation macro-F1, "
                "three seeds. The test subset was used exactly once per run, enforced by the evaluation script.")
    board = rect(s, IN(0.6), IN(1.8), IN(6.0), IN(3.2), C("2F4F3A"), kind=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04,
                 shadow=True, line=C("8B5A2B"), lw=6)
    board.rotation = 0
    text(s, IN(0.95), IN(2.0), IN(5.4), IN(0.4), ["class-weighted cross-entropy"], size=16, font=HAND,
         color=C("FDE68A"))
    text(s, IN(0.95), IN(2.55), IN(5.4), IN(1.4),
         ["*L* = − Σᵢ *w*(*y*ᵢ) log *p*ᵢ(*y*ᵢ) / Σᵢ *w*(*y*ᵢ)", "*w*_{c} = *N* / (*K* · *n*_{c})"], size=22,
         font=MATH, color=WHITE, spacing=10)
    text(s, IN(0.95), IN(3.95), IN(5.5), IN(0.9),
         ["→ every class weighs the same (like macro-F1)", "no tumor: w = {A:w.notumor} · tumors: "
          "{A:w.tumor.min}–{A:w.tumor.max}"], size=14, font=HAND, color=C("D1FAE5"), spacing=2)
    card = rect(s, IN(7.1), IN(1.75), IN(5.6), IN(4.45), C("FFFDF7"), rot=1.2, shadow=True, line=C("E5E7EB"), lw=0.5)
    card.rotation = 1.2
    text(s, IN(7.35), IN(1.9), IN(5.2), IN(0.5), ["📋 The recipe"], size=20, font=TITLE, rot=1.2)
    connector(s, IN(7.3), IN(2.47), IN(12.5), IN(2.58), C("F87171"), width=1.5)
    text(s, IN(7.4), IN(2.65), IN(5.1), IN(3.5),
         ["AdamW, lr 10^{−4} (ViT 5·10^{−5})", "weight decay 10^{−4} (ViT 0.05)",
          "2 warm-up epochs, cosine decay to 0 at epoch 30", "early stop on val macro-F1 (patience 5)",
          "batch 32, mixed precision", "seeds 42, 43, 44 → mean ± sd", "GPU: {R:env.gpu}"], size=16, bullets="•",
         rot=1.2, spacing=6)
    stamp(s, IN(1.1), IN(5.4), IN(4.9), IN(0.95), "TEST SET OPENED ONCE 🔒", RED, rot=-4, size=20)
    hand(s, IN(6.4), IN(6.35), IN(6.2), IN(0.5), "the script refuses a second look at the test images", size=14,
         color=INK2)


def s08_results(d):
    s = d.slide("Results", "🏆 RQ2 · Comparison", "And the winner is… (well, sort of)",
                "ViT-B/16 has the best mean test macro-F1, EfficientNet-B0 is second, ResNet50 third. But the gaps "
                "are inside the 95 percent confidence intervals, and only one of nine McNemar tests is significant. "
                "On a CPU EfficientNet-B0 is {R:ratio.vit.eff.cpu} times faster than ViT, so it is the model in my app.")
    base = IN(6.1)
    podium = [("EfficientNet-B0", "eff", "🥈", 1.75, IN(0.7)), ("ViT-B/16", "vit", "🥇", 2.45, IN(2.45)),
              ("ResNet50", "res", "🥉", 1.25, IN(4.2))]
    for name, key, medal, hgt, x in podium:
        top = base - IN(hgt)
        rect(s, x, top, IN(1.65), IN(hgt), MODEL[name], shadow=True)
        text(s, x, top + IN(0.12), IN(1.65), IN(0.5), [R(f"{key}.macro_f1").split(" ±")[0]], size=24, font=TITLE,
             color=WHITE, align=PP_ALIGN.CENTER)
        text(s, x, top + IN(0.62), IN(1.65), IN(0.4), ["± " + R(f"{key}.macro_f1").split("± ")[1]], size=12,
             color=WHITE, align=PP_ALIGN.CENTER)
        text(s, x, top - IN(1.05), IN(1.65), IN(0.6), [medal], size=30, align=PP_ALIGN.CENTER)
        text(s, x - IN(0.2), top - IN(0.45), IN(2.05), IN(0.4), [f"**{name}**"], size=14, align=PP_ALIGN.CENTER)
    connector(s, IN(0.5), base, IN(6.15), base, INK, width=2)
    text(s, IN(0.6), base + IN(0.08), IN(5.5), IN(0.4), ["test macro-F1, mean ± sd over 3 seeds ({R:n.test} images)"],
         size=12, color=INK2, align=PP_ALIGN.CENTER)
    hand(s, IN(4.05), IN(1.75), IN(2.7), IN(1.2), "but the gaps are inside the 95% CIs! (McNemar: {R:mc.nsig} of "
         "{R:mc.n} significant)", size=13, color=RED, rot=2)
    hand_arrow(s, IN(4.2), IN(2.75), IN(3.85), IN(3.45), color=RED, bend=0.3)
    # speed on a CPU
    text(s, IN(6.95), IN(1.8), IN(5.8), IN(0.5), ["⏱️ Time per image on a CPU"], size=20, font=TITLE)
    bars = [("ViT-B/16", "vit"), ("ResNet50", "res"), ("EfficientNet-B0", "eff")]
    vmax = max(num(f"{k}.latcpu") for _, k in bars)
    for i, (name, key) in enumerate(bars):
        y = IN(2.5 + 0.72 * i)
        text(s, IN(6.95), y, IN(1.75), IN(0.5), [name], size=14, font=BODY_SB, anchor=MSO_ANCHOR.MIDDLE)
        w = IN(3.3) * num(f"{key}.latcpu") / vmax
        rect(s, IN(8.75), y + IN(0.08), w, IN(0.36), MODEL[name], kind=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.25)
        text(s, IN(8.85) + w, y, IN(1.3), IN(0.5), [R(f"{key}.latcpu") + " ms"], size=14, anchor=MSO_ANCHOR.MIDDLE)
    sticky(s, IN(7.1), IN(4.85), IN(5.4), IN(1.35),
           ["🚀 **deployed: EfficientNet-B0**", "almost as accurate, {R:ratio.vit.eff.cpu}× faster than ViT-B/16 "
            "and {R:ratio.vit.eff.gmacs}× less compute"], color="green", rot=-1.5, size=14, font=BODY)
    hand(s, IN(7.2), IN(6.35), IN(5.5), IN(0.45), "validation even ranked it first ({R:eff.valf1})", size=13,
         color=PEN)


def s09_errors(d):
    s = d.slide("Results", "🪤 Errors · RQ3", "Where they fail — and the naive-split trap",
                "The most frequent error is glioma versus meningioma for all models, and many errors come from {R:n.test.testing.gli} "
                "glioma images of the official Testing folder. If I had split naively, macro-F1 would change by only "
                "{R:rq3.diff.macro_f1} points, yet every leaked test image is classified correctly: the headline hides the leakage.")
    polaroid(s, FIG / "fig_confusion.png", IN(0.5), IN(1.7), IN(6.6), IN(2.9), rot=-1, caption=None, tape_rot=-3,
             tapes=2)
    sticky(s, IN(0.7), IN(4.75), IN(6.1), IN(1.15),
           ["😵‍💫 favourite mix-up: **glioma ↔ meningioma**", "{R:eff.glimenshare}% / {R:res.glimenshare}% / "
            "{R:vit.glimenshare}% of the errors (EfficientNet-B0 / ResNet50 / ViT-B/16)"],
           color="orange", rot=1, size=13.5, font=BODY)
    hand(s, IN(0.8), IN(6.1), IN(6.2), IN(0.7), "{R:n.test.testing.gli} glioma images of the official Testing "
         "folder cause many of them", size=13, color=PEN)
    rect(s, IN(7.45), IN(1.75), IN(5.3), IN(4.95), C("FFF7ED"), kind=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05,
         line=SECTION["Results"], lw=1.5, dash=MSO_LINE.DASH)
    text(s, IN(7.7), IN(1.9), IN(4.9), IN(0.5), ["🧪 What if I had split naively?"], size=18, font=TITLE)
    text(s, IN(7.7), IN(2.5), IN(2.4), IN(1.0), ["{R:rq3.diff.macro_f1}"], size=44, font=TITLE,
         color=SECTION["Results"])
    text(s, IN(7.7), IN(3.4), IN(2.4), IN(0.8), ["macro-F1 points — looks harmless"], size=13, color=INK2)
    text(s, IN(10.15), IN(2.5), IN(2.5), IN(1.0), [f"{int(num('rq3.group.n') - num('rq3.group.err'))}/{R('rq3.group.n')}"], size=40, font=TITLE,
         color=RED)
    scribble_circle(s, IN(10.0), IN(2.45), IN(2.6), IN(0.95), color=RED, width=2)
    text(s, IN(10.15), IN(3.4), IN(2.5), IN(0.8), ["leaked test images classified correctly"], size=13, color=INK2)
    polaroid(s, FIG / "fig_rq3.png", IN(7.7), IN(4.2), IN(4.8), IN(1.65), rot=1.5, tapes=1, tape_rot=5)
    hand(s, IN(7.7), IN(5.95), IN(5.0), IN(0.6), "→ the headline number hides the leakage!", size=16, color=RED,
         rot=-1)


def s10_gradcam(d):
    s = d.slide("Grad-CAM", "🔥 RQ4 · Explainability", "Where are the models looking? 👀",
                "Grad-CAM shows which regions increased the predicted class score. For the CNNs {R:gc.eff.head} and {R:gc.res.head} of "
                "the map lie inside the head and almost nothing on the border, for correct and wrong predictions: "
                "no shortcut. The ViT maps are at the level of a random uniform map with both methods, so for the "
                "ViT the explanation is inconclusive.")
    polaroid(s, GC / "gradcam_compare.png", IN(0.45), IN(1.65), IN(3.6), IN(5.25), rot=-1.5, tape_rot=-10,
             tapes=1)
    text(s, IN(4.5), IN(1.75), IN(8.2), IN(0.45), ["Share of the heat map **inside the head** ({R:n.test} test "
                                                   "images)"], size=16)
    bars = [("EfficientNet-B0", "gc.eff.head", "gc.eff.border", MODEL["EfficientNet-B0"], None),
            ("ResNet50", "gc.res.head", "gc.res.border", MODEL["ResNet50"], None),
            ("ViT-B/16", "gc.vit.head", "gc.vit.border", MODEL["ViT-B/16"], None),
            ("ViT-B/16 rollout", "gc.roll.head", "gc.roll.border", MODEL["ViT-B/16"], 0.45)]
    x0, bw = IN(6.55), IN(5.0)
    for i, (name, hk, bk, col, alpha) in enumerate(bars):
        y = IN(2.35 + 0.62 * i)
        text(s, IN(4.5), y, IN(2.0), IN(0.5), [name], size=14, font=BODY_SB, anchor=MSO_ANCHOR.MIDDLE)
        rect(s, x0, y + IN(0.08), bw, IN(0.36), C("ECEEF2"), kind=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.25)
        rect(s, x0, y + IN(0.08), bw * num(hk), IN(0.36), col, kind=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.25,
             alpha=alpha)
        text(s, x0 + bw + IN(0.12), y, IN(0.8), IN(0.5), [R(hk)], size=14, font=BODY_SB, anchor=MSO_ANCHOR.MIDDLE)
    ux = x0 + bw * num("gc.headarea")
    connector(s, ux, IN(2.25), ux, IN(4.85), INK, width=2, dash=MSO_LINE.DASH)
    hand(s, ux - IN(1.8), IN(4.85), IN(3.6), IN(0.4), "random (uniform) map = {R:gc.headarea}", size=12,
         color=INK, align=PP_ALIGN.CENTER)
    text(s, IN(4.5), IN(5.4), IN(8.2), IN(0.4),
         ["in the 10% border: {R:gc.eff.border} · {R:gc.res.border} · {R:gc.vit.border} · {R:gc.roll.border} "
          "(uniform {R:gc.borderarea})"], size=12.5, color=INK2)
    sticky(s, IN(4.55), IN(5.85), IN(2.65), IN(0.95), ["CNNs ✓ head & lesion", "→ no shortcut"], color="green",
           rot=-2, size=13)
    sticky(s, IN(7.35), IN(5.85), IN(2.65), IN(0.95), ["ViT 🤷 chance level", "→ inconclusive"], color="yellow",
           rot=1.5, size=13)
    sticky(s, IN(10.15), IN(5.85), IN(2.55), IN(0.95), ["sanity checks ✓", "(backup B2)"], color="blue", rot=-1,
           size=13)


def s11_app(d):
    s = d.slide("App", "💻 Application", "From notebook to app",
                "The app is built with Gradio. Upload an image, it is preprocessed with the training code, the "
                "selected model predicts, softmax gives four probabilities and Grad-CAM shows the evidence. "
                "Checkpoints come from the GitHub release with a checksum check. On a CPU one image takes about {R:app.eff.ms} ms "
                "with EfficientNet-B0.")
    steps = [("📤 upload a file", "BDE0FE"), ("🧹 crop · pad · 224² (src/)", "C7F9CC"),
             ("🧠 model of your choice", "E0C3FC"), ("📊 softmax → 4 probabilities", "FFD6A5"),
             ("🔥 Grad-CAM (src/)", "FFC2D1"), ("🖥️ Gradio UI", "FFE066")]
    y = IN(1.8)
    for i, (t, col) in enumerate(steps):
        rot = (-1.5, 1.0, -0.8, 1.2, -1.2, 0.8)[i]
        rect(s, IN(0.65), y, IN(4.1), IN(0.58), C(col), kind=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.3, rot=rot,
             shadow=True)
        text(s, IN(0.8), y, IN(3.9), IN(0.58), [t], size=15, anchor=MSO_ANCHOR.MIDDLE, rot=rot)
        if i < len(steps) - 1:
            hand_arrow(s, IN(2.7), y + IN(0.6), IN(2.7), y + IN(0.82), color=INK2, bend=0.0, width=1.75)
        y += IN(0.84)
    polaroid(s, FIG / "app_screenshot.png", IN(5.0), IN(1.55), IN(6.4), IN(5.3), rot=1.2, tape_rot=-5, tapes=2)
    hand(s, IN(11.25), IN(1.75), IN(1.9), IN(1.2), "checkpoints come from the GitHub release, SHA-256 checked ✓",
         size=13, color=PEN, rot=3)
    sticky(s, IN(11.2), IN(3.55), IN(1.95), IN(1.35), ["⚡ {R:app.eff.ms} ms", "per image on a CPU"],
           color="green", rot=-3, size=14, font=BODY, align=PP_ALIGN.CENTER)
    sticky(s, IN(11.25), IN(5.2), IN(1.9), IN(1.1), ["⚠️ research demo,", "not a diagnosis"], color="pink",
           rot=2, size=12, font=BODY, align=PP_ALIGN.CENTER)


def s12_demo(d):
    s = d.slide("App", "🎬 Demo", "Live demo time!",
                "Now the live demo: start the app, pick an example image, predict, look at Grad-CAM, switch to ViT, "
                "try an invalid file, and finally show the code where the checkpoint is loaded.")
    steps = ["`python app/app.py` → open 127.0.0.1:7860", "example image → EfficientNet-B0 → **Predict**",
             "look at the Grad-CAM overlay, switch to ViT-B/16", "upload a broken file → friendly error, no crash",
             "peek into `app/predictor.py`: checkpoint → softmax → Grad-CAM"]
    cols = ["EC4899", "F59E0B", "10B981", "6366F1", "8B5CF6"]
    for i, st in enumerate(steps):
        y = IN(1.8 + 0.92 * i)
        rect(s, IN(0.65), y, IN(7.7), IN(0.75), WHITE, kind=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.2, shadow=True,
             rot=(-0.6, 0.5, -0.4, 0.6, -0.5)[i])
        circle_num(s, IN(0.8), y + IN(0.1), IN(0.55), i + 1, C(cols[i]), size=17)
        text(s, IN(1.55), y, IN(6.05), IN(0.75), [st], size=16, anchor=MSO_ANCHOR.MIDDLE)
        text(s, IN(7.75), y, IN(0.5), IN(0.75), ["☐"], size=20, color=INK2, anchor=MSO_ANCHOR.MIDDLE)
    sticky(s, IN(8.95), IN(1.9), IN(3.7), IN(1.9), ["Plan B 😎", "works offline — the checkpoints are already "
                                                    "downloaded on this laptop"], color="yellow", rot=2.5, size=15)
    sticky(s, IN(9.15), IN(4.3), IN(3.4), IN(1.6), ["backup B1:", "2 correct + 2 wrong predictions with Grad-CAM"],
           color="pink", rot=-2, size=14)
    hand(s, IN(9.0), IN(6.15), IN(3.8), IN(0.5), "all four are in the app's example list", size=13, color=PEN)


def s13_github(d):
    s = d.slide("App", "🐙 Reproducibility", "Everything is on GitHub",
                "Everything is public on GitHub: code, configs, tests, results, documents. Three commands are enough "
                "to run the app on any CPU. Checkpoints are in a GitHub release, and every number in my documents is "
                "generated by a script, nothing typed by hand.")
    term = rect(s, IN(0.6), IN(1.8), IN(6.3), IN(2.35), C("1E1E2E"), kind=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06,
                shadow=True)
    term.rotation = 0
    for i, col in enumerate(("FF5F56", "FFBD2E", "27C93F")):
        rect(s, IN(0.8 + 0.25 * i), IN(1.97), IN(0.15), IN(0.15), C(col), kind=MSO_SHAPE.OVAL)
    text(s, IN(1.7), IN(1.9), IN(4), IN(0.3), ["PowerShell — run it yourself"], size=10, color=C("9CA3AF"))
    text(s, IN(0.85), IN(2.35), IN(6.0), IN(1.7),
         [("> pip install -r requirements.txt", {}), ("> python scripts/download_checkpoints.py", {}),
          ("  All checkpoints ... checksum OK ✓", dict(color=C("86EFAC"))), ("> python app/app.py", {})],
         size=14, font=MONO, color=WHITE, spacing=3)
    folders = [("📁 app/", "Gradio app + prediction core"), ("📁 src/", "preprocess, models, train, eval, gradcam"),
               ("📁 scripts/", "aggregate, figures, gradcam, documents"), ("📁 configs/", "one YAML per model"),
               ("📁 tests/", "unit + application tests"), ("📁 results/", "tables, figures, numbers.tex"),
               ("📁 docs/", "reports, paper, slides")]
    for i, (f, what) in enumerate(folders):
        y = IN(4.35 + 0.36 * i)
        text(s, IN(0.7), y, IN(1.6), IN(0.35), [f], size=13.5, font=BODY_SB)
        text(s, IN(2.2), y, IN(4.6), IN(0.35), [what], size=13, color=INK2)
    polaroid(s, d.a["qr"], IN(7.6), IN(1.7), IN(2.6), IN(2.6), rot=3, caption="scan me 📱", tape_rot=-4)
    text(s, IN(10.5), IN(1.9), IN(2.3), IN(2.0), ["github.com/", "BoburJm/", "brain-tumor-mri"], size=15,
         font=BODY_SB, color=PEN, spacing=0)
    text(s, IN(7.5), IN(4.75), IN(5.3), IN(2.0),
         ["public repository", "checkpoints: release `checkpoints-v1` (SHA-256)", "no images, checkpoints or "
          "secrets in git", "every number generated by `scripts/aggregate.py`"], size=14.5, bullets="✔", spacing=4)


def s14_conclusions(d):
    s = d.slide("Wrap-up", "📝 Conclusions", "What I found — TL;DR",
                "To sum up: the dataset is heavily duplicated; on a clean split the three models are within "
                "{R:diff.vit.res.f1} macro-F1 while compute differs a lot; a naive split hides leakage in the headline score; and the CNNs "
                "look at the head, not at borders. Hypothesis H2a is not supported, H2b and H2c are, H3 partly.")
    cards = [("RQ1 🔍", "{A:dup.share}% duplicates; {A:leak.share}% of the official test folder is in training → "
                       "clean split of {A:clean} images", "LEAKAGE FOUND", RED, "pink", -1.5),
             ("RQ2 ⚖️", "ViT {R:vit.macro_f1} · Eff {R:eff.macro_f1} · Res {R:res.macro_f1}: gaps inside the CIs, "
                       "compute ×{R:ratio.vit.eff.gmacs}", "H2a ✗ · H2b ✓ · H2c ✓", C("7C3AED"), "blue", 1.2),
             ("RQ3 🧪", "all leaked images correct, but only {R:rq3.diff.macro_f1} points in the headline",
              "H3 ~ PARTLY", C("D97706"), "yellow", -1.0),
             ("RQ4 🔥", "CNN maps on the head ({R:gc.eff.head} / {R:gc.res.head} vs {R:gc.headarea}); ViT "
                       "inconclusive", "NO SHORTCUT ✓", C("059669"), "green", 1.5)]
    for i, (tag, body, verdict, scol, col, rot) in enumerate(cards):
        x = IN(0.6 + 6.15 * (i % 2))
        y = IN(1.75 + 2.25 * (i // 2))
        rect(s, x, y, IN(5.95), IN(2.0), STICKY[col], rot=rot, shadow=True)
        text(s, x + IN(0.25), y + IN(0.15), IN(2.5), IN(0.5), [tag], size=20, font=TITLE, rot=rot)
        text(s, x + IN(0.25), y + IN(0.85), IN(5.45), IN(1.1), [body], size=16, rot=rot)
        stamp(s, x + IN(3.05), y + IN(0.1), IN(2.7), IN(0.5), verdict, scol, rot=rot - 4, size=13)
    hand(s, IN(0.7), IN(6.3), IN(12), IN(0.5),
         "📦 delivered: IEEE-format paper · final report · tested Gradio app · public, reproducible repository",
         size=15, color=PEN)


def s15_end(d):
    s = d.slide("Wrap-up", "🔭 Closing", "Honest limitations & what's next",
                "Limitations: no patient IDs, a small test subset, one dataset of 2D slices, coarse Grad-CAM, and the "
                "app is a research demo. Next steps: an interventional shortcut test, expert review of the Testing "
                "gliomas, an external test set. Thank you, I'm happy to take questions.")
    text(s, IN(0.65), IN(1.75), IN(5.6), IN(0.45), ["⚠️ Limitations"], size=19, font=TITLE)
    text(s, IN(0.65), IN(2.3), IN(5.7), IN(4.3),
         ["no patient IDs → upper bound on patient-level performance", "small test subset (≈ 4 images per macro-F1 "
          "point)", "one dataset of 2D slices, labels not checked by experts", "Grad-CAM is coarse, no tumor masks; "
          "ViT maps not interpretable", "research demo, not a medical device"], size=15, bullets="•", spacing=7)
    text(s, IN(6.7), IN(1.75), IN(5.9), IN(0.45), ["🚀 Next steps"], size=19, font=TITLE)
    text(s, IN(6.7), IN(2.3), IN(5.9), IN(2.2),
         ["interventional shortcut test (change background / padding)", "expert review of the Testing-folder "
          "gliomas", "external test set with patient IDs", "calibration + out-of-distribution check in the app"],
         size=15, bullets="→", spacing=7)
    sticky(s, IN(7.2), IN(4.55), IN(4.9), IN(1.9), ["Thank you! 🙋", "questions?"], color="pink", rot=-3, size=30,
           font=TITLE, align=PP_ALIGN.CENTER)
    sticky(s, IN(0.8), IN(5.1), IN(5.2), IN(1.25),
           ["lesson learned 💡", "check the data before training anything 😅"], color="yellow", rot=1.5, size=15)
    for (sx, sy, sz, col, r) in [(12.25, 4.3, 0.3, "F59E0B", 12), (6.8, 6.3, 0.22, "6366F1", -10),
                                 (12.3, 6.25, 0.25, "10B981", 4)]:
        star(s, IN(sx), IN(sy), IN(sz), C(col), rot=r)


def b1_cases(d):
    s = d.slide("Grad-CAM", "🗂️ Backup", "Two correct and two wrong predictions (EfficientNet-B0)",
                "Case 1: meningioma, the map is on the mass. Case 2: pituitary, a broad map above the skull base. "
                "Case 3: meningioma predicted as no tumor, a CT-like image with a small frontal lesion that is missed. "
                "Case 4: glioma predicted as meningioma, the map is on a well-delimited mass from the Testing folder.",
                backup=True, title_size=26)
    a = d.a
    items = [("case0", "case1", "1 ✓ meningioma — map on the mass", INK, -2, "green"),
             ("case2", "case3", "2 ✓ pituitary — broad map above the skull base", INK, 1.5, "green"),
             ("case4", "case5", "3 ✗ meningioma → no tumor: CT-like image, small lesion missed", RED, 1.5, "pink"),
             ("case6", "case7", "4 ✗ glioma → meningioma: map on a sharp mass (Testing folder)", RED, -1.5, "pink")]
    for i, (img, cam, cap, ccol, rot, col) in enumerate(items):
        x = IN(0.6 + 6.2 * (i % 2))
        y = IN(1.7 + 2.6 * (i // 2))
        polaroid(s, a[img], x, y, IN(1.95), IN(1.95), rot=rot, tapes=0)
        polaroid(s, a[cam], x + IN(1.95), y, IN(1.95), IN(1.95), rot=-rot, tapes=1, tape_rot=6)
        sticky(s, x + IN(4.0), y + IN(0.25), IN(2.0), IN(1.5), cap, color=col, rot=rot, size=12.5, tcolor=ccol)


def b2_sanity(d):
    s = d.slide("Grad-CAM", "🗂️ Backup", "Are the maps trustworthy? Sanity checks",
                "Sanity checks: maps for the predicted and the second class differ, maps of a randomly initialised "
                "network differ from the trained ones, and repeated runs are identical. On the right: ViT Grad-CAM "
                "versus attention rollout; both spread over the background.", backup=True)
    polaroid(s, GC / "gradcam_sanity.png", IN(0.5), IN(1.65), IN(6.4), IN(4.4), rot=-1, tape_rot=-5)
    polaroid(s, GC / "gradcam_vit_rollout.png", IN(7.6), IN(1.6), IN(3.0), IN(5.2), rot=1.5, tape_rot=7)
    sticky(s, IN(0.8), IN(5.95), IN(6.0), IN(0.85),
           ["predicted vs 2nd class: r = {R:gc.eff.corr2} / {R:gc.res.corr2} / {R:gc.vit.corr2}",
            "random vs trained weights: r = {R:gc.eff.corrrnd} / {R:gc.res.corrrnd} / {R:gc.vit.corrrnd}"],
           color="blue", rot=0.5, size=12, font=BODY)
    hand(s, IN(10.75), IN(2.3), IN(2.3), IN(2.0), "ViT: Grad-CAM vs attention rollout — both on the background "
         "🤷", size=13, color=PEN, rot=3)
    hand_arrow(s, IN(11.2), IN(3.75), IN(10.3), IN(4.4), color=PEN, bend=-0.3)
    sticky(s, IN(10.85), IN(5.0), IN(2.1), IN(1.2), ["Eff / Res / ViT", "low r = the maps", "really change ✓"],
           color="green", rot=-2.5, size=12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true", help="export slides3.pdf with Microsoft PowerPoint")
    args = ap.parse_args()
    d = Deck()
    for f in (s01_title, s02_problem, s03_related, s04_dataset, s05_preprocessing, s06_models, s07_training,
              s08_results, s09_errors, s10_gradcam, s11_app, s12_demo, s13_github, s14_conclusions, s15_end,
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
