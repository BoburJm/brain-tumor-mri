"""Build the scientific paper in IEEE conference format (Word, A4, two columns).

Layout and paragraph styles come from docs/03_stage3/paper_template.docx (the IEEE conference template
with its body removed); numbers come from generated files via scripts/docgen.py.

Usage:
  python scripts/build_paper_docx.py                 # -> docs/03_stage3/paper.docx
  python scripts/build_paper_docx.py --pdf           # also paper.pdf (needs Microsoft Word)
  python scripts/build_paper_docx.py --make-template EXAMPLE.docx   # (re)create the template once
"""
import argparse
import copy
import re
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import docx
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor, Twips

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docgen import (AUTHOR, DOC3, EMAIL, FIG, GC, GROUP, TITLE, UNIVERSITY, A, R, export_pdf, latex_table,  # noqa: E402
                    missing, supervisor)

TEMPLATE = DOC3 / "paper_template.docx"
OUT = DOC3 / "paper.docx"
# page layout of the IEEE A4 template as used in the department's example paper (twips)
PAGE = dict(w=11906, h=16838)
FIRST_TOP, TOP, BOTTOM, LEFT, RIGHT, COL_SPACE = 1276, 1559, 1440, 1304, 907, 360
TEXT_W = PAGE["w"] - LEFT - RIGHT
COL_W = (TEXT_W - COL_SPACE) // 2

# ----------------------------------------------------------------------------------------- references
BIB = {
    "cheng2015": "J. Cheng *et al.*, “Enhanced performance of brain tumor classification via tumor region augmentation and partition,” *PLoS ONE*, vol. 10, no. 10, e0140381, 2015.",
    "swati2019": "Z. N. K. Swati *et al.*, “Brain tumor classification for MR images using transfer learning and fine-tuning,” *Computerized Medical Imaging and Graphics*, vol. 75, pp. 34–46, 2019.",
    "rehman2020": "A. Rehman, S. Naz, M. I. Razzak, F. Akram, and M. Imran, “A deep learning-based framework for automatic brain tumors classification using transfer learning,” *Circuits, Systems, and Signal Processing*, vol. 39, pp. 757–775, 2020.",
    "badza2020": "M. M. Badža and M. Č. Barjaktarović, “Classification of brain tumors from MRI images using a convolutional neural network,” *Applied Sciences*, vol. 10, no. 6, 1999, 2020.",
    "bhuvaji2020": "S. Bhuvaji, A. Kadam, P. Bhumkar, S. Dedge, and S. Kanchan, “Brain Tumor Classification (MRI),” Kaggle, 2020. doi: 10.34740/KAGGLE/DSV/1183165.",
    "nickparvar2021": "M. Nickparvar, “Brain Tumor MRI Dataset,” Kaggle, 2021. [Online]. Available: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset",
    "reddy2024": "C. K. K. Reddy *et al.*, “A fine-tuned vision transformer based enhanced multi-class brain tumor classification using MRI scan imagery,” *Frontiers in Oncology*, vol. 14, 1400341, 2024.",
    "disci2025": "R. Disci, F. Gurcan, and A. Soylu, “Advanced brain tumor classification in MR images using transfer learning and pre-trained deep CNN models,” *Cancers*, vol. 17, no. 1, 121, 2025.",
    "cakmak2025": "Y. Cakmak and I. Pacal, “Comparative analysis of transformer architectures for brain tumor classification,” *Exploration of Medicine*, vol. 6, 1001377, 2025.",
    "rasheed2025": "M. Rasheed, S. Iqbal, A. Jaffar, and S. Akram, “Advanced deep learning-based brain tumor classification using a novel customized CNN and optimized residual network,” *PLoS ONE*, vol. 20, no. 10, e0334430, 2025.",
    "wallis2022": "D. Wallis and I. Buvat, “Clever Hans effect found in a widely used brain tumour MRI dataset,” *Medical Image Analysis*, 102368, 2022.",
    "vangala2026": "B. P. Vangala, S. Guda, L. Peddi, and N. Vangala, “Scores that hold, benchmarks that leak: measuring dataset contamination in public brain-tumor MRI classification,” arXiv:2610.00421, 2026.",
    "selvaraju2017": "R. R. Selvaraju *et al.*, “Grad-CAM: visual explanations from deep networks via gradient-based localization,” in *Proc. IEEE ICCV*, 2017, pp. 618–626.",
    "adebayo2018": "J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, and B. Kim, “Sanity checks for saliency maps,” in *Advances in Neural Information Processing Systems (NeurIPS)*, 2018.",
    "he2016": "K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in *Proc. IEEE CVPR*, 2016, pp. 770–778.",
    "tan2019": "M. Tan and Q. V. Le, “EfficientNet: rethinking model scaling for convolutional neural networks,” in *Proc. ICML*, 2019, pp. 6105–6114.",
    "dosovitskiy2021": "A. Dosovitskiy *et al.*, “An image is worth 16x16 words: transformers for image recognition at scale,” in *Proc. ICLR*, 2021.",
    "efron1979": "B. Efron, “Bootstrap methods: another look at the jackknife,” *The Annals of Statistics*, vol. 7, no. 1, pp. 1–26, 1979.",
    "mcnemar1947": "Q. McNemar, “Note on the sampling error of the difference between correlated proportions or percentages,” *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947.",
    "dietterich1998": "T. G. Dietterich, “Approximate statistical tests for comparing supervised classification learning algorithms,” *Neural Computation*, vol. 10, no. 7, pp. 1895–1923, 1998.",
    "abnar2020": "S. Abnar and W. Zuidema, “Quantifying attention flow in transformers,” in *Proc. ACL*, 2020.",
    "touvron2021": "H. Touvron *et al.*, “Training data-efficient image transformers & distillation through attention,” in *Proc. ICML*, 2021, pp. 10347–10357.",
    "darcet2024": "T. Darcet, M. Oquab, J. Mairal, and P. Bojanowski, “Vision transformers need registers,” in *Proc. ICLR*, 2024.",
}

# ----------------------------------------------------------------------------------------- content
# Inline markup: {R:key} generated number, {A:key} audit number, {cite:k1,k2}, {ref:label},
# **bold**, *italic*, `code`, ^{superscript}, _{subscript}.
ABSTRACT = (
    "Deep learning studies on public brain tumor MRI collections report accuracies of 95–99%, but the collections "
    "contain duplicated images and their official splits are rarely audited. We audited the Brain Tumor "
    "Classification (MRI) dataset ({A:files} slices; glioma, meningioma, pituitary tumor, no tumor) with perceptual "
    "hashing, built a de-duplicated, group-aware split ({R:n.train}/{R:n.val}/{R:n.test} images) and trained "
    "ResNet50, EfficientNet-B0 and ViT-B/16 under one protocol with three seeds each, evaluating each run once on "
    "the held-out test subset. We repeated the best model on a naive image-level split and measured with Grad-CAM "
    "how much of each explanation map lies inside the head and in the image border. {A:leak.share}% of the official "
    "test images are copies of training images. On the clean split, ViT-B/16 reached a test macro-F1 of "
    "{R:vit.macro_f1}, EfficientNet-B0 {R:eff.macro_f1} and ResNet50 {R:res.macro_f1}; the margins lie within "
    "single-run bootstrap intervals, while EfficientNet-B0 was {R:ratio.vit.eff.cpu} times faster than ViT-B/16 on "
    "a CPU. The naive split changed macro-F1 by only {R:rq3.diff.macro_f1} points, yet all {R:rq3.group.n} leaked "
    "test images were classified correctly. The CNN Grad-CAM maps placed {R:gc.eff.head}–{R:gc.res.head} of their "
    "mass inside the head (uniform map: {R:gc.headarea}) and {R:gc.res.border}–{R:gc.eff.border} in the border, for "
    "correct and incorrect predictions alike; ViT-B/16 maps stayed at the chance level with both Grad-CAM and "
    "attention rollout. With leakage controlled, the three model families differ by at most {R:diff.vit.res.f1} in "
    "mean macro-F1 but by more than an order of magnitude in compute, and the CNNs show no sign of a border or "
    "padding shortcut.")
KEYWORDS = ("brain tumor classification, MRI, data leakage, vision transformer, EfficientNet, Grad-CAM, "
            "shortcut learning")

BLOCKS = [
    ("h1", "Introduction"),
    ("p", "Automatic classification of brain tumors from MRI is a standard application of transfer learning. After "
          "early work on the three-class Figshare collection {cite:cheng2015,swati2019,rehman2020,badza2020}, "
          "four-class collections with an additional no-tumor class were published on Kaggle "
          "{cite:bhuvaji2020,nickparvar2021}, and recent studies report 96–99% accuracy on them with CNNs and Vision "
          "Transformers (ViTs) {cite:reddy2024,disci2025,cakmak2025}. On the dataset studied here, a 2025 study "
          "reported 98.73% with an image-level split and no duplicate removal {cite:rasheed2025}."),
    ("p", "Such numbers depend on the independence of the test images. Wallis and Buvat {cite:wallis2022} showed that "
          "a widely used brain tumor MRI dataset can be classified without tumor information, and Vangala et al. "
          "{cite:vangala2026} found close training duplicates for 28.8% of the test images of a public corpus. "
          "Explanation maps such as Grad-CAM {cite:selvaraju2017} are frequently shown, but rarely used to *test* "
          "whether a model relies on such artefacts, and saliency methods themselves need sanity checks "
          "{cite:adebayo2018}."),
    ("p", "We address four research questions on the *Brain Tumor Classification (MRI)* dataset {cite:bhuvaji2020}: "
          "**RQ1** how much of the dataset and of its official test folder is duplicated; **RQ2** how ResNet50, "
          "EfficientNet-B0 and ViT-B/16 compare in macro-F1, errors and cost on a leakage-free split; **RQ3** how "
          "much a naive image-level split inflates the score; and **RQ4** whether the models’ explanations lie on "
          "the head or on borders and padding. Hypotheses for RQ2 and RQ3 were fixed before training: **H2a** "
          "ViT-B/16 (ImageNet-1k pretraining only) does not beat the CNNs beyond seed variation; **H2b** "
          "glioma↔meningioma is the most frequent confusion; **H2c** EfficientNet-B0 lies within the confidence "
          "interval of the best model at a fraction of its cost; **H3** a naive split gives a clearly higher score, "
          "concentrated on duplicated images."),
    ("p", "*Contributions:* (i) a per-file audit and a de-duplicated, group-aware split of the dataset; (ii) a "
          "controlled three-model comparison with seeds, bootstrap intervals, paired tests and cost; (iii) a "
          "measurement of the inflation from a naive split, separated by duplicate status; (iv) a quantitative "
          "Grad-CAM shortcut test with sanity checks and a second method for the ViT; (v) open code and an "
          "application that reproduce every reported number."),

    ("h1", "Materials and Methods"),
    ("h2", "Dataset and Audit"),
    ("p", "The dataset {cite:bhuvaji2020} has {A:files} greyscale JPEG slices in `Training` ({A:n.training}) and "
          "`Testing` ({A:n.testing}) folders, without patient identifiers. All image pairs were compared with a "
          "64-bit perceptual hash and the correlation of 64×64 thumbnails; *duplicates* (identical pixels, or "
          "correlation ≥ 0.98 and hash distance ≤ 2) and *same-scan neighbours* (correlation ≥ 0.90, distance ≤ 6; "
          "adjacent slices) were confirmed visually."),
    ("h2", "Split and Preprocessing"),
    ("p", "The folders were merged, one file was kept per duplicate cluster, and same-scan neighbours were grouped; "
          "the {A:groups} groups of the remaining {A:clean} images were split 70/15/15, stratified by class, with "
          "seed 42 ({R:n.train} / {R:n.val} / {R:n.test} images). Preprocessing: head crop (largest connected "
          "component above grey level 15, 3% margin), zero-padding to a square, resizing to 224×224, three "
          "channels and ImageNet normalisation. Augmentation (training only): flip, rotation ±15°, zoom ±10%, "
          "translation ±5%, contrast and brightness jitter."),
    ("h2", "Models and Training"),
    ("p", "We used the torchvision ResNet50 {cite:he2016}, EfficientNet-B0 {cite:tan2019} and ViT-B/16 "
          "{cite:dosovitskiy2021}, all with ImageNet-1k weights, a new 4-way linear head and full fine-tuning. The "
          "loss was class-weighted cross-entropy with *w*_{c} = *N*/(*K n*_{c}), which makes the risk the average "
          "of the per-class mean losses. Optimiser AdamW (learning rate 10^{−4}, weight decay 10^{−4}; ViT 5·10^{−5} "
          "and 0.05), 2 warm-up epochs and cosine decay, batch 32, at most 30 epochs, early stopping on validation "
          "macro-F1 (patience 5), mixed precision, seeds 42, 43 and 44. No hyper-parameters were tuned; every "
          "choice was fixed on the validation subset before testing, and each final run was evaluated once on the "
          "test subset by a script that refuses a second evaluation and logs every evaluation."),
    ("h2", "Evaluation"),
    ("p", "The primary metric is macro-F1 on the {R:n.test} test images; we also report accuracy, per-class recall "
          "and F1, macro ROC-AUC and PR-AUC. Uncertainty: 95% percentile bootstrap intervals (2,000 resamples) per "
          "run {cite:efron1979} and exact McNemar tests between models with the same seed "
          "{cite:mcnemar1947,dietterich1998}. Cost: parameters, multiply–accumulate operations, CPU and GPU latency "
          "for one image."),
    ("h2", "Naive Split (RQ3)"),
    ("p", "The model with the best mean validation macro-F1 (EfficientNet-B0) was retrained with the identical "
          "protocol on a naive image-level random split of all {A:files} files (duplicates included), and its test "
          "images were grouped by whether they have a copy or a same-scan image in the naive training subset."),
    ("h2", "Explainability and Shortcut Metric (RQ4)"),
    ("p", "Grad-CAM {cite:selvaraju2017} weights the activations *A*^{k} of a target layer by the spatially "
          "averaged gradient of the class logit *y*^{c}:"),
    ("eq", "*L*^{c} = ReLU(Σ_{k} *α*_{k}^{c} *A*^{k}),", "eq:cam"),
    ("eq", "*α*_{k}^{c} = (1/*hw*) Σ_{i,j} ∂*y*^{c} / ∂*A*^{k}_{ij},", "eq:alpha"),
    ("pn", "where *h*×*w* is the spatial size of the layer; the map is upsampled to 224×224. Target layers: "
           "`layer4[-1]` (ResNet50), `features[-1]` (EfficientNet-B0) and, for ViT-B/16, the LayerNorm before the "
           "last self-attention with the 196 patch tokens reshaped to 14×14. Attention rollout {cite:abnar2020} "
           "served as a gradient-free second method for ViT-B/16. For each model, the checkpoint of the seed with "
           "the best validation macro-F1 explained all test images for their logged predicted class."),
    ("p", "Without tumor masks we measured where the maps put their mass: the *head share* (fraction of the map "
          "inside the head mask, preprocessed pixel > 15) and the *border share* (fraction in the outer 10% frame), "
          "compared with the area fractions a uniform map would give. Sanity checks: correlation with the map of "
          "the second most likely class, correlation with the map of a randomly initialised network "
          "{cite:adebayo2018}, and determinism."),

    ("h1", "Results"),
    ("h2", "Dataset Audit (RQ1)"),
    ("p", "{A:dup.redundant} of the {A:files} files ({A:dup.share}%) are redundant copies; {A:leak.n} of the "
          "{A:leak.of} official test files ({A:leak.share}%) also exist in the training folder, including all "
          "{A:leak.notumor} no-tumor test images, and {A:conflict.word} duplicate clusters carry contradictory "
          "labels. Image width and height alone separate tumor from no-tumor images with {A:size.bacc} balanced "
          "accuracy, a source shortcut that the head crop and padding are designed to remove."),
    ("h2", "Model Comparison (RQ2)"),
    ("p", "ViT-B/16 obtained the best test scores and led in every seed ({ref:tab:perf}); its advantage over "
          "EfficientNet-B0 was {R:diff.vit.eff.f1} in mean macro-F1, smaller than the width of a single run’s "
          "bootstrap interval (e.g. ViT-B/16 seed 42: {R:vit.s42.testf1ci}). Only {R:mc.nsig} of the {R:mc.n} "
          "McNemar tests was significant at 5%, and on validation EfficientNet-B0 ranked first ({R:eff.valf1}). All "
          "models separate the classes almost perfectly in a threshold-free sense (macro ROC-AUC ≥ "
          "{R:res.macro_roc_auc_ovr.min})."),
    ("p", "Glioma↔meningioma was the most frequent confusion for every model ({R:eff.glimenshare}% of the errors of "
          "EfficientNet-B0, {R:vit.glimenshare}% for ViT-B/16; {ref:fig:cm}), much of it from "
          "{R:n.test.testing.gli} glioma images of the official Testing folder. Costs differ far more than accuracy "
          "({ref:fig:cost}): ViT-B/16 needs {R:ratio.vit.eff.gmacs} times the operations of EfficientNet-B0 and "
          "{R:vit.latcpu} ms instead of {R:eff.latcpu} ms per image on a CPU."),
    ("wide", [
        ("table", "tab:perf", "Test performance on the {R:n.test} held-out images, mean ± sd over three seeds",
         latex_table("test_performance")),
        ("fig", "fig:cm", FIG / "fig_confusion.png", 15.5,
         "Test confusion matrices pooled over three seeds per model (share of the true class and count)."),
        ("fig", "fig:cost", FIG / "fig_cost_vs_f1.png", 12.5,
         "Test macro-F1 against compute per image (left) and CPU latency (right), log scale."),
    ]),
    ("h2", "Naive Split (RQ3)"),
    ("p", "On the naive split, {R:rq3.ndup} test images ({R:rq3.dupshare}%) have an exact or near-exact copy in "
          "training. EfficientNet-B0 reached a naive test macro-F1 of {R:rq3.naive.macro_f1} against "
          "{R:rq3.clean.macro_f1} on the clean split ({ref:tab:rq3}), a change of only {R:rq3.diff.macro_f1} points. "
          "Within the naive test subset, however, every one of the {R:rq3.group.n} images with a related image in "
          "training was classified correctly, and all errors fell on images without one."),
    ("table", "tab:rq3", "The same model and protocol on the clean split and on a naive image-level split",
     latex_table("rq3")),
    ("h2", "Explainability (RQ4)"),
    ("p", "The sanity checks passed for all models: maps for the predicted and the second class were nearly "
          "uncorrelated (mean *r* = {R:gc.eff.corr2}, {R:gc.res.corr2} and {R:gc.vit.corr2} for EfficientNet-B0, "
          "ResNet50 and ViT-B/16), maps of randomly initialised networks were unrelated to the trained ones "
          "(*r* = {R:gc.eff.corrrnd}, {R:gc.res.corrrnd}, {R:gc.vit.corrrnd}), and repeated computations were "
          "identical. {ref:tab:xai} gives the shortcut metric. The CNN maps lie on the head ({R:gc.eff.head} and "
          "{R:gc.res.head} of the mass vs. {R:gc.headarea} for a uniform map) and rarely on the border "
          "({R:gc.eff.border}, {R:gc.res.border} vs. {R:gc.borderarea}); correct and incorrect predictions do not "
          "differ (Mann–Whitney *p* = {R:gc.eff.mwp} and {R:gc.res.mwp})."),
    ("wide", [
        ("table", "tab:xai", "Share of the explanation mass inside the head and in the 10% border frame "
                             "({R:n.test} test images; mean ± sd, and means for correct / incorrect predictions) "
                             "and sanity correlations", latex_table("gradcam")),
    ]),
    ("p", "On the {R:gc.ntesting} hard Testing-folder images the head share was even higher "
          "({R:gc.eff.head.testing}, {R:gc.res.head.testing}), and the maps of the misclassified gliomas lie on "
          "the lesion ({ref:fig:compare}). ViT-B/16 maps put {R:gc.vit.head} of their mass on the head and "
          "{R:gc.vit.border} on the border, i.e. at the chance level; attention rollout gave {R:gc.roll.head} and "
          "{R:gc.roll.border}, although its maps were uncorrelated with the Grad-CAM maps of the same images "
          "(mean *r* = {R:gc.roll.corr})."),
    ("fig", "fig:compare", GC / "gradcam_compare.png", 7.6,
     "Grad-CAM of the three models on the same test images: one correctly classified image per class and the two "
     "most confident errors shared by all models (red: wrong prediction)."),

    ("h1", "Discussion"),
    ("p", "*Principal findings.* Once duplicates are removed and the test subset is used once, three very different "
          "architectures end up within {R:diff.vit.res.f1} of each other in mean macro-F1, and the residual errors "
          "concentrate on the same data problems: glioma/meningioma/pituitary distinctions and a group of "
          "Testing-folder glioma images from a different source, possibly mislabelled {cite:nickparvar2021}. The "
          "decisive difference is cost. This supports deploying the efficient CNN, as done in our application."),
    ("p", "*Hypotheses.* H2a is not supported: ViT-B/16 led in every seed by more than the seed standard "
          "deviation, plausibly because the torchvision weights were trained with the data-efficient DeiT recipe "
          "{cite:touvron2021}; but its advantage lies within the bootstrap intervals and reached significance in "
          "only {R:mc.nsig} of {R:mc.n} paired tests. H2b is supported, with the qualification that a large share "
          "of these confusions stems from the Testing-folder gliomas. H2c is supported: EfficientNet-B0’s mean "
          "macro-F1 lies inside the bootstrap interval of {R:h2c.eff.inside} of the three ViT runs. H3 is partly "
          "supported: the leakage is fully exploited at the image level, but the headline difference is small "
          "because the model is near the ceiling and the naive test subset contains more hard Testing-folder "
          "images."),
    ("p", "*Explainability.* For the CNNs the explanations argue against a border or padding shortcut, the main "
          "risk identified by the audit; the crop-and-pad preprocessing appears to have removed it. The CNN errors "
          "are not associated with off-head attention: the models look at the lesion and still confuse classes. "
          "For ViT-B/16, two independent methods spread the mass at the chance level. Since black background "
          "patches carry no class information, this more likely reflects the known tendency of ViTs to route "
          "global information through low-information background tokens {cite:darcet2024} than a shortcut; "
          "explanation maps alone cannot decide this, and an interventional test is needed."),
    ("p", "*Relation to the literature.* Our scores are a few points below the 98–99% often reported on these "
          "collections {cite:rasheed2025,reddy2024}. Given that two thirds of the official test images of this "
          "dataset are training copies, and that leaked images were all classified correctly in our naive-split "
          "experiment, part of that gap is plausibly due to the evaluation protocol rather than to model quality."),
    ("p", "*Limitations.* Without patient identifiers, group-aware splitting cannot link different-looking slices "
          "of one patient, so all results are an upper bound on patient-level performance. The validation and test "
          "subsets have about {R:n.test} images each, too few to rank models one point apart. RQ3 used one seed. "
          "No hyper-parameters were tuned. Without tumor masks the localisation of the maps was judged visually, "
          "and Grad-CAM maps are coarse. Labels were used as distributed, and only one public dataset of 2D slices "
          "was studied."),

    ("h5", "Conclusion"),
    ("p", "On a leakage-free split of a public brain tumor MRI dataset, ResNet50, EfficientNet-B0 and ViT-B/16 "
          "differ by at most {R:diff.vit.res.f1} in mean macro-F1 but by more than an order of magnitude in compute; "
          "EfficientNet-B0 is the best trade-off. A naive split inflates the score through leaked images that a "
          "headline number does not reveal. Grad-CAM, used as a quantitative test with sanity checks, shows that "
          "the CNNs base their decisions on the head and not on borders or padding, while transformer explanations "
          "remain inconclusive. We recommend that studies on these collections report a duplicate audit and a "
          "quantitative explanation check alongside accuracy."),
    ("p", "*Data and code availability.* Dataset: {cite:bhuvaji2020} (Kaggle). Code, split file, results, figures "
          "and the Gradio application: https://github.com/BoburJm/brain-tumor-mri; checkpoints: release "
          "`checkpoints-v1` of the same repository."),
    ("h5", "References"),
    ("refs",),
]


# ----------------------------------------------------------------------------------------- template
def make_template(example, out=TEMPLATE):
    """Keep only the styles, numbering and theme of an IEEE-template paper: body, headers, footers, images
    and personal metadata are removed."""
    d = docx.Document(str(example))
    body = d.element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)
    final = body.find(qn("w:sectPr"))
    for el in list(final):
        if el.tag in (qn("w:headerReference"), qn("w:footerReference"), qn("w:titlePg")):
            final.remove(el)
    part = d.part
    for rid, rel in list(part.rels.items()):
        if rel.reltype in (RT.HEADER, RT.FOOTER, RT.IMAGE, RT.OLE_OBJECT, RT.HYPERLINK):
            part.drop_rel(rid)
    cp = d.core_properties
    cp.author, cp.last_modified_by, cp.title, cp.subject, cp.keywords, cp.comments = "", "", "", "", "", ""
    cp.revision = 1
    cp.created = cp.modified = datetime(2026, 12, 9)
    cp.last_printed = datetime(2026, 12, 9)
    d.add_paragraph("", style="Normal")
    d.save(str(out))
    # docProps/app.xml keeps the example's hyperlink list and company: replace it with a minimal one
    tmp = out.with_suffix(".tmp")
    app = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Properties xmlns="http://schemas.openxmlformats'
           '.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/'
           '2006/docPropsVTypes"><Application>Microsoft Office Word</Application></Properties>')
    with zipfile.ZipFile(out) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = app.encode("utf-8") if item.filename == "docProps/app.xml" else zin.read(item.filename)
            zout.writestr(item, data)
    tmp.replace(out)
    print("template written:", out)


# ----------------------------------------------------------------------------------------- builder
class Paper:
    def __init__(self):
        self.d = docx.Document(str(TEMPLATE))
        body = self.d.element.body
        for child in list(body):
            if child.tag != qn("w:sectPr"):
                body.remove(child)
        self.body = body
        self.cites = {}
        self.labels = {}
        self._number_labels()

    # --- labels, citations, inline markup
    def _number_labels(self):
        fig = tab = eq = 0
        roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]

        def visit(block):
            nonlocal fig, tab, eq
            if block[0] == "fig":
                fig += 1
                self.labels[block[1]] = f"Fig. {fig}"
            elif block[0] == "table":
                tab += 1
                self.labels[block[1]] = f"Table {roman[tab - 1]}"
            elif block[0] == "eq":
                eq += 1
                self.labels[block[2]] = f"({eq})"
            elif block[0] == "wide":
                for b in block[1]:
                    visit(b)

        for b in BLOCKS:
            visit(b)

    def cite(self, keys):
        nums = []
        for k in keys.split(","):
            k = k.strip()
            if k not in BIB:
                raise KeyError(f"unknown citation {k}")
            nums.append(self.cites.setdefault(k, len(self.cites) + 1))
        nums = sorted(set(nums))
        groups, start = [], nums[0]
        for a, b in zip(nums, nums[1:] + [None]):
            if b != a + 1:
                groups.append((start, a))
                start = b
        parts = [f"[{s}]–[{e}]" if e - s >= 2 else (f"[{s}], [{e}]" if e > s else f"[{s}]") for s, e in groups]
        return ", ".join(parts)

    def expand(self, text):
        text = re.sub(r"\{R:([^}]+)\}", lambda m: R(m.group(1)), text)
        text = re.sub(r"\{A:([^}]+)\}", lambda m: A(m.group(1)), text)
        text = re.sub(r"\{cite:([^}]+)\}", lambda m: self.cite(m.group(1)), text)
        text = re.sub(r"\{ref:([^}]+)\}", lambda m: self.labels[m.group(1)], text)
        return text

    TOKEN = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+`|\^\{[^}]*\}|_\{[^}]*\})")

    def runs(self, par, text, size=None, font=None):
        for part in self.TOKEN.split(self.expand(text)):
            if not part:
                continue
            if part.startswith("**"):
                r = par.add_run(part[2:-2])
                r.bold = True
            elif part.startswith("*"):
                r = par.add_run(part[1:-1])
                r.italic = True
            elif part.startswith("`"):
                r = par.add_run(part[1:-1])
                r.font.name = "Courier New"
                r.font.size = Pt(9 if size is None else size - 1)
            elif part.startswith("^{"):
                r = par.add_run(part[2:-1])
                r.font.superscript = True
            elif part.startswith("_{"):
                r = par.add_run(part[2:-1])
                r.font.subscript = True
            else:
                r = par.add_run(part)
            if size and not part.startswith("`"):
                r.font.size = Pt(size)
            if font:
                r.font.name = font
        return par

    # --- sections
    @staticmethod
    def sect(cols, top=TOP, first=False):
        s = OxmlElement("w:sectPr")
        if not first:
            t = OxmlElement("w:type")
            t.set(qn("w:val"), "continuous")
            s.append(t)
        sz = OxmlElement("w:pgSz")
        sz.set(qn("w:w"), str(PAGE["w"]))
        sz.set(qn("w:h"), str(PAGE["h"]))
        sz.set(qn("w:code"), "9")
        s.append(sz)
        mar = OxmlElement("w:pgMar")
        for k, v in dict(top=top, right=RIGHT, bottom=BOTTOM, left=LEFT, header=720, footer=720, gutter=0).items():
            mar.set(qn(f"w:{k}"), str(v))
        s.append(mar)
        c = OxmlElement("w:cols")
        if cols > 1:
            c.set(qn("w:num"), str(cols))
        c.set(qn("w:space"), str(COL_SPACE if cols > 1 else 720))
        s.append(c)
        g = OxmlElement("w:docGrid")
        g.set(qn("w:linePitch"), "360")
        s.append(g)
        return s

    def end_section(self, par, cols, **kw):
        par._p.get_or_add_pPr().append(self.sect(cols, **kw))

    def last_par(self):
        return self.d.paragraphs[-1]

    def spacer(self):
        p = self.d.add_paragraph(style="Normal")
        p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(0)
        r = p.add_run("")
        r.font.size = Pt(2)
        p.paragraph_format.line_spacing = Pt(2)
        return p

    # --- blocks
    def title_and_authors(self):
        t = self.d.add_paragraph(style="paper title")
        t.add_run(TITLE).italic = True
        self.end_section(t, 1, top=FIRST_TOP, first=True)
        sup = supervisor()  # optional second author block (docs/03_stage3/meta.tex)
        cols = [(AUTHOR, [GROUP, UNIVERSITY, "Tashkent, Uzbekistan"], EMAIL)]
        if sup:
            cols.append((sup, ["Scientific supervisor", UNIVERSITY, "Tashkent, Uzbekistan"], None))
        last = None
        for i, (name, lines, email) in enumerate(cols):
            p = self.d.add_paragraph(style="Author")
            p.paragraph_format.space_before = Pt(6 if i == 0 else 0)
            p.paragraph_format.space_after = Pt(0)
            if i > 0:  # start the next author at the top of the next column
                p.add_run().add_break(WD_BREAK.COLUMN)
            p.add_run(name).font.size = Pt(9)
            for line in lines:
                last = self.d.add_paragraph(style="Affiliation")
                last.add_run(line).font.size = Pt(9)
            if email:
                last = self.d.add_paragraph(style="Author")
                last.paragraph_format.space_before = last.paragraph_format.space_after = Pt(0)
                last.add_run("email: " + email).font.size = Pt(9)
        last.paragraph_format.space_after = Pt(12)
        self.end_section(last, len(cols), top=FIRST_TOP)

    def abstract(self):
        p = self.d.add_paragraph(style="Abstract")
        p.add_run("Abstract").italic = True
        p.add_run("—")
        self.runs(p, ABSTRACT)
        k = self.d.add_paragraph(style="Keywords")
        k.add_run("Keywords—")
        self.runs(k, KEYWORDS)

    def heading(self, kind, text):
        style = {"h1": "Heading 1", "h2": "Heading 2", "h5": "Heading 5"}[kind]
        self.d.add_paragraph(text, style=style)

    def para(self, text, indent=True):
        p = self.d.add_paragraph(style="Body Text")
        if not indent:
            p.paragraph_format.first_line_indent = Cm(0)
        return self.runs(p, text)

    def equation(self, text, label):
        p = self.d.add_paragraph(style="equation")
        ts = p.paragraph_format.tab_stops
        ts.add_tab_stop(Twips(2520), WD_TAB_ALIGNMENT.CLEAR)
        ts.add_tab_stop(Twips(5040), WD_TAB_ALIGNMENT.CLEAR)
        ts.add_tab_stop(Twips(COL_W // 2), WD_TAB_ALIGNMENT.CENTER)
        ts.add_tab_stop(Twips(COL_W), WD_TAB_ALIGNMENT.RIGHT)
        p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(4)
        p.add_run("\t")
        self.runs(p, text, font="Times New Roman")
        p.add_run("\t" + self.labels[label]).font.name = "Times New Roman"

    def figure(self, path, width_cm, caption, wide=False):
        avail = (TEXT_W if wide else COL_W) / 567.0
        width = min(width_cm or avail, avail)
        p = self.d.add_paragraph(style="Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(6)
        p.add_run().add_picture(str(path), width=Cm(width))
        c = self.d.add_paragraph(style="figure caption")
        self.runs(c, caption)
        c.paragraph_format.space_after = Pt(8)
        return c

    @staticmethod
    def _borders(table):
        tblPr = table._tbl.tblPr
        b = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), "single")
            e.set(qn("w:sz"), "4")
            e.set(qn("w:space"), "0")
            e.set(qn("w:color"), "000000")
            b.append(e)
        tblPr.append(b)
        mar = OxmlElement("w:tblCellMar")
        for edge in ("left", "right"):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:w"), "57")
            e.set(qn("w:type"), "dxa")
            mar.append(e)
        tblPr.append(mar)

    def table(self, caption, rows, wide=False):
        cap = self.d.add_paragraph(style="table head")
        self.runs(cap, caption)
        cap.paragraph_format.keep_with_next = True
        cap.paragraph_format.space_before = Pt(6)
        ncol = len(rows[0])
        t = self.d.add_table(rows=len(rows), cols=ncol)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        self._borders(t)
        avail = (TEXT_W if wide else COL_W) / 567.0 - 0.1
        need = [max(len(r[j]) for r in rows[1:]) * 0.16 + 0.3 for j in range(ncol)]
        head = [max([len(w) for w in rows[0][j].split()] or [0]) * 0.19 + 0.3 for j in range(ncol)]
        widths = [max(a, b, 0.8) for a, b in zip(need, head)]
        scale = min(1.0, avail / sum(widths))
        widths = [w * scale for w in widths]
        for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(int(w * 567)))
        for i, row in enumerate(rows):
            for j, text in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Cm(widths[j])
                p = cell.paragraphs[0]
                p.style = self.d.styles["table col head" if i == 0 else "table copy"]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.keep_with_next = i < len(rows) - 1  # keep the table in one column
                self.runs(p, text, size=8)
                if i == 0:
                    for r in p.runs:
                        r.bold = True
        return t

    def references(self):
        for key, num in sorted(self.cites.items(), key=lambda kv: kv[1]):
            p = self.d.add_paragraph(style="references")
            self.runs(p, BIB[key])
        unused = sorted(set(BIB) - set(self.cites))
        if unused:
            print("WARNING: uncited references:", unused)

    def block(self, b, wide=False):
        kind = b[0]
        if kind in ("h1", "h2", "h5"):
            self.heading(kind, b[1])
        elif kind == "p":
            self.para(b[1])
        elif kind == "pn":
            self.para(b[1], indent=False)
        elif kind == "eq":
            self.equation(b[1], b[2])
        elif kind == "fig":
            return self.figure(b[2], b[3], b[4], wide=wide)
        elif kind == "table":
            self.table(b[2], b[3], wide=wide)
            return None
        elif kind == "refs":
            self.references()
        elif kind == "wide":
            # end the running two-column section, put the content across the page, return to two columns
            self.end_section(self.last_par(), 2)
            last = None
            for sub in b[1]:
                last = self.block(sub, wide=True)
            if last is None:
                last = self.spacer()
            self.end_section(last, 1)

    def build(self):
        self.title_and_authors()
        self.abstract()
        for b in BLOCKS:
            self.block(b)
        # end the two-column body with a continuous break so that the last page's columns are balanced
        self.end_section(self.last_par(), 2)
        final = self.body.find(qn("w:sectPr"))
        self.body.replace(final, self.sect(1))
        cp = self.d.core_properties
        cp.title, cp.author, cp.last_modified_by = TITLE, AUTHOR, AUTHOR
        cp.keywords, cp.subject, cp.comments = KEYWORDS, "Stage 3 scientific paper", ""
        cp.created = cp.modified = datetime.now().replace(microsecond=0)
        self.d.save(str(OUT))
        print("written", OUT, "| citations:", len(self.cites), "| figures/tables/equations:", len(self.labels))
        if missing():
            print("WARNING: missing number keys:", missing())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-template", metavar="EXAMPLE_DOCX")
    ap.add_argument("--pdf", action="store_true", help="export paper.pdf with Microsoft Word")
    args = ap.parse_args()
    if args.make_template:
        make_template(Path(args.make_template))
        return
    Paper().build()
    if args.pdf:
        print("PDF:", export_pdf(OUT))


if __name__ == "__main__":
    main()
