# Scientific paper — outline

No format is given in the assignment → ask the instructor; default: IEEE conference template
(two columns, ~6–8 pages), English, LaTeX → PDF.

Working title (adjust to the actual findings):
"Leakage-Controlled Comparison of CNNs and a Vision Transformer for Brain Tumor MRI Classification"

- **Abstract** (≤250 words): problem, leakage finding, method, main numbers, XAI finding.
- **I. Introduction**: high reported accuracies on this public dataset; duplicates/leakage;
  research questions; contributions (audit + clean split; controlled 3-model comparison with
  seeds and CIs; quantified inflation from naive split; Grad-CAM shortcut analysis; open code).
- **II. Related Work**: brain tumor MRI classification (CNNs, transfer learning, ViT); data leakage
  in medical imaging; explainability.
- **III. Materials and Methods**: dataset; de-duplication and group split; preprocessing and
  augmentation; models; loss (short derivation); training; evaluation metrics and statistics;
  Grad-CAM and the inside-head-share metric.
- **IV. Results**: main comparison table; per-class / confusion; cost; RQ3 table; XAI figures and metric.
- **V. Discussion**: what the comparison shows; why leakage inflates; what Grad-CAM shows;
  hypotheses H2a–H3 accepted/rejected; limitations.
- **VI. Conclusion**.
- References (verified only), data and code availability statement (GitHub link, dataset link).
Rule: every number from results files; no claims beyond the experiments.
