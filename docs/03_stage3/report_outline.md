# Final project report — outline (LaTeX, same style as Reports 1 and 2, PDF)

Title page: "Tashkent University of Information Technologies" / title / "Final Project Report" /
"Bobur Jamoliddinov | Group 210-25 SIR | <date>" (+ supervisor if required). No "Variant 4".

1. Abstract
2. Introduction — problem, objectives, RQ1–RQ4, contributions
3. Related work (condensed from Report 1, updated)
4. Dataset and preparation — audit, duplicates/leakage, clean split, EDA highlights, preprocessing, augmentation (from Report 1)
5. Models and training — architectures, weighted cross-entropy with derivation, configuration table with real hardware/times (from Report 2)
6. Results — comparison table (mean ± sd, 3 seeds), CIs, McNemar, per-class F1, confusion matrices, ROC/PR, learning curves, cost table
7. Effect of the data split (RQ3)
8. Explainability (RQ4) — Grad-CAM method, sanity checks, inside-head share, correct vs incorrect examples
9. Application — architecture diagram (upload → preprocessing → model → softmax + Grad-CAM → UI), model selection rationale, error handling, latency, screenshots
10. Reproducibility and repository — structure, how to run, checkpoint storage
11. Limitations — no patient IDs, single dataset, small test set, 2D slices, Grad-CAM limits, not clinically validated
12. Conclusion and future work
References · Appendix (full hyper-parameters, per-seed results, environment)

Also: replace the hypothetical section of Report 2 by real results (or state clearly in the final
report that Report 2's ranges were pre-registered hypotheses, and whether each held).
