# Stage 3 — task (from the assignment, pages 6–9)

**Objective:** a complete working Computer Vision application, the project on GitHub with all
required files, a scientific paper based on the experimental results, and a defense with a live demo.
Total 15 points: application + GitHub 5 · final report + paper 5 · presentation + defense 5.

## Task 1 — Working application (Gradio or Streamlit)
Must:
- let the user upload an image or select an input sample;
- preprocess the input (the SAME preprocessing as training);
- predict with the selected trained model;
- show predicted class and confidence / probabilities;
- show a Grad-CAM heatmap (or another explainability visualisation);
- have a clear, user-friendly interface;
- handle invalid inputs and common runtime errors.
Details: `app_spec.md`, `gradcam_spec.md`.

## Task 2 — GitHub repository (public or instructor-accessible)
1. Complete source code and application files
2. `requirements.txt`
3. `README.md`: project, dataset, installation, execution, model selection, expected outputs
4. Training and evaluation scripts for all three models
5. Final report (PDF)
6. Scientific paper based on the actual experimental results
7. Final presentation (PPTX or PDF)
8. Experimental results, evaluation graphs, explainability visualisations
9. Dataset link and instructions for obtaining it (respect the license)
Do NOT upload the dataset, private images, credentials or large checkpoints; store checkpoints
externally (GitHub Releases / Hugging Face Hub / Google Drive) or with Git LFS and document access.
Details: `github_checklist.md`.

## Task 3 — Final report and scientific paper (both required)
- **Final report:** full development process, dataset preparation, model implementation, comparison
  of the three models, application architecture, results, limitations. Outline: `report_outline.md`.
- **Scientific paper:** research question, methodology, experimental results, discussion,
  explainability analysis, conclusions, academic format. Outline: `paper_outline.md`.
- All metrics and conclusions must come from the actual experiments.

## Task 4 — Final presentation (recommended 15 slides) and live demo
Outline: `presentation_outline.md`.

## Task 5 — Defense
1. Present the project and research objectives.
2. Demo the app on an example image.
3. Explain how the app loads the model and produces predictions.
4. Compare the three trained models.
5. Explain at least 2 correct and 2 incorrect predictions with heatmaps.
6. Open the GitHub repo and explain its structure.
7. Install from `requirements.txt` and run the app following the README.
8. Answer technical and research questions.
Preparation: `defense_prep.md`.

**Complete only when:** the app works, the repo has all required files, report and paper are
submitted, and the project is presented and defended.
