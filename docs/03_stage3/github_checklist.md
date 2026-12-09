# GitHub repository checklist

```
README.md            project, dataset, install, run app, train/evaluate, model selection, outputs, results table, checkpoint links
requirements.txt     pinned enough to install cleanly (torch install note for CUDA vs CPU)
LICENSE              (choose; check dataset license separately)
app/                 Gradio app
src/                 preprocessing, data, models, training, evaluation, explainability
scripts/             train, evaluate, compare, rq3, gradcam, download_checkpoints
configs/             one YAML per model
tests/
data/README.md       dataset link + how to obtain; split CSV (small, OK to commit)
results/             tables, figures, gradcam figures (small PNG/CSV/MD)
docs/                Stage 1/2/3 reports (PDF), paper (PDF), presentations (PDF/PPTX)
notebooks/           optional, only calling scripts
```
- Not committed: dataset images, caches, `*.pt` checkpoints, `.env`, tokens. Check history too.
- Checkpoints: GitHub Release assets or Hugging Face Hub; links + SHA-256 in README.
- README must let a stranger: clone → `pip install -r requirements.txt` → download data and
  checkpoints → run the app → reproduce one test number. Test this in a fresh venv.
- Dataset: link to Kaggle page (Bhuvaji et al., doi:10.34740/KAGGLE/DSV/1183165), license as stated
  on the Kaggle page.
- Repository visibility: public or shared with the instructor.
