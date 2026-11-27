# Data

## Dataset
*Brain Tumor Classification (MRI)* — S. Bhuvaji, A. Kadam, P. Bhumkar, S. Dedge, S. Kanchan, Kaggle, 2020,
doi:10.34740/KAGGLE/DSV/1183165. 3,264 JPEG slices in `Training/` and `Testing/`, four classes
(folders `glioma_tumor`, `meningioma_tumor`, `no_tumor`, `pituitary_tumor`).
- Kaggle: https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri
- GitHub mirror (same files): https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet

The images are not stored here (do not commit them). Paths in the CSV files are relative to
the dataset folder that contains `Training/` and `Testing/`, e.g. `Training/glioma_tumor/gg (1).jpg`.

## Files from Stage 1
| File | Content |
|---|---|
| `splits/split_seed42.csv` | **The** experimental split. 2,824 de-duplicated images; columns `path, label, origin_folder, width, height, dup_id, scan_group, subset` (train / val / test = 1,973 / 426 / 425). Never edit. |
| `metadata/image_metadata_groups.csv` | One row per raw file (3,264): `split` (original folder), `cls`, `path`, size, intensity/quality measures, hashes, `dup_id`, `scan_group`, audit flags. Basis for the RQ3 naive split. |
| `metadata/audit.json` | Duplicate / leakage audit numbers (Report 1 §4.5), incl. split counts. |
| `metadata/eda_stats.json` | EDA numbers (Report 1 §4). |
| `metadata/preprocessing_stats.json` | Effect of the Stage 1 preprocessing on the clean set: median background share after preprocessing 0.371, training mean/std 0.2005 / 0.1871 on [0,1]. A Stage 2 implementation of the preprocessing should reproduce these exactly. |
| `metadata/orientation_sample_labels.csv` | 192 images with a labelled acquisition plane (only 23 of them are in the test subset). Check labels against `docs/01_stage1/orientation_label_check.pdf`. |
