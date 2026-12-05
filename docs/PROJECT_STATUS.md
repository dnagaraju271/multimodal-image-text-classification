# Project status

Last updated: 5 December 2026. Defence in about four weeks.

## Done

| Item | Where |
|---|---|
| Seven-class dataset: 3,000 train2017 + 750 val2017 images, verified | `dataset/processed/manifest.csv` |
| Model selection by 5-fold cross-validation: EfficientNetB0, BiGRU + Word2Vec | `results/experiments/compare.*` |
| Random search of the fusion head (20 trials) | `results/experiments/search_two_stage.*` |
| Two-stage fusion (fixes end-to-end overfitting, +0.10 macro-F1) | `src/models.py`, `src/training.py` |
| Caption-augmentation study (trade-off, not adopted) | `results/experiments/robust.*` |
| Final training and held-out evaluation on val2017 | `results/model_comparison.*`, `results/per_class_metrics.csv` |
| Bootstrap intervals and caption-robustness test | `results/analysis.*` |
| Report with theory, equations and results | `docs/Multimodal_Classification_Report.pdf` |
| API verified end to end (`API CHECK PASSED`) | `scripts/check_api.py` |
| Models in the private Hugging Face repository (six-class kept as tag `six-class-v1`) | `Nagaraju271/multimodal-image-text-classification-model` |
| Live demo running in the browser, no server | portfolio `projects/multimodal-classification/live/` |

## Still to do

- Presentation slides for the defence.
- Update the portfolio project overview page (`projects/multimodal-classification/index.html`), which still describes the six-class version.
- If the project is done in a group of three, as the brief requires, share the report and slides with the group.

## Storage clean-up on 5 December 2026

Removed as unused: 2,717 old six-class images (462 MB), the extracted COCO annotations zip (242 MB), person-keypoint annotations (238 MB), a duplicate model backup (94 MB), Python caches, the pip download cache (1.3 GB) and the Keras weights cache (109 MB).

Kept on purpose: the Python environment `.venv` (needed to run anything), the 3,750 dataset images and their annotations (needed to retrain), cached features `features/` (needed to re-run experiments) and the six-class backup `backups/six_class_20261126`. The Keras cache refills automatically: the ImageNet weights download again (about 110 MB) the next time features are extracted or the models are retrained.
