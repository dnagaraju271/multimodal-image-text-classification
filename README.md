# Multimodal Image and Text Classification

Seven-class, multi-label object classification from photos and their captions, comparing an image CNN, a caption RNN and their fusion.

- **Live demo:** [runs in your browser, no server needed](https://dnagaraju271.github.io/projects/multimodal-classification/live/)
- **Project page:** [dnagaraju271.github.io/projects/multimodal-classification](https://dnagaraju271.github.io/projects/multimodal-classification/)
- **Full report:** [docs/Multimodal_Classification_Report.pdf](docs/Multimodal_Classification_Report.pdf)

This project tests whether combining a photo with its caption classifies objects better than either source alone. Three models are compared on a seven-class, multi-label subset of MS COCO 2017 (bicycle, bird, bus, cat, dog, horse, motorcycle):

1. **Image-only:** EfficientNetB0 pretrained on ImageNet, top 30 layers fine-tuned.
2. **Text-only:** Word2Vec embeddings trained on the training captions, followed by a bidirectional GRU.
3. **Fusion:** both encodings concatenated and passed through three fully connected layers, trained in two stages.

![The live demo classifying a photo of horses and a bus that has a misleading caption](docs/figures/live_demo.png)

*The live demo with a deliberately misleading caption. The image model finds the horse and the bus; the text model is fooled into "motorcycle" at 98%. Try it at the link above.*

![Fusion model architecture](docs/figures/fusion_architecture.png)

## Results

Version 1, held-out evaluation on 750 official COCO val2017 images, used once, after all model selection was done on train2017 (these files are kept under the Git tag `seven-class-v1`):

| Model | Macro-F1 | Micro-F1 | mAP | Exact match |
|---|---:|---:|---:|---:|
| Image-only (EfficientNetB0) | 0.750 | 0.742 | 0.854 | 0.559 |
| Text-only (BiGRU + Word2Vec) | 0.856 | 0.843 | 0.929 | 0.743 |
| Fusion (two-stage) | **0.858** | **0.845** | **0.931** | **0.745** |

- **With complete captions, fusion and text are statistically tied.** The 95% bootstrap interval for the macro-F1 difference is −0.010 to +0.014. Both beat the image model by about 0.11.
- **Fusion is robust when captions fail.** With class words removed from the captions, text-only falls to 0.524 macro-F1 and fusion keeps 0.728. With no caption, text-only drops to 0.047 and fusion keeps 0.735.
- **Training strategy matters most.** Trained end to end, fusion overfits through its image branch and scores 0.757 in cross-validation, below text alone. Pretraining each branch first raises it to 0.858.

![F1 per class on val2017 for the three models](docs/figures/per_class_f1_val2017.png)

![Macro-F1 of the three models with original captions, class words removed and no caption](docs/figures/caption_robustness_val2017.png)

### Real-world test on unseen photos

To check how the image model works outside COCO, it was run on the PASCAL VOC 2007 test set: real photos from a different collection and annotation effort, never used in training or selection. VOC has no captions, so this tests the image path.

| Photos | Result |
|---|---|
| 1,958 photos with at least one of the seven classes | Macro-F1 **0.855**, mAP **0.960**, 95% of the classes present found |
| 2,994 photos with none of the seven classes | A false label on **95%** of them; the highest score still separates the two groups with AUROC 0.93 |

The second row was the main limitation of version 1: every training image contained at least one class, so the model never learned to answer "none". A narrated demo video of version 1 (1 min 45 s) is in [docs/linkedin/](docs/linkedin/).

### Update: training with photos that contain none of the classes

The models were retrained with 2,000 extra train2017 photos that contain none of the seven classes, each with its own captions. Everything else stayed the same. The class weights are still counted on photos that contain a class. Per-class thresholds were chosen on the early-stopping split of train2017, never on a test set.

| Test | Version 1 | Updated, threshold 0.5 | Updated, tuned thresholds |
|---|---:|---:|---:|
| VOC 2007: false labels on 2,994 photos without a class (image model) | 95.3% | 42.3% | **27.3%** |
| VOC 2007: macro-F1 on 1,958 photos with a class (image model) | 0.855 | 0.862 | **0.868** |
| COCO val2017: false labels on 500 photos without a class (image / text / fusion) | not measured | 29.6% / 20.8% / 20.0% | 23.0% / 9.8% / 12.0% |
| COCO val2017: macro-F1 on the 750 photos with a class (image / text / fusion) | 0.750 / 0.856 / 0.858 | 0.752 / 0.844 / 0.845 | |

False labels drop sharply, while scores on photos that contain a class stay about the same. The files in [results/](results/) now hold the updated run, and [results/real_world/voc2007_results.json](results/real_world/voc2007_results.json) holds its VOC test (script: [scripts/eval_voc2007.py](scripts/eval_voc2007.py)). The live demo still runs version 1 and will be updated to these models.

An 80-class version (all COCO object types) was also trained as a scaling experiment. It is kept on the branch [`eighty-classes`](../../tree/eighty-classes): COCO val2017 mAP 0.647 for the image model, and VOC 2007 macro-F1 0.666 on its 20 classes.

### Model selection

Cross-validation on train2017 chose the image backbone and the text encoder before any test-set evaluation:

![Cross-validated macro-F1 of the CNN backbones and text encoders](docs/figures/model_selection_cv.png)

Per-class metrics: [results/per_class_metrics.csv](results/per_class_metrics.csv). Bootstrap intervals and the caption-robustness test: [results/analysis.md](results/analysis.md). Every cross-validation run: [results/experiments/](results/experiments/).

### Design decisions

- **Sigmoid outputs, not softmax.** One image can contain several of the seven classes. Softmax would force the class scores to compete as mutually exclusive alternatives, so each class gets an independent sigmoid and a 0.5 threshold.
- **BiGRU with Word2Vec for text.** A BiGRU and a BiLSTM were both cross-validated, each with learned and with Word2Vec embeddings. The BiGRU with Word2Vec scored best: 0.852 macro-F1, against 0.830 for the BiLSTM with Word2Vec.
- **Two-stage fusion training.** Each branch is trained on its own first, then the fusion head, which avoids the image branch overfitting before the text branch has learned.

### Reading a live prediction

The main answer to "what is in this image?" is the **image-only prediction**, which never sees the caption. A caption is optional. When one is given, the text-only and fusion models also run, and the differences between the three show what each modality contributes. A wrong caption can mislead the text and fusion models but never the image model. The models only recognise the seven classes listed above.

## Repository layout

| Path | Contents |
|---|---|
| `src/config.py` | Classes, paths, image size, sequence length |
| `src/data_pipeline.py` | COCO annotation processing, stratified sampling, tf.data pipelines |
| `src/models.py` | Image, text and fusion models; backbones; two-stage weight transfer |
| `src/text_embeddings.py` | Word2Vec (gensim) and GloVe embedding matrices |
| `src/features.py` | Caches pooled CNN features for fast experiments |
| `src/experiments_fast.py` | Model comparison, random search, caption robustness, cross-validation |
| `src/train.py`, `src/training.py` | Final training (pixels, fine-tuning) and held-out evaluation |
| `src/analysis.py`, `src/captions.py` | Bootstrap intervals, caption masking and robustness test |
| `src/api/main.py` | FastAPI inference server (image upload with optional caption) |
| `scripts/export_browser.py` | Exports the models for in-browser inference (ONNX encoder and JavaScript heads) |
| `scripts/eval_voc2007.py` | Real-world test on PASCAL VOC 2007 photos, including photos without any of the classes |
| `scripts/check_api.py` | End-to-end API test, including caption independence of the image model |
| `scripts/deploy_huggingface.py` | Uploads models to the private Hugging Face repository and creates a Docker Space (Docker Spaces need a paid plan) |
| `tests/` | 33 automated tests |
| `docs/` | Report (PDF and Markdown source), figures, project status |
| `results/` | Final metrics, analysis and every experiment run |

Trained models are not stored in Git. They live in the private Hugging Face repository `Nagaraju271/multimodal-image-text-classification-model`; the earlier six-class models are kept there under the tag `six-class-v1`.

## Reproducing the results

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python -m src.data_pipeline --max-train-images 3000 --max-val-images 750 --workers 8
python -m src.features --backbones efficientnetb0 resnet50
python -m src.experiments_fast compare
python -m src.experiments_fast search
python -m src.experiments_fast robust
python -m src.experiments_fast cv
python -m src.train --config results/experiments/best_config.json --epochs 12 --fine-tune
python -m src.analysis
```

Each experiment stage saves finished runs as it goes, so an interrupted stage resumes where it stopped. Seeds are fixed: retraining from the same configuration reproduces every metric to four decimals. On a MacBook Air CPU, the full sequence takes about two hours, plus the dataset download.

## Running the demo

**In the browser (the published demo).** `python -m scripts.export_browser` writes `web_model/`: the shared EfficientNet encoder as ONNX (16 MB) and the remaining layers as weights for a JavaScript port (9 MB). The portfolio page runs them with ONNX Runtime Web, and its outputs match Keras to within 2 × 10⁻⁶.

**As a local API.**

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
python -m scripts.check_api
```

Endpoints: `GET /api/health`, `GET /api/models/status`, `GET /api/metrics`, `POST /api/predict` (form fields `file` and optional `caption`).

## Limitations

COCO captions name the object far more reliably than real-world text, which favours the text model. The subset has 3,750 images, so differences under about 0.01 macro-F1 cannot be separated from chance. Training ran on a CPU, which limited fine-tuning. Version 1 was trained only on photos containing at least one of the classes, so on photos with none of them it raised a label 95% of the time; the updated models bring this to 27% (see the update above), but not to zero. Section 10 of the report covers these and the next steps.
