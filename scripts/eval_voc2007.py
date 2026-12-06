"""Real-world test: the COCO-trained models on PASCAL VOC 2007 test photos.

VOC comes from a different collection and annotation effort than COCO and has no
captions, so this measures the image path on photos the models have never seen:

* photos that contain at least one of the seven classes: image-only and
  fusion-without-caption scores, with the same metrics as the COCO evaluation;
* photos that contain none of them: how often a false label is raised, and how
  well the highest score separates the two groups (AUROC).

Download VOCtest_06-Nov-2007.zip (about 440 MB), unzip it, then run:
    python -m scripts.eval_voc2007 --voc path/to/VOCdevkit/VOC2007
Results go to results/real_world/.
"""
from __future__ import annotations

import argparse
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score

from src.captions import NO_CAPTION
from src.config import CLASSES, IMAGE_SIZE, MODELS, RESULTS, SEQUENCE_LENGTH
from src.metrics import calculate_metrics

VOC_TO_CLASS = {"bicycle": "bicycle", "bird": "bird", "bus": "bus", "cat": "cat",
                "dog": "dog", "horse": "horse", "motorbike": "motorcycle"}


def read_annotations(voc: Path):
    ids = (voc / "ImageSets/Main/test.txt").read_text().split()
    labelled = []
    for image_id in ids:
        names = {o.findtext("name") for o in ET.parse(voc / "Annotations" / f"{image_id}.xml").getroot().iter("object")}
        labelled.append((image_id, sorted(VOC_TO_CLASS[n] for n in names if n in VOC_TO_CLASS)))
    return labelled


def predict(models, vectorizer, paths, batch_size=32):
    def load(path):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        return tf.cast(tf.image.resize(image, IMAGE_SIZE, antialias=True), tf.float32)

    dataset = tf.data.Dataset.from_tensor_slices(paths).map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size)
    no_caption = vectorizer(tf.constant([NO_CAPTION]))
    sigmoid = lambda x: 1 / (1 + np.exp(-np.clip(x, -40, 40)))  # noqa: E731
    out = {"image_only": [], "multimodal_no_caption": []}
    for batch in dataset:
        out["image_only"].append(sigmoid(models["image_only"].predict(batch, verbose=0)))
        tokens = tf.repeat(no_caption, tf.shape(batch)[0], axis=0)
        out["multimodal_no_caption"].append(
            sigmoid(models["multimodal"].predict({"image": batch, "text": tokens}, verbose=0)))
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--voc", type=Path, required=True, help="the VOC2007 folder inside VOCdevkit")
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--out", type=Path, default=RESULTS / "real_world")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = read_annotations(args.voc)
    positives = [(i, labels) for i, labels in rows if labels]
    negatives = [i for i, labels in rows if not labels]
    print(f"{len(rows)} VOC test photos: {len(positives)} with at least one class, {len(negatives)} with none")

    models = {name: tf.keras.models.load_model(args.models / f"{name}.keras", compile=False)
              for name in ("image_only", "multimodal")}
    vocabulary = json.loads((args.models / "text_vocabulary.json").read_text(encoding="utf-8"))
    vectorizer = tf.keras.layers.TextVectorization(output_mode="int", output_sequence_length=SEQUENCE_LENGTH,
                                                   standardize="lower_and_strip_punctuation", vocabulary=vocabulary)

    jpg = lambda i: str(args.voc / "JPEGImages" / f"{i}.jpg")  # noqa: E731
    start = time.time()
    pos = predict(models, vectorizer, [jpg(i) for i, _ in positives])
    neg = predict(models, vectorizer, [jpg(i) for i in negatives])
    seconds = time.time() - start
    y_true = np.array([[c in labels for c in CLASSES] for _, labels in positives], dtype=np.float32)

    report = {
        "dataset": "PASCAL VOC 2007 test",
        "photos_total": len(rows),
        "photos_with_classes": len(positives),
        "photos_without_classes": len(negatives),
        "support": dict(zip(CLASSES, y_true.sum(0).astype(int).tolist())),
        "photos_with_classes_metrics": {name: calculate_metrics(y_true, p) for name, p in pos.items()},
        "photos_without_classes": {},
        "seconds_cpu": round(seconds, 1),
    }
    for name in pos:
        flagged = neg[name] >= 0.5
        any_class = np.r_[np.ones(len(positives)), np.zeros(len(negatives))]
        report["photos_without_classes"][name] = {
            "false_label_rate": float(flagged.any(1).mean()),
            "false_labels_per_class": dict(zip(CLASSES, flagged.sum(0).astype(int).tolist())),
            "auroc_any_class_vs_none": float(roc_auc_score(any_class, np.r_[pos[name].max(1), neg[name].max(1)])),
        }
    (args.out / "voc2007_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    for name, m in report["photos_with_classes_metrics"].items():
        n = report["photos_without_classes"][name]
        print(f"{name:22s} macro-F1 {m['macro_f1']:.3f}  mAP {m['mean_average_precision']:.3f}  "
              f"recall {m['macro_recall']:.3f}  false labels on empty photos {n['false_label_rate']:.1%}  "
              f"AUROC {n['auroc_any_class_vs_none']:.3f}")
    print(f"Saved {args.out / 'voc2007_results.json'}")


if __name__ == "__main__":
    main()
