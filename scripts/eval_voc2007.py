"""Real-world test: the COCO-trained models on PASCAL VOC 2007 test photos.

VOC comes from a different collection and annotation effort than COCO. Its 20
object types are all among the 80 COCO classes, so every VOC test photo can be
scored on those 20 classes (the other 60 outputs are ignored). VOC has no
captions, so this measures the image path: the image model, and the fusion
model with the "no caption" token.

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

from src.captions import NO_CAPTION
from src.config import CLASSES, IMAGE_SIZE, MODELS, RESULTS, SEQUENCE_LENGTH
from src.metrics import calculate_metrics

VOC_TO_COCO = {
    "aeroplane": "airplane", "bicycle": "bicycle", "bird": "bird", "boat": "boat", "bottle": "bottle",
    "bus": "bus", "car": "car", "cat": "cat", "chair": "chair", "cow": "cow",
    "diningtable": "dining table", "dog": "dog", "horse": "horse", "motorbike": "motorcycle",
    "person": "person", "pottedplant": "potted plant", "sheep": "sheep", "sofa": "couch",
    "train": "train", "tvmonitor": "tv",
}


def read_annotations(voc: Path):
    ids = (voc / "ImageSets/Main/test.txt").read_text().split()
    rows = []
    for image_id in ids:
        names = {o.findtext("name") for o in ET.parse(voc / "Annotations" / f"{image_id}.xml").getroot().iter("object")}
        rows.append((image_id, sorted(VOC_TO_COCO[n] for n in names if n in VOC_TO_COCO)))
    return rows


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
    voc_classes = sorted(set(VOC_TO_COCO.values()), key=CLASSES.index)
    columns = [CLASSES.index(c) for c in voc_classes]
    print(f"{len(rows)} VOC test photos, scored on {len(voc_classes)} classes shared with COCO")

    models = {name: tf.keras.models.load_model(args.models / f"{name}.keras", compile=False)
              for name in ("image_only", "multimodal")}
    vocabulary = json.loads((args.models / "text_vocabulary.json").read_text(encoding="utf-8"))
    vectorizer = tf.keras.layers.TextVectorization(output_mode="int", output_sequence_length=SEQUENCE_LENGTH,
                                                   standardize="lower_and_strip_punctuation", vocabulary=vocabulary)
    start = time.time()
    probabilities = predict(models, vectorizer, [str(args.voc / "JPEGImages" / f"{i}.jpg") for i, _ in rows])
    seconds = time.time() - start
    y_true = np.array([[c in labels for c in voc_classes] for _, labels in rows], dtype=np.float32)

    report = {
        "dataset": "PASCAL VOC 2007 test",
        "photos": len(rows),
        "classes": voc_classes,
        "support": dict(zip(voc_classes, y_true.sum(0).astype(int).tolist())),
        "metrics": {name: calculate_metrics(y_true, p[:, columns], classes=voc_classes)
                    for name, p in probabilities.items()},
        "seconds_cpu": round(seconds, 1),
    }
    (args.out / "voc2007_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, m in report["metrics"].items():
        print(f"{name:22s} macro-F1 {m['macro_f1']:.3f}  micro-F1 {m['micro_f1']:.3f}  "
              f"mAP {m['mean_average_precision']:.3f}  all labels right {m['exact_match_accuracy']:.1%}")
    print(f"Saved {args.out / 'voc2007_results.json'}")


if __name__ == "__main__":
    main()
