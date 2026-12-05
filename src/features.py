"""Extract pooled CNN features once and cache them on disk.

Running a frozen backbone over every image is the slowest part of training on
a CPU. The experiments in ``src/experiments_fast.py`` reuse these cached
vectors, so comparing backbones, text encoders and hyperparameters takes
minutes instead of hours. The final models are still trained end-to-end on
pixels (with fine-tuning) by ``src/train.py``.

Usage:
    python -m src.features --backbones efficientnetb0 resnet50
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import tensorflow as tf

from src.config import IMAGE_SIZE, MANIFEST, ROOT
from src.data_pipeline import load_manifest
from src.models import BACKBONES, image_encoder

FEATURES = ROOT / "features"


def manifest_fingerprint():
    return hashlib.sha256(MANIFEST.read_bytes()).hexdigest()[:16]


def feature_path(backbone):
    return FEATURES / f"{backbone}.npz"


def _load_image(path):
    image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    image = tf.image.resize(image, IMAGE_SIZE, antialias=True)
    return tf.cast(image, tf.float32)


def extract(backbone, batch_size=32, weights="imagenet", frame=None):
    frame = load_manifest() if frame is None else frame
    paths = [str(ROOT / p) for p in frame.image_path]
    encoder = image_encoder(backbone, weights)
    dataset = (tf.data.Dataset.from_tensor_slices(paths)
               .map(_load_image, num_parallel_calls=tf.data.AUTOTUNE)
               .batch(batch_size).prefetch(tf.data.AUTOTUNE))
    start, chunks = time.time(), []
    for index, batch in enumerate(dataset, 1):
        chunks.append(encoder(batch, training=False).numpy())
        done = min(index * batch_size, len(paths))
        if index % 10 == 0 or done == len(paths):
            rate = done / (time.time() - start)
            print(f"  {backbone}: {done}/{len(paths)} images ({rate:.1f} img/s)", flush=True)
    features = np.concatenate(chunks).astype("float32")
    if not np.isfinite(features).all():
        raise RuntimeError(f"{backbone} produced non-finite features.")
    FEATURES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        feature_path(backbone), features=features,
        image_ids=frame.image_id.to_numpy().astype("int64"),
        meta=json.dumps({"backbone": backbone, "weights": str(weights),
                         "manifest_sha256_16": manifest_fingerprint(),
                         "tensorflow": tf.__version__, "image_size": list(IMAGE_SIZE)}),
    )
    print(f"Saved {feature_path(backbone)} with shape {features.shape} "
          f"in {time.time() - start:.0f}s")
    return features


def load_features(backbone, frame):
    """Return cached features aligned row-by-row with ``frame``."""
    path = feature_path(backbone)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python -m src.features --backbones {backbone}")
    data = np.load(path)
    meta = json.loads(str(data["meta"]))
    if meta["manifest_sha256_16"] != manifest_fingerprint():
        raise RuntimeError(f"{path} was built from a different manifest; re-run src.features.")
    index = {int(i): row for row, i in enumerate(data["image_ids"])}
    missing = [i for i in frame.image_id if int(i) not in index]
    if missing:
        raise RuntimeError(f"{len(missing)} images have no cached {backbone} features.")
    return data["features"][[index[int(i)] for i in frame.image_id]]


def main():
    parser = argparse.ArgumentParser(description="Cache pooled CNN features for all manifest images.")
    parser.add_argument("--backbones", nargs="+", default=["efficientnetb0", "resnet50"],
                        choices=sorted(BACKBONES))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--weights", default="imagenet",
                        help="'imagenet' (default) or 'none' for random weights (tests only).")
    args = parser.parse_args()
    weights = None if args.weights == "none" else args.weights
    for backbone in args.backbones:
        print(f"Extracting {backbone} features...")
        extract(backbone, args.batch_size, weights)


if __name__ == "__main__":
    main()
