"""Choose a decision threshold per class on the early-stopping split (from train2017).

The split was never used to fit weights, so it can choose thresholds without
touching val2017. Writes models/thresholds.json and prints val2017 metrics at
0.5 and at the chosen thresholds, so the two can be compared.

Usage: python -m src.thresholds
"""
from __future__ import annotations

import json

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score

from src.config import CLASSES, MODELS, RESULTS
from src.data_pipeline import label_matrix, load_manifest
from src.metrics import calculate_metrics
from src.training import MODEL_KINDS, load_vectorizer, predict_probabilities, split_early_stopping

GRID = np.round(np.arange(0.30, 0.96, 0.05), 2)


def best_thresholds(y, probabilities):
    chosen = []
    for i in range(len(CLASSES)):
        scores = [f1_score(y[:, i], probabilities[:, i] >= t, zero_division=0) for t in GRID]
        chosen.append(float(GRID[int(np.argmax(scores))]))
    return chosen


def metrics_at(y, probabilities, thresholds):
    # calculate_metrics applies one threshold; rescale each class so its threshold maps to 0.5.
    t = np.asarray(thresholds)
    scaled = np.where(probabilities >= t, 0.5 + 0.5 * (probabilities - t) / (1 - t), 0.5 * probabilities / t)
    return calculate_metrics(y, scaled)


def main():
    frame = load_manifest()
    train = frame[frame.split == "official_train"].reset_index(drop=True)
    val = frame[frame.split == "official_val"].reset_index(drop=True)
    _, early_stop = split_early_stopping(train)
    vectorizer = load_vectorizer()
    y_stop, y_val = label_matrix(early_stop), label_matrix(val)
    out, rows = {"source": "early-stopping split of train2017", "grid": GRID.tolist(), "models": {}}, []
    for kind in MODEL_KINDS:
        model = tf.keras.models.load_model(MODELS / f"{kind}.keras", compile=False)
        thresholds = best_thresholds(y_stop, predict_probabilities(model, early_stop, vectorizer, kind))
        p_val = predict_probabilities(model, val, vectorizer, kind)
        default, tuned = calculate_metrics(y_val, p_val), metrics_at(y_val, p_val, thresholds)
        out["models"][kind] = {"thresholds": dict(zip(CLASSES, thresholds)),
                               "val2017_at_0.5": default, "val2017_at_thresholds": tuned}
        for name, m in (("0.5", default), ("tuned", tuned)):
            rows.append(f"{kind:11s} {name:6s} macro-F1 {m['macro_f1']:.3f}  "
                        f"false labels without a class {m.get('false_label_rate_without_class', float('nan')):.1%}")
    (MODELS / "thresholds.json").write_text(json.dumps(
        {k: v["thresholds"] for k, v in out["models"].items()}, indent=2), encoding="utf-8")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "thresholds.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
