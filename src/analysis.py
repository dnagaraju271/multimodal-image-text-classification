"""Held-out analysis of the trained models on official val2017 (no training).

1. Paired bootstrap: confidence intervals for the metric differences between
   models, resampling the same val2017 images for every model.
2. Caption robustness: re-evaluate with (a) the original captions, (b) captions
   with every class name and common synonym removed, and (c) no caption (a single unknown word).
   COCO captions usually name the object, so (b) and (c) show how much each
   model really relies on the image. The image-only model never sees captions,
   so its predictions must be identical in all three conditions.

Usage:
    python -m src.analysis
Outputs: results/analysis.json, results/analysis.md, results/predictions_val.npz
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import tensorflow as tf

from src.captions import CLASS_WORD_PATTERN as _PATTERN, CLASS_WORDS, NO_CAPTION, mask_class_words
from src.config import CLASSES, MODELS, RESULTS, SEED
from src.data_pipeline import label_matrix, load_manifest
from src.metrics import calculate_metrics
from src.training import MODEL_KINDS, load_vectorizer, predict_probabilities

HEADLINE = ("macro_f1", "micro_f1", "mean_average_precision", "exact_match_accuracy")


def paired_bootstrap(y_true, probs_a, probs_b, n=2000, seed=SEED):
    """Bootstrap the difference metric(a) - metric(b) on the same resampled images."""
    rng = np.random.default_rng(seed)
    observed = {m: calculate_metrics(y_true, probs_a)[m] - calculate_metrics(y_true, probs_b)[m]
                for m in HEADLINE}
    samples = {m: [] for m in HEADLINE}
    count = len(y_true)
    for _ in range(n):
        idx = rng.integers(0, count, count)
        a = calculate_metrics(y_true[idx], probs_a[idx])
        b = calculate_metrics(y_true[idx], probs_b[idx])
        for m in HEADLINE:
            samples[m].append(a[m] - b[m])
    result = {}
    for m in HEADLINE:
        values = np.asarray(samples[m])
        low, high = np.percentile(values, [2.5, 97.5])
        result[m] = {"difference": float(observed[m]), "ci95": [float(low), float(high)],
                     "share_of_resamples_above_zero": float((values > 0).mean())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    frame = load_manifest()
    val = frame[frame.split == "official_val"].reset_index(drop=True)
    y = label_matrix(val)
    vectorizer = load_vectorizer()
    models = {k: tf.keras.models.load_model(MODELS / f"{k}.keras", compile=False) for k in MODEL_KINDS}

    masked = val.assign(caption=val.caption.map(mask_class_words))
    empty = val.assign(caption=NO_CAPTION)
    conditions = {"original": val, "class_words_removed": masked, "no_caption": empty}
    remaining = sum(bool(_PATTERN.search(c)) for c in masked.caption)
    changed = int((masked.caption != val.caption.astype(str).str.strip()).sum())
    print(f"Captions changed by masking: {changed}/{len(val)}; still containing a class word: {remaining}")

    probabilities, robustness = {}, {}
    for condition, data in conditions.items():
        for kind, model in models.items():
            probs = predict_probabilities(model, data, vectorizer, kind)
            probabilities[f"{kind}__{condition}"] = probs
            metrics = calculate_metrics(y, probs)
            robustness.setdefault(condition, {})[kind] = {m: metrics[m] for m in HEADLINE}
            print(f"  {condition:<20} {kind:<11} macro-F1 {metrics['macro_f1']:.4f}  "
                  f"mAP {metrics['mean_average_precision']:.4f}", flush=True)
    for condition in conditions:
        if not np.array_equal(probabilities["image_only__original"], probabilities[f"image_only__{condition}"]):
            raise RuntimeError("Image-only predictions changed with the caption; they must not.")
    print("Image-only predictions identical across caption conditions: True")

    print(f"\nPaired bootstrap on val2017 ({args.bootstrap} resamples)...")
    pairs = {"multimodal_vs_text_only": ("multimodal", "text_only"),
             "multimodal_vs_image_only": ("multimodal", "image_only"),
             "text_only_vs_image_only": ("text_only", "image_only")}
    bootstrap = {name: paired_bootstrap(y, probabilities[f"{a}__original"], probabilities[f"{b}__original"],
                                        args.bootstrap) for name, (a, b) in pairs.items()}

    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS / "predictions_val.npz", y_true=y, image_ids=val.image_id.to_numpy(),
                        classes=np.asarray(CLASSES), **probabilities)
    report = {"split": "official_val", "images": len(val), "captions_changed_by_masking": changed,
              "masked_captions_still_with_class_word": remaining, "class_words": CLASS_WORDS,
              "image_only_independent_of_caption": True, "caption_robustness": robustness,
              "paired_bootstrap": {"resamples": args.bootstrap, "comparisons": bootstrap}}
    (RESULTS / "analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = ["# Held-out analysis (official val2017)", "",
             "## Caption robustness (macro-F1 / mAP)", "",
             "| Condition | Image-only | Text-only | Multimodal |", "|---|---:|---:|---:|"]
    for condition, row in robustness.items():
        cells = [f"{row[k]['macro_f1']:.3f} / {row[k]['mean_average_precision']:.3f}" for k in MODEL_KINDS]
        lines.append(f"| {condition} | " + " | ".join(cells) + " |")
    lines += ["", f"## Paired bootstrap ({args.bootstrap} resamples, 95% CI of the difference)", "",
              "| Comparison | Metric | Difference | 95% CI | Resamples > 0 |", "|---|---|---:|---|---:|"]
    for name, metrics in bootstrap.items():
        for m, r in metrics.items():
            lines.append(f"| {name} | {m} | {r['difference']:+.4f} | [{r['ci95'][0]:+.4f}, "
                         f"{r['ci95'][1]:+.4f}] | {r['share_of_resamples_above_zero']:.1%} |")
    (RESULTS / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
