"""Train the final image-only, text-only and multimodal models and evaluate them.

Model fitting uses 90% of official train2017; the other 10% is used only for
early stopping. Official val2017 is used once, at the end, for the held-out
evaluation reported in results/model_comparison.json.

Typical use after the experiments have selected a configuration:
    python -m src.train --config results/experiments/best_config.json --epochs 8 --fine-tune
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time

import pandas as pd
import tensorflow as tf

from src.config import CLASSES, MODELS, RESULTS, SEED
from src.data_pipeline import fit_vectorizer, label_matrix, load_manifest
from src.metrics import calculate_metrics
from src.models import BACKBONES, EMBEDDINGS, FUSION_TRAINING, RNN_TYPES, ModelConfig
from src.text_embeddings import build_embedding_matrix
from src.training import (
    EARLY_STOPPING_FRACTION, MODEL_KINDS, fit_model, load_vectorizer, predict_probabilities,
    save_vocabulary, split_early_stopping,
)


def evaluate_saved(frame, vectorizer, kinds=MODEL_KINDS):
    validation = frame[frame.split == "official_val"].reset_index(drop=True)
    if validation.empty:
        raise ValueError("official_val partition is empty.")
    report = {"task": "multi-label classification", "classes": CLASSES,
              "validation_split": "official_val", "models": {}}
    for kind in kinds:
        path = MODELS / f"{kind}.keras"
        if not path.exists():
            print(f"Skipping {kind}; model artifact is missing.")
            continue
        model = tf.keras.models.load_model(path, compile=False)
        probabilities = predict_probabilities(model, validation, vectorizer, kind)
        y = label_matrix(validation)
        report["models"][kind] = calculate_metrics(y, probabilities)
        with_class = y.sum(axis=1) > 0
        if not with_class.all():
            # Same images as the earlier evaluation, for a like-for-like comparison.
            report.setdefault("models_on_images_with_a_class", {})[kind] = calculate_metrics(
                y[with_class], probabilities[with_class])
    run_config = MODELS / "run_config.json"
    if run_config.exists():
        report["training_run"] = json.loads(run_config.read_text(encoding="utf-8"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "model_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if report["models"]:
        columns = ("macro_precision", "macro_recall", "macro_f1", "micro_precision", "micro_recall",
                   "micro_f1", "mean_average_precision", "exact_match_accuracy")
        rows = [{"model": name, **{c: metrics[c] for c in columns}}
                for name, metrics in report["models"].items()]
        pd.DataFrame(rows).to_csv(RESULTS / "model_comparison.csv", index=False)
        per_class = [{"model": name, "class": c, **values}
                     for name, metrics in report["models"].items()
                     for c, values in metrics["per_class"].items()]
        pd.DataFrame(per_class).to_csv(RESULTS / "per_class_metrics.csv", index=False)
    print(json.dumps({k: v for k, v in report.items() if k != "training_run"}, indent=2))
    return report


def resolve_config(args):
    config = ModelConfig.from_json(args.config) if args.config else ModelConfig()
    overrides = {
        "backbone": args.backbone, "rnn": args.rnn, "embedding": args.embedding,
        "fusion_layers": args.fusion_layers, "fusion_training": args.fusion_training, "fusion_units": args.fusion_units,
        "dropout": args.dropout, "learning_rate": args.learning_rate, "batch_size": args.batch_size,
    }
    return dataclasses.replace(config, **{k: v for k, v in overrides.items() if v is not None})


def main():
    parser = argparse.ArgumentParser(description="Train and compare all three modalities.")
    parser.add_argument("--config", help="JSON from src.experiments_fast (results/experiments/best_config.json)")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=None, help="default 8 or the config value")
    parser.add_argument("--learning-rate", type=float, default=None, help="default 1e-4 or the config value")
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--backbone", choices=sorted(BACKBONES))
    parser.add_argument("--rnn", choices=RNN_TYPES)
    parser.add_argument("--embedding", choices=EMBEDDINGS)
    parser.add_argument("--fusion-layers", type=int)
    parser.add_argument("--fusion-units", type=int)
    parser.add_argument("--fusion-training", choices=FUSION_TRAINING)
    parser.add_argument("--glove-path")
    parser.add_argument("--models", nargs="+", default=list(MODEL_KINDS), choices=MODEL_KINDS)
    parser.add_argument("--fine-tune", action="store_true")
    parser.add_argument("--weights", default="imagenet", help="'none' = random weights (tests only)")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    frame = load_manifest()
    train = frame[frame.split == "official_train"].reset_index(drop=True)
    validation = frame[frame.split == "official_val"].reset_index(drop=True)
    print(f"Train images: {len(train)} | held-out validation images: {len(validation)}")
    print("Image counts per class in train:", dict(zip(CLASSES, label_matrix(train).sum(axis=0).astype(int))))
    if args.evaluate_only:
        evaluate_saved(frame, load_vectorizer(), args.models)
        return

    config = resolve_config(args)
    print("Model configuration:", json.dumps(config.to_dict()))
    fit_train, early_stop = split_early_stopping(train)
    overlap = set(fit_train.image_id) & set(early_stop.image_id)
    if overlap or set(early_stop.image_id) & set(validation.image_id):
        raise RuntimeError("Early-stopping split overlaps another partition.")
    print(f"Model fitting images: {len(fit_train)} | early-stopping images (from train2017): "
          f"{len(early_stop)} | final evaluation images (val2017): {len(validation)}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "early_stopping_split.json").write_text(json.dumps({
        "source": "official_train", "fraction": EARLY_STOPPING_FRACTION, "seed": SEED,
        "fit_images": len(fit_train), "early_stopping_images": len(early_stop),
        "early_stopping_image_ids": sorted(int(i) for i in early_stop.image_id),
    }, indent=2), encoding="utf-8")

    # Fit the vocabulary and any word embeddings only on the model-fitting part of train2017.
    captions = fit_train.caption.fillna("").astype(str).to_numpy()
    vectorizer = fit_vectorizer(captions)
    save_vocabulary(vectorizer)
    matrix, embedding_info = build_embedding_matrix(
        config.embedding, vectorizer, captions, config.embedding_dim, args.glove_path)
    if "coverage" in embedding_info:
        print(f"{config.embedding} embedding covers {embedding_info['coverage']:.1%} of the vocabulary")
    weights = None if args.weights == "none" else args.weights
    MODELS.mkdir(parents=True, exist_ok=True)
    run_path = MODELS / "run_config.json"
    previous = json.loads(run_path.read_text(encoding="utf-8")) if run_path.exists() else {}
    # Keep the records of models that are not retrained in this run.
    kept = {k: v for k, v in previous.get("models", {}).items() if k not in args.models}
    run = {"config": config.to_dict(), "epochs_requested": args.epochs, "fine_tune": args.fine_tune,
           "embedding": embedding_info, "tensorflow": tf.__version__, "models": kept}
    trained = {}
    for kind in [k for k in MODEL_KINDS if k in args.models]:
        print(f"\n===== {kind} =====")
        start = time.time()
        branch_models = None
        if kind == "multimodal" and config.fusion_training == "two_stage":
            branch_models = []
            for branch in ("image_only", "text_only"):
                if branch not in trained:
                    path = MODELS / f"{branch}.keras"
                    if not path.exists():
                        raise FileNotFoundError(f"Two-stage fusion needs {path}; train {branch} first.")
                    print(f"Loading {branch} from {path} for two-stage fusion")
                    trained[branch] = tf.keras.models.load_model(path, compile=False)
                branch_models.append(trained[branch])
        model, history = fit_model(
            kind, fit_train, early_stop, vectorizer, epochs=args.epochs,
            fine_tune=args.fine_tune, config=config, embedding_matrix=matrix, weights=weights,
            branch_models=branch_models,
        )
        trained[kind] = model
        model.save(MODELS / f"{kind}.keras")
        completed = getattr(history, "total_epochs_completed", len(history.history.get("loss", [])))
        run["models"][kind] = {"epochs_completed": completed, "seconds": round(time.time() - start),
                               "history": history.phase_log}
        run["models"][kind]["config"] = config.to_dict()
        run_path.write_text(json.dumps(run, indent=2), encoding="utf-8")
        print(f"Saved {kind}; total epochs completed across all phases: {completed}")
    # Evaluate every saved model so the comparison table stays complete.
    evaluate_saved(frame, vectorizer, MODEL_KINDS)


if __name__ == "__main__":
    main()
