"""Model comparison, hyperparameter search and cross-validation on cached features.

Everything here uses official train2017 images only; official val2017 is never
loaded, so it stays a true held-out test set for ``src/train.py``.

Each run trains a classification head on cached CNN features (see
``src/features.py``) plus the full text branch. Inside every fold, 10% of the
fold's training images are held out for early stopping, and the text
vocabulary, word embeddings and class weights are fitted on the remaining
images only, so the fold's evaluation images never influence training.

Stages (run in this order):
    python -m src.experiments_fast compare   # CNN backbones; LSTM vs GRU; embeddings
    python -m src.experiments_fast search    # random search on the fusion model
    python -m src.experiments_fast robust    # caption augmentation for robust fusion
    python -m src.experiments_fast cv        # 5-fold CV of the final configuration

Results are written to results/experiments/. Finished runs are saved as they
complete, so an interrupted stage resumes where it stopped.
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import random
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold

from src.captions import NO_CAPTION, mask_class_words
from src.config import RESULTS, SEED
from src.data_pipeline import fit_vectorizer, label_matrix, load_manifest
from src.features import load_features
from src.losses import WeightedBinaryCrossentropy
from src.metrics import calculate_metrics
from src.models import (BACKBONES, EMBEDDINGS, FUSION_TRAINING, RNN_TYPES, ModelConfig, build_model,
                        transfer_branch_weights)
from src.text_embeddings import build_embedding_matrix
from src.training import positive_weights, split_early_stopping

# Each fold builds a fresh model, so Keras retracing warnings are expected noise.
tf.get_logger().setLevel("ERROR")

OUT = RESULTS / "experiments"
BEST_CONFIG = OUT / "best_config.json"
SEARCH_SPACE = {
    "learning_rate": [1e-4, 3e-4, 1e-3],
    "batch_size": [16, 32, 64],
    "fusion_layers": [1, 2, 3],
    "fusion_units": [128, 256, 512],
    "dropout": [0.2, 0.3, 0.4, 0.5],
}
SUMMARY_METRICS = ("macro_f1", "micro_f1", "mean_average_precision", "exact_match_accuracy",
                   "macro_precision", "macro_recall")


def _strata(frame):
    return [labels[0] if len(labels) == 1 else "multi" for labels in frame.labels_list]


def train_partition():
    frame = load_manifest()
    train = frame[frame.split == "official_train"].reset_index(drop=True)
    if train.empty:
        raise ValueError("official_train partition is empty.")
    return train


def folds(train, k):
    splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED)
    return list(splitter.split(np.zeros(len(train)), _strata(train)))


class FeatureStore:
    """Loads cached features for official_train once per backbone."""

    def __init__(self, train):
        self.train, self.cache = train, {}

    def get(self, backbone):
        if backbone not in self.cache:
            self.cache[backbone] = load_features(backbone, self.train)
        return self.cache[backbone]


def run_one(kind, config, train, store, fit_idx, eval_idx, seed, max_epochs, patience, glove_path=None):
    """Train on train[fit_idx] and return metrics on train[eval_idx]."""
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    fit_all = train.iloc[fit_idx]
    fit_part, stop_part = split_early_stopping(fit_all.reset_index(drop=True), seed=seed)
    # Map the inner split back to positions in ``train`` for feature lookup.
    id_to_pos = dict(zip(fit_all.image_id, fit_all.index.to_numpy()))
    fit_rows = np.array([id_to_pos[i] for i in fit_part.image_id])
    stop_rows = np.array([id_to_pos[i] for i in stop_part.image_id])
    eval_rows = np.asarray(eval_idx)

    inputs, vocab_size, matrix, info = {}, 2, None, {}
    if kind in ("text_only", "multimodal"):
        captions = fit_part.caption.fillna("").astype(str).to_numpy()
        vectorizer = fit_vectorizer(captions)
        vocab_size = len(vectorizer.get_vocabulary())
        matrix, info = build_embedding_matrix(
            config.embedding, vectorizer, captions, config.embedding_dim, glove_path
        )
        raw = train.caption.fillna("").astype(str)
        inputs["text"] = vectorizer(raw.to_numpy()).numpy()
        # Token variants for caption augmentation and robustness evaluation.
        variants = {"original": inputs["text"],
                    "class_words_removed": vectorizer(raw.map(mask_class_words).to_numpy()).numpy(),
                    "no_caption": vectorizer(np.full(len(raw), NO_CAPTION)).numpy()}
    if kind in ("image_only", "multimodal"):
        inputs["image_features"] = store.get(config.backbone)
    labels = label_matrix(train)
    loss = WeightedBinaryCrossentropy(positive_weights(fit_part))

    def pick(model_kind, rows):
        if model_kind == "image_only":
            return inputs["image_features"][rows], labels[rows]
        if model_kind == "text_only":
            return inputs["text"][rows], labels[rows]
        return {name: values[rows] for name, values in inputs.items()}, labels[rows]

    augment = (config.caption_mask_prob, config.caption_drop_prob)

    def augmented_fusion_data():
        """Per-epoch random caption condition for every fusion training example."""
        stack = tf.constant(np.stack([variants["original"], variants["class_words_removed"],
                                      variants["no_caption"]]))
        features = tf.constant(inputs["image_features"])
        y_all = tf.constant(labels)
        mask_prob, drop_prob = augment

        def make(i):
            u = tf.random.uniform([])
            choice = tf.where(u < drop_prob, 2, tf.where(u < drop_prob + mask_prob, 1, 0))
            i = tf.cast(i, tf.int32)
            return ({"image_features": tf.gather(features, i), "text": tf.gather(tf.gather(stack, choice), i)},
                    tf.gather(y_all, i))

        return (tf.data.Dataset.from_tensor_slices(fit_rows)
                .shuffle(len(fit_rows), seed=seed, reshuffle_each_iteration=True)
                .map(make, num_parallel_calls=tf.data.AUTOTUNE).batch(config.batch_size))

    def fit(model_kind, learning_rate, model=None):
        if model is None:
            tf.keras.utils.set_random_seed(seed)
            model = build_model(model_kind, vocab_size, config=config, embedding_matrix=matrix,
                                image_input="features")
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate), loss=loss)
        if model_kind == "multimodal" and any(augment):
            data = {"x": augmented_fusion_data()}
        else:
            x_fit, y_fit = pick(model_kind, fit_rows)
            data = {"x": x_fit, "y": y_fit, "batch_size": config.batch_size, "shuffle": True}
        history = model.fit(
            **data, validation_data=pick(model_kind, stop_rows), epochs=max_epochs, verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=patience, restore_best_weights=True)],
        )
        return model, len(history.history["val_loss"])

    if kind == "multimodal" and config.fusion_training == "two_stage":
        image_model, image_epochs = fit("image_only", config.learning_rate)
        text_model, text_epochs = fit("text_only", config.learning_rate)
        tf.keras.utils.set_random_seed(seed)
        model = build_model("multimodal", vocab_size, config=config, embedding_matrix=matrix,
                            image_input="features")
        branches = transfer_branch_weights(model, [image_model, text_model])
        for name in branches:
            model.get_layer(name).trainable = False
        model, head_epochs = fit("multimodal", config.learning_rate, model)
        frozen_embedding = config.embedding.endswith("_frozen")
        for name in branches:
            model.get_layer(name).trainable = not (name == "word_embedding" and frozen_embedding)
        model, tune_epochs = fit("multimodal", config.learning_rate / 10, model)
        epochs = {"epochs_run": image_epochs + text_epochs + head_epochs + tune_epochs,
                  "stage_epochs": [image_epochs, text_epochs, head_epochs, tune_epochs]}
    else:
        model, run_epochs = fit(kind, config.learning_rate)
        epochs = {"epochs_run": run_epochs}

    x_eval, y_eval = pick(kind, eval_rows)
    probabilities = tf.math.sigmoid(model.predict(x_eval, batch_size=256, verbose=0)).numpy()
    conditions = {}
    if kind in ("text_only", "multimodal"):
        for condition, tokens in variants.items():
            x = tokens[eval_rows] if kind == "text_only" else {
                "image_features": inputs["image_features"][eval_rows], "text": tokens[eval_rows]}
            p = tf.math.sigmoid(model.predict(x, batch_size=256, verbose=0)).numpy()
            m = calculate_metrics(y_eval, p)
            conditions[condition] = {"macro_f1": m["macro_f1"], "mean_average_precision": m["mean_average_precision"]}
    return calculate_metrics(y_eval, probabilities), {**epochs, **info, "conditions": conditions}


class RunLog:
    """Append-only JSONL log so long stages can resume after an interruption."""

    def __init__(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        self.path = OUT / f"{name}_runs.jsonl"
        self.done = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    self.done[record["key"]] = record

    def run(self, key, fn):
        if key in self.done:
            return self.done[key]
        start = time.time()
        metrics, extra = fn()
        record = {"key": key, "seconds": round(time.time() - start, 1), "metrics": metrics, **extra}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        self.done[key] = record
        return record


def cross_validate(log, label, kind, config, train, store, split_list, args):
    scores = []
    for number, (fit_idx, eval_idx) in enumerate(split_list, 1):
        key = json.dumps({"label": label, "kind": kind, "config": config.to_dict(),
                          "fold": number, "k": len(split_list), "max_epochs": args.max_epochs,
                          "patience": args.patience}, sort_keys=True)
        record = log.run(key, lambda: run_one(
            kind, config, train, store, fit_idx, eval_idx, SEED + number,
            args.max_epochs, args.patience, args.glove_path))
        m = record["metrics"]
        print(f"  {label:<38} fold {number}/{len(split_list)}  macro-F1 {m['macro_f1']:.4f}  "
              f"mAP {m['mean_average_precision']:.4f}  epochs {record['epochs_run']:>2}  "
              f"{record['seconds']:.0f}s", flush=True)
        scores.append(record)
    summary = {"label": label, "kind": kind, "config": config.to_dict(), "folds": len(scores)}
    for name in SUMMARY_METRICS:
        values = [r["metrics"][name] for r in scores]
        summary[f"{name}_mean"] = float(np.mean(values))
        summary[f"{name}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    summary["per_class_f1_mean"] = {
        c: float(np.mean([r["metrics"]["per_class"][c]["f1"] for r in scores]))
        for c in scores[0]["metrics"]["per_class"]
    }
    summary["mean_epochs"] = float(np.mean([r["epochs_run"] for r in scores]))
    if scores[0].get("conditions"):
        summary["conditions"] = {
            c: {m: float(np.mean([r["conditions"][c][m] for r in scores]))
                for m in ("macro_f1", "mean_average_precision")}
            for c in scores[0]["conditions"]}
    if "coverage" in scores[0]:
        summary["embedding_coverage_mean"] = float(np.mean([r["coverage"] for r in scores]))
    return summary


def _rank_key(summary):
    return (summary["macro_f1_mean"], summary["mean_average_precision_mean"])


def _write(name, payload, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    columns = ["label", "kind"] + [f"{m}_{s}" for m in SUMMARY_METRICS for s in ("mean", "std")]
    pd.DataFrame([{c: r.get(c) for c in columns} for r in rows]).to_csv(OUT / f"{name}.csv", index=False)


def _base_config(args):
    if BEST_CONFIG.exists() and not getattr(args, "ignore_best", False):
        return ModelConfig.from_json(BEST_CONFIG)
    return ModelConfig()


def _save_best(config, stage, evidence):
    history = []
    if BEST_CONFIG.exists():
        history = json.loads(BEST_CONFIG.read_text(encoding="utf-8")).get("history", [])
    history.append({"stage": stage, **evidence})
    BEST_CONFIG.write_text(json.dumps({"config": config.to_dict(), "history": history}, indent=2),
                           encoding="utf-8")
    print(f"Updated {BEST_CONFIG}: {config.to_dict()}")


def stage_compare(args):
    train = train_partition()
    store, log, split_list = FeatureStore(train), RunLog("compare"), folds(train, args.folds)
    base = ModelConfig(learning_rate=args.learning_rate, batch_size=args.batch_size)
    print(f"Comparison on official_train only: {len(train)} images, {args.folds}-fold CV")

    print("\n[1/2] CNN backbone comparison (image-only)")
    image_rows = []
    for backbone in args.backbones:
        config = dataclasses.replace(base, backbone=backbone)
        image_rows.append(cross_validate(log, f"image_only {backbone}", "image_only",
                                         config, train, store, split_list, args))
    best_image = max(image_rows, key=_rank_key)

    print("\n[2/2] Text encoder comparison (text-only): RNN type x word embedding")
    text_rows = []
    for rnn, embedding in itertools.product(args.rnns, args.embeddings):
        dim = args.glove_dim if embedding.startswith("glove") else base.embedding_dim
        config = dataclasses.replace(base, rnn=rnn, embedding=embedding, embedding_dim=dim)
        text_rows.append(cross_validate(log, f"text_only {rnn} {embedding}", "text_only",
                                        config, train, store, split_list, args))
    best_text = max(text_rows, key=_rank_key)

    rows = image_rows + text_rows
    _write("compare", {"protocol": f"{args.folds}-fold stratified CV on official_train; "
                                   "early stopping on 10% of each fold's training images",
                       "image_backbones": image_rows, "text_encoders": text_rows}, rows)
    chosen = dataclasses.replace(
        _base_config(args), backbone=best_image["config"]["backbone"],
        rnn=best_text["config"]["rnn"], embedding=best_text["config"]["embedding"],
        embedding_dim=best_text["config"]["embedding_dim"],
    )
    _save_best(chosen, "compare", {"best_image": best_image["label"],
                                   "best_text": best_text["label"]})
    _print_table(rows)


def stage_search(args):
    train = train_partition()
    store, log, split_list = FeatureStore(train), RunLog("search"), folds(train, args.folds)
    base = dataclasses.replace(_base_config(args), fusion_training=args.fusion_training)
    combos = list(itertools.product(*SEARCH_SPACE.values()))
    random.Random(SEED).shuffle(combos)
    # Trial 1 is always the current head, so the search can only match or beat it.
    current = (base.learning_rate, base.batch_size, base.fusion_layers, base.fusion_units, base.dropout)
    trials = [current] + [c for c in combos if c != current][: max(args.trials - 1, 0)]
    print(f"Random search on the multimodal model: {len(trials)} trials x {args.folds} folds "
          f"(backbone={base.backbone}, rnn={base.rnn}, embedding={base.embedding}, "
          f"fusion_training={base.fusion_training})")
    rows = []
    for number, values in enumerate(trials, 1):
        config = dataclasses.replace(base, **dict(zip(SEARCH_SPACE, values)))
        label = (f"trial {number:02d} lr={config.learning_rate:g} bs={config.batch_size} "
                 f"L={config.fusion_layers} u={config.fusion_units} d={config.dropout}")
        rows.append(cross_validate(log, label, "multimodal", config, train, store, split_list, args))
    best = max(rows, key=_rank_key)
    _write(f"search_{base.fusion_training}", {"search": "random search", "space": SEARCH_SPACE,
                      "fusion_training": base.fusion_training,
                      "selection_metric": "mean macro-F1 across folds (mAP breaks ties)",
                      "best": best, "trials": rows}, rows)
    _save_best(ModelConfig.from_dict(best["config"]), "search", {"best_trial": best["label"],
               "macro_f1_mean": best["macro_f1_mean"]})
    _print_table(sorted(rows, key=_rank_key, reverse=True)[:10])


ROBUST_GRID = [(0.0, 0.0), (0.25, 0.0), (0.25, 0.1), (0.4, 0.2), (0.5, 0.3)]


def stage_robust(args):
    """Caption-augmentation study for the fusion model (official_train only).

    Each setting (mask_prob, drop_prob) is cross-validated and evaluated with the
    original captions, with class words removed and with no caption. The chosen
    setting has the best mean macro-F1 over the two degraded conditions among
    settings whose clean macro-F1 is within --clean-tolerance of no augmentation.
    """
    train = train_partition()
    store, log, split_list = FeatureStore(train), RunLog("robust"), folds(train, args.folds)
    base = _base_config(args)
    print(f"Caption-augmentation study: {len(ROBUST_GRID)} settings x {args.folds} folds "
          f"(fusion_training={base.fusion_training})")
    rows = []
    for mask_prob, drop_prob in ROBUST_GRID:
        config = dataclasses.replace(base, caption_mask_prob=mask_prob, caption_drop_prob=drop_prob)
        rows.append(cross_validate(log, f"multimodal mask={mask_prob} drop={drop_prob}", "multimodal",
                                   config, train, store, split_list, args))
    reference = next(r for r in rows if r["config"]["caption_mask_prob"] == 0 and r["config"]["caption_drop_prob"] == 0)

    def degraded(r):
        return np.mean([r["conditions"][c]["macro_f1"] for c in ("class_words_removed", "no_caption")])

    eligible = [r for r in rows if r["macro_f1_mean"] >= reference["macro_f1_mean"] - args.clean_tolerance]
    best = max(eligible, key=degraded)
    print("\n{:<34} {:>10} {:>14} {:>12} {:>10}".format("setting", "clean F1", "no class words", "no caption", "eligible"))
    for r in rows:
        c = r["conditions"]
        print("{:<34} {:>10.4f} {:>14.4f} {:>12.4f} {:>10}".format(
            r["label"], r["macro_f1_mean"], c["class_words_removed"]["macro_f1"],
            c["no_caption"]["macro_f1"], "yes" if r in eligible else "no"))
    _write("robust", {"protocol": f"{args.folds}-fold stratified CV on official_train; evaluation under three "
                                  "caption conditions", "grid": ROBUST_GRID,
                      "selection": f"best mean degraded macro-F1 with clean macro-F1 >= reference - "
                                   f"{args.clean_tolerance}", "best": best, "settings": rows}, rows)
    _save_best(ModelConfig.from_dict(best["config"]), "robust", {"best_setting": best["label"],
               "clean_macro_f1": best["macro_f1_mean"], "degraded_macro_f1": float(degraded(best))})


def stage_cv(args):
    train = train_partition()
    store, log, split_list = FeatureStore(train), RunLog("cv"), folds(train, args.folds)
    config = _base_config(args)
    print(f"{args.folds}-fold cross-validation of the selected configuration: {config.to_dict()}")
    rows = [cross_validate(log, f"{kind} (selected)", kind, config, train, store, split_list, args)
            for kind in ("image_only", "text_only", "multimodal")]
    # Ablation: the same fusion model trained the other way, to measure the effect
    # of the fusion training strategy.
    other = [m for m in FUSION_TRAINING if m != config.fusion_training][0]
    rows.append(cross_validate(log, f"multimodal ({other}, ablation)", "multimodal",
                               dataclasses.replace(config, fusion_training=other),
                               train, store, split_list, args))
    _write("cv", {"protocol": f"{args.folds}-fold stratified CV on official_train (cached features, "
                              "frozen backbone)", "config": config.to_dict(), "results": rows}, rows)
    _print_table(rows)


def _print_table(rows):
    print("\n{:<42} {:>16} {:>16} {:>16}".format("run", "macro-F1", "mAP", "exact match"))
    for r in rows:
        print("{:<42} {:>7.4f} ± {:<6.4f} {:>7.4f} ± {:<6.4f} {:>7.4f} ± {:<6.4f}".format(
            r["label"][:42], r["macro_f1_mean"], r["macro_f1_std"],
            r["mean_average_precision_mean"], r["mean_average_precision_std"],
            r["exact_match_accuracy_mean"], r["exact_match_accuracy_std"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("compare", "search", "robust", "cv"))
    parser.add_argument("--folds", type=int, default=None, help="default: 5 (compare, cv), 3 (search)")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="compare stage only")
    parser.add_argument("--batch-size", type=int, default=32, help="compare stage only")
    parser.add_argument("--backbones", nargs="+", default=["efficientnetb0", "resnet50"],
                        choices=sorted(BACKBONES))
    parser.add_argument("--rnns", nargs="+", default=list(RNN_TYPES), choices=RNN_TYPES)
    parser.add_argument("--embeddings", nargs="+", default=["learned", "word2vec", "word2vec_frozen"],
                        choices=EMBEDDINGS)
    parser.add_argument("--glove-path", default=None)
    parser.add_argument("--glove-dim", type=int, default=100)
    parser.add_argument("--fusion-training", choices=FUSION_TRAINING, default="two_stage",
                        help="search stage: how the fusion model is trained (default two_stage)")
    parser.add_argument("--clean-tolerance", type=float, default=0.005,
                        help="robust stage: allowed drop in clean macro-F1 vs no augmentation")
    parser.add_argument("--ignore-best", action="store_true",
                        help="start from the default configuration instead of best_config.json")
    args = parser.parse_args()
    if args.folds is None:
        args.folds = 3 if args.stage == "search" else 5
    {"compare": stage_compare, "search": stage_search, "robust": stage_robust,
     "cv": stage_cv}[args.stage](args)


if __name__ == "__main__":
    main()
