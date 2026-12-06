from __future__ import annotations

import dataclasses
import json

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from src.config import MODELS, SEED, SEQUENCE_LENGTH
from src.data_pipeline import label_matrix, make_dataset
from src.losses import WeightedBinaryCrossentropy
from src.models import ModelConfig, build_model, transfer_branch_weights

MODEL_KINDS = ("image_only", "text_only", "multimodal")
EARLY_STOPPING_FRACTION = 0.10


def split_early_stopping(train, fraction=EARLY_STOPPING_FRACTION, seed=SEED):
    """Hold out part of a training partition for early stopping.

    official_val is reserved for the final held-out evaluation only, so it must
    not drive model selection (report/methodology.md). Stratify on the single
    label, or on "multi" for multi-label images, so every class appears in both
    parts. The split is at image-ID level because the manifest has one row per image.
    """
    strata = [("none" if not labels else labels[0] if len(labels) == 1 else "multi")
              for labels in train.labels_list]
    try:
        fit_part, stop_part = train_test_split(
            train, test_size=fraction, random_state=seed, stratify=strata
        )
    except ValueError:
        # Only tiny subsets (e.g. smoke tests) have too few images per stratum.
        print("Warning: too few images to stratify the early-stopping split; using a random split.")
        fit_part, stop_part = train_test_split(train, test_size=fraction, random_state=seed)
    return fit_part.reset_index(drop=True), stop_part.reset_index(drop=True)


def save_vocabulary(vectorizer):
    MODELS.mkdir(parents=True, exist_ok=True)
    # TextVectorization adds the mask and OOV tokens itself when reloaded.
    vocabulary = vectorizer.get_vocabulary()[2:]
    (MODELS / "text_vocabulary.json").write_text(
        json.dumps(vocabulary, ensure_ascii=False), encoding="utf-8"
    )


def load_vectorizer():
    path = MODELS / "text_vocabulary.json"
    if not path.exists():
        raise FileNotFoundError("Vocabulary missing. Run python -m src.train first.")
    vocabulary = json.loads(path.read_text(encoding="utf-8"))
    return tf.keras.layers.TextVectorization(
        max_tokens=None, output_mode="int", output_sequence_length=SEQUENCE_LENGTH,
        standardize="lower_and_strip_punctuation", vocabulary=vocabulary,
    )


def positive_weights(frame):
    """Per-class positive weight = negatives / positives, clipped to [1, 10].

    Counted on images that contain at least one class. Images with none of the
    classes would otherwise raise every weight (about 5 to about 9 with 2,000 of
    them) and push the models to predict classes that are not there, which is
    the error those images are added to remove.
    """
    y = label_matrix(frame)
    y = y[y.sum(axis=1) > 0] if (y.sum(axis=1) > 0).any() else y
    positive = y.sum(axis=0)
    negative = len(y) - positive
    return np.clip(negative / np.maximum(positive, 1), 1.0, 10.0).tolist()


_positive_weights = positive_weights  # backwards-compatible name


def _compile(model, train_frame, learning_rate):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=WeightedBinaryCrossentropy(positive_weights(train_frame)),
    )


def fit_model(
    kind, train_frame, validation_frame, vectorizer, epochs=8, batch_size=None,
    learning_rate=None, dropout=None, fine_tune=False, verbose=2,
    config: ModelConfig | None = None, embedding_matrix=None, weights="imagenet",
    fine_tune_layers=30, branch_models=None,
):
    """Train a full pixel-input model.

    ``validation_frame`` is used only for early stopping. Explicit
    ``batch_size``/``learning_rate``/``dropout`` arguments override ``config``.
    For a two-stage multimodal model, ``branch_models`` must hold the trained
    image-only and text-only models whose branches are reused.
    """
    config = dataclasses.replace(config or ModelConfig())
    if batch_size is not None:
        config.batch_size = batch_size
    if learning_rate is not None:
        config.learning_rate = learning_rate
    if dropout is not None:
        config.dropout = dropout
    tf.keras.utils.set_random_seed(SEED)
    model = build_model(kind, len(vectorizer.get_vocabulary()), config=config,
                        embedding_matrix=embedding_matrix, weights=weights)
    augmentation = (config.caption_mask_prob, config.caption_drop_prob)
    train_ds = make_dataset(train_frame, vectorizer, kind, config.batch_size, shuffle=True,
                            caption_augmentation=augmentation if any(augmentation) else None)
    val_ds = make_dataset(validation_frame, vectorizer, kind, config.batch_size, shuffle=False)
    if kind == "multimodal" and config.fusion_training == "two_stage":
        return _fit_two_stage(model, config, branch_models, train_frame, train_ds, val_ds, epochs, verbose)
    _compile(model, train_frame, config.learning_rate)
    use_fine_tuning = fine_tune and kind in ("image_only", "multimodal") and epochs >= 3
    frozen_epochs = max(1, epochs - 2) if use_fine_tuning else epochs
    first_callbacks = [tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=2, restore_best_weights=True
    )]
    first_history = model.fit(
        train_ds, validation_data=val_ds, epochs=frozen_epochs,
        callbacks=first_callbacks, verbose=verbose, shuffle=False,
    )
    total_epochs_completed = len(first_history.history.get("loss", []))
    history = first_history
    log = {"frozen_phase": {k: [float(v) for v in vals] for k, vals in first_history.history.items()}}

    if use_fine_tuning:
        encoder = model.get_layer("image_encoder")
        encoder.trainable = True
        cut = max(1, len(encoder.layers) - fine_tune_layers)
        for layer in encoder.layers[:cut]:
            layer.trainable = False
        for layer in encoder.layers[cut:]:
            if isinstance(layer, tf.keras.layers.BatchNormalization) or layer.name.startswith("preprocess"):
                layer.trainable = False
            else:
                layer.trainable = True
        _compile(model, train_frame, config.learning_rate / 10.0)
        second_callbacks = [tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        )]
        history = model.fit(
            train_ds, validation_data=val_ds, initial_epoch=frozen_epochs,
            epochs=epochs, callbacks=second_callbacks, verbose=verbose, shuffle=False,
        )
        total_epochs_completed += len(history.history.get("loss", []))
        log["fine_tune_phase"] = {k: [float(v) for v in vals] for k, vals in history.history.items()}

    # Keras History contains only the most recent .fit() call. Preserve the
    # total across frozen and fine-tuning phases for accurate experiment logs.
    history.total_epochs_completed = total_epochs_completed
    history.phase_log = log
    return model, history


def _fit_two_stage(model, config, branch_models, train_frame, train_ds, val_ds, epochs, verbose):
    """Fusion with pretrained branches: train the head, then fine-tune the branches.

    The image encoder keeps the weights it learned (including fine-tuning) in the
    image-only model and stays frozen; the projections, the recurrent layer and
    (unless frozen by the config) the word embedding are fine-tuned at lr / 10.
    """
    if not branch_models or len(branch_models) != 2:
        raise ValueError("Two-stage fusion needs the trained image_only and text_only models.")
    branches = transfer_branch_weights(model, branch_models)
    for name in branches:
        model.get_layer(name).trainable = False
    log, total = {}, 0
    phases = (("fusion_head", config.learning_rate), ("branch_fine_tune", config.learning_rate / 10))
    for phase, learning_rate in phases:
        if phase == "branch_fine_tune":
            frozen_embedding = config.embedding.endswith("_frozen")
            for name in branches:
                keep_frozen = name == "image_encoder" or (name == "word_embedding" and frozen_embedding)
                model.get_layer(name).trainable = not keep_frozen
        _compile(model, train_frame, learning_rate)
        history = model.fit(
            train_ds, validation_data=val_ds, epochs=epochs, verbose=verbose, shuffle=False,
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                                        restore_best_weights=True)],
        )
        total += len(history.history.get("loss", []))
        log[phase] = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    log["transferred_layers"] = branches
    history.total_epochs_completed = total
    history.phase_log = log
    return model, history


def predict_probabilities(model, frame, vectorizer, kind, batch_size=8):
    dataset = make_dataset(frame, vectorizer, kind, batch_size, shuffle=False)
    logits = model.predict(dataset, verbose=0)
    return tf.math.sigmoid(logits).numpy()
