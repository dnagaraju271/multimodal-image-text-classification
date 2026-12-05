"""Model definitions for the image-only, text-only and multimodal classifiers.

All three classifiers share the same building blocks so that every comparison
changes exactly one component:

* an image encoder (a pretrained CNN with global average pooling),
* a text encoder (word embedding followed by a recurrent layer),
* a classification head ending in ``len(CLASSES)`` logits.

The default ``ModelConfig`` reproduces the original architecture exactly
(EfficientNetB0, a learned 128-d embedding with a 64-unit BiLSTM, and the
256 -> BatchNorm -> Dropout -> 128 -> Dropout fusion head).

The image branch can take raw pixels (full model, used for final training,
fine-tuning and the API) or pre-computed pooled CNN features (used by the
cached-feature experiments in ``src/experiments_fast.py``). The layers after
the encoder are identical in both cases.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import CLASSES, IMAGE_SIZE, SEQUENCE_LENGTH

# Backbone name -> (Keras application, pooled feature size, preprocessing).
# Preprocessing is built into the encoder with standard Keras layers, so every
# model accepts raw RGB pixels in [0, 255] and the API needs no changes.
BACKBONES = {
    "efficientnetb0": (tf.keras.applications.EfficientNetB0, 1280, "none"),
    "resnet50": (tf.keras.applications.ResNet50, 2048, "caffe"),
    "mobilenetv2": (tf.keras.applications.MobileNetV2, 1280, "tf"),
}
RNN_TYPES = ("lstm", "gru")
EMBEDDINGS = ("learned", "word2vec", "word2vec_frozen", "glove", "glove_frozen")
# "end_to_end": train the whole fusion model at once.
# "two_stage": pretrain the image-only and text-only models, copy their branch
# weights into the fusion model, train the fusion head with the branches frozen,
# then fine-tune everything at a 10x lower learning rate. This avoids the image
# branch overfitting before the text branch has learned (modality imbalance).
FUSION_TRAINING = ("end_to_end", "two_stage")
IMAGENET_BGR_MEAN = (103.939, 116.779, 123.68)


@dataclasses.dataclass
class ModelConfig:
    backbone: str = "efficientnetb0"
    rnn: str = "lstm"
    rnn_units: int = 64
    bidirectional: bool = True
    embedding: str = "learned"
    embedding_dim: int = 128
    fusion_layers: int = 2
    fusion_units: int = 256
    dropout: float = 0.4
    learning_rate: float = 1e-4
    batch_size: int = 8
    fusion_training: str = "end_to_end"
    # Caption augmentation while training the fusion model (0 = off): with
    # probability caption_drop_prob the caption is replaced by "no caption",
    # otherwise with probability caption_mask_prob its class words are removed.
    caption_mask_prob: float = 0.0
    caption_drop_prob: float = 0.0

    def __post_init__(self):
        if self.backbone not in BACKBONES:
            raise ValueError(f"Unknown backbone {self.backbone!r}; choose from {sorted(BACKBONES)}")
        if self.rnn not in RNN_TYPES:
            raise ValueError(f"Unknown rnn {self.rnn!r}; choose from {RNN_TYPES}")
        if self.embedding not in EMBEDDINGS:
            raise ValueError(f"Unknown embedding {self.embedding!r}; choose from {EMBEDDINGS}")
        if self.fusion_training not in FUSION_TRAINING:
            raise ValueError(f"Unknown fusion_training {self.fusion_training!r}; choose from {FUSION_TRAINING}")
        if not (0 <= self.caption_mask_prob and 0 <= self.caption_drop_prob
                and self.caption_mask_prob + self.caption_drop_prob <= 1):
            raise ValueError("caption_mask_prob + caption_drop_prob must be within [0, 1]")
        if self.fusion_layers < 1:
            raise ValueError("fusion_layers must be at least 1")

    def to_dict(self):
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, values):
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in values.items() if k in known})

    @classmethod
    def from_json(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data.get("config", data))


def _preprocess(x, mode):
    """Map raw RGB pixels in [0, 255] to the input range a backbone expects."""
    if mode == "none":  # EfficientNet rescales internally.
        return x
    if mode == "tf":  # MobileNetV2: scale to [-1, 1].
        return tf.keras.layers.Rescaling(1 / 127.5, offset=-1.0, name="preprocess_tf")(x)
    if mode == "caffe":
        # ResNet50: RGB -> BGR and subtract the ImageNet channel means. A fixed,
        # non-trainable 1x1 convolution does both in one serializable layer.
        kernel = np.zeros((1, 1, 3, 3), dtype="float32")
        for out_channel, in_channel in enumerate((2, 1, 0)):
            kernel[0, 0, in_channel, out_channel] = 1.0
        bias = -np.asarray(IMAGENET_BGR_MEAN, dtype="float32")
        layer = tf.keras.layers.Conv2D(3, 1, trainable=False, name="preprocess_caffe")
        out = layer(x)
        layer.set_weights([kernel, bias])
        return out
    raise ValueError(mode)


def image_encoder(backbone="efficientnetb0", weights="imagenet"):
    """Pretrained CNN that maps raw pixels to a pooled feature vector (frozen)."""
    application, _, mode = BACKBONES[backbone]
    pixels = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="encoder_pixels")
    x = _preprocess(pixels, mode)
    # Building the backbone on our tensor keeps a flat layer list, which the
    # fine-tuning code relies on to unfreeze the top layers.
    if mode == "none" or weights is None:
        net = application(include_top=False, weights=weights, input_tensor=x, pooling="avg")
    else:
        # Keras loads pretrained .h5 weights by layer order, which an extra
        # preprocessing layer would shift. Load them into a standalone copy,
        # then copy them into the flat model by (identical) layer name.
        reference = application(include_top=False, weights=weights,
                                input_shape=(*IMAGE_SIZE, 3), pooling="avg")
        net = application(include_top=False, weights=None, input_tensor=x, pooling="avg")
        copied = 0
        for layer in reference.layers:
            values = layer.get_weights()
            if values:
                net.get_layer(layer.name).set_weights(values)
                copied += 1
        if copied == 0:
            raise RuntimeError(f"No pretrained weights were copied for {backbone}.")
        del reference
    net.trainable = False
    encoder = tf.keras.Model(pixels, net.output, name="image_encoder")
    encoder.trainable = False
    return encoder


def feature_dim(backbone):
    return BACKBONES[backbone][1]


def _text_encoder(text_input, vocab_size, config, embedding_matrix=None):
    trainable = not config.embedding.endswith("_frozen")
    kwargs = {}
    if embedding_matrix is not None:
        if embedding_matrix.shape != (max(vocab_size, 2), config.embedding_dim):
            raise ValueError(
                f"Embedding matrix shape {embedding_matrix.shape} does not match "
                f"({max(vocab_size, 2)}, {config.embedding_dim})."
            )
        kwargs["embeddings_initializer"] = tf.keras.initializers.Constant(embedding_matrix)
    elif config.embedding != "learned":
        raise ValueError(f"Embedding {config.embedding!r} requires an embedding matrix.")
    embedded = tf.keras.layers.Embedding(
        input_dim=max(vocab_size, 2), output_dim=config.embedding_dim, mask_zero=True,
        trainable=trainable, name="word_embedding", **kwargs,
    )(text_input)
    cell = tf.keras.layers.LSTM if config.rnn == "lstm" else tf.keras.layers.GRU
    recurrent = cell(config.rnn_units, dropout=0.2, name=config.rnn)
    if config.bidirectional:
        recurrent = tf.keras.layers.Bidirectional(recurrent, name=f"bidirectional_{config.rnn}")
    features = recurrent(embedded)
    return tf.keras.layers.Dense(128, activation="relu", name="text_projection")(features)


def build_model(
    kind: str,
    vocab_size: int,
    dropout: float | None = None,
    config: ModelConfig | None = None,
    embedding_matrix=None,
    image_input: str = "pixels",
    weights: str | None = "imagenet",
):
    """Build one of the three classifiers.

    ``image_input`` is "pixels" for the full model or "features" for a head
    trained on cached pooled CNN features of ``config.backbone``.
    """
    keras = tf.keras
    config = dataclasses.replace(config or ModelConfig())
    if dropout is not None:
        config.dropout = dropout
    if image_input not in ("pixels", "features"):
        raise ValueError(image_input)

    if kind in ("image_only", "multimodal"):
        if image_input == "pixels":
            image_in = keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
            image_features = image_encoder(config.backbone, weights)(image_in, training=False)
        else:
            image_in = keras.Input(shape=(feature_dim(config.backbone),), name="image_features")
            image_features = image_in
        image_features = keras.layers.Dense(256, activation="relu", name="image_projection")(image_features)
    if kind in ("text_only", "multimodal"):
        text_in = keras.Input(shape=(SEQUENCE_LENGTH,), dtype="int64", name="text")
        text_features = _text_encoder(text_in, vocab_size, config, embedding_matrix)

    if kind == "image_only":
        features = keras.layers.Dropout(config.dropout)(image_features)
        logits = keras.layers.Dense(len(CLASSES), name="class_logits")(features)
        return keras.Model(image_in, logits, name="image_only_classifier")
    if kind == "text_only":
        features = keras.layers.Dropout(config.dropout)(text_features)
        logits = keras.layers.Dense(len(CLASSES), name="class_logits")(features)
        return keras.Model(text_in, logits, name="text_only_classifier")
    if kind == "multimodal":
        fused = keras.layers.Concatenate(name="feature_fusion")([image_features, text_features])
        for index in range(config.fusion_layers):
            units = max(config.fusion_units // (2 ** index), 16)
            fused = keras.layers.Dense(units, activation="relu", name=f"fusion_dense_{index + 1}")(fused)
            if index == 0:
                fused = keras.layers.BatchNormalization(name="fusion_batchnorm")(fused)
            fused = keras.layers.Dropout(config.dropout if index == 0 else config.dropout / 2)(fused)
        logits = keras.layers.Dense(len(CLASSES), name="class_logits")(fused)
        name = "image" if image_input == "pixels" else "image_features"
        return keras.Model({name: image_in, "text": text_in}, logits, name="multimodal_classifier")
    raise ValueError(f"Unknown model kind: {kind}")


def transfer_branch_weights(target, sources, skip=("class_logits",)):
    """Copy weights from unimodal models into ``target`` for layers with the same name.

    Returns the names of the layers that received weights (the pretrained branches).
    """
    target_names = {layer.name for layer in target.layers}
    copied = []
    for source in sources:
        for layer in source.layers:
            if layer.name in skip or layer.name not in target_names or not layer.get_weights():
                continue
            target.get_layer(layer.name).set_weights(layer.get_weights())
            copied.append(layer.name)
    if not copied:
        raise RuntimeError("No branch weights were transferred into the fusion model.")
    return copied
