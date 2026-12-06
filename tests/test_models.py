import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from src.config import CLASSES, IMAGE_SIZE, SEQUENCE_LENGTH
from src.models import BACKBONES, ModelConfig, build_model, feature_dim, image_encoder
from src.text_embeddings import caption_sentences, embedding_matrix, standardize
from src.training import split_early_stopping


def _layer_names(model):
    return {layer.name for layer in model.layers}


def test_default_config_keeps_original_architecture():
    model = build_model("multimodal", 500, image_input="features")
    assert model.output_shape == (None, len(CLASSES))
    names = _layer_names(model)
    assert {"image_projection", "text_projection", "bidirectional_lstm",
            "feature_fusion", "class_logits"} <= names
    dense = [l.units for l in model.layers if l.name.startswith("fusion_dense")]
    assert dense == [256, 128]
    assert model.get_layer("bidirectional_lstm").forward_layer.units == 64
    assert model.get_layer("word_embedding").output_dim == 128


@pytest.mark.parametrize("kind", ["image_only", "text_only", "multimodal"])
@pytest.mark.parametrize("backbone", sorted(BACKBONES))
def test_every_kind_and_backbone_has_one_output_per_class(kind, backbone):
    config = ModelConfig(backbone=backbone)
    model = build_model(kind, 100, config=config, image_input="features")
    assert model.output_shape == (None, len(CLASSES))
    if kind != "text_only":
        image_input = model.inputs[0] if kind == "image_only" else model.input["image_features"]
        assert image_input.shape[-1] == feature_dim(backbone)


def test_gru_and_fusion_depth_options():
    model = build_model("multimodal", 100, config=ModelConfig(rnn="gru", fusion_layers=3,
                        fusion_units=512), image_input="features")
    assert "bidirectional_gru" in _layer_names(model)
    assert [l.units for l in model.layers if l.name.startswith("fusion_dense")] == [512, 256, 128]


def test_resnet_preprocessing_matches_keras():
    encoder = image_encoder("resnet50", weights=None)
    pixels = np.random.default_rng(0).uniform(0, 255, (2, *IMAGE_SIZE, 3)).astype("float32")
    ours = encoder.get_layer("preprocess_caffe")(pixels).numpy()
    reference = tf.keras.applications.resnet50.preprocess_input(pixels.copy())
    np.testing.assert_allclose(ours, reference, atol=1e-3)


def test_full_resnet_model_saves_and_loads_without_custom_objects(tmp_path):
    model = build_model("image_only", 10, config=ModelConfig(backbone="resnet50"), weights=None)
    path = tmp_path / "m.keras"
    model.save(path)
    loaded = tf.keras.models.load_model(path, compile=False)
    x = np.random.default_rng(1).uniform(0, 255, (1, *IMAGE_SIZE, 3)).astype("float32")
    np.testing.assert_allclose(model(x).numpy(), loaded(x).numpy(), atol=1e-4)


def test_pretrained_embedding_matrix_is_used_and_can_be_frozen():
    matrix = np.random.default_rng(0).normal(size=(50, 128)).astype("float32")
    model = build_model("text_only", 50, config=ModelConfig(embedding="word2vec_frozen"),
                        embedding_matrix=matrix)
    layer = model.get_layer("word_embedding")
    np.testing.assert_allclose(layer.get_weights()[0], matrix)
    assert not layer.trainable
    with pytest.raises(ValueError):
        build_model("text_only", 50, config=ModelConfig(embedding="word2vec"))


def test_embedding_matrix_alignment():
    vocab = ["", "[UNK]", "dog", "cat", "zebra"]
    vectors = {"dog": np.ones(4, "float32"), "cat": np.full(4, 2, "float32")}
    matrix, coverage = embedding_matrix(vocab, vectors.get, 4)
    assert matrix.shape == (5, 4)
    assert not matrix[0].any()
    assert (matrix[2] == 1).all() and (matrix[3] == 2).all()
    assert coverage == pytest.approx(2 / 3)


def test_caption_sentences_match_vectorizer_standardization():
    assert standardize("A Dog, running!") == ["a", "dog", "running"]
    assert caption_sentences(["A dog runs. . Two cats sit."]) == [["a", "dog", "runs"],
                                                                  ["two", "cats", "sit"]]


def test_word2vec_trains_on_captions():
    pytest.importorskip("gensim")
    from src.text_embeddings import train_word2vec
    model = train_word2vec(["a dog on a bike . a cat on a bus"] * 20, dim=16, epochs=2)
    assert model.wv["dog"].shape == (16,)


def test_early_stopping_split_is_disjoint_and_stratified():
    labels = [[c] for c in CLASSES for _ in range(20)] + [["cat", "dog"]] * 20
    frame = pd.DataFrame({"image_id": range(len(labels)), "labels_list": labels})
    fit, stop = split_early_stopping(frame)
    assert not set(fit.image_id) & set(stop.image_id)
    assert len(fit) + len(stop) == len(frame)
    present = {label for row in stop.labels_list for label in row}
    assert set(CLASSES) <= present


def test_sequence_input_length():
    model = build_model("text_only", 30)
    assert model.input_shape == (None, SEQUENCE_LENGTH)


@pytest.mark.parametrize("backbone", ["resnet50", "mobilenetv2"])
def test_pretrained_weights_load_with_preprocessing_layer(tmp_path, backbone):
    """Regression: weights saved as .h5 must load despite the extra preprocessing layer."""
    application = BACKBONES[backbone][0]
    reference = application(include_top=False, weights=None, input_shape=(*IMAGE_SIZE, 3), pooling="avg")
    rng = np.random.default_rng(0)
    for layer in reference.layers:  # distinctive weights so a silent miss would be caught
        if layer.get_weights():
            layer.set_weights([rng.normal(size=w.shape).astype("float32") * 0.01 for w in layer.get_weights()])
    path = tmp_path / f"{backbone}_notop.weights.h5"
    reference.save_weights(path)
    encoder = image_encoder(backbone, weights=str(path))
    for layer in reference.layers:
        if layer.get_weights():
            for a, b in zip(layer.get_weights(), encoder.get_layer(layer.name).get_weights()):
                np.testing.assert_array_equal(a, b)


def test_transfer_branch_weights_into_fusion_model():
    from src.models import transfer_branch_weights
    config = ModelConfig(rnn="gru")
    image = build_model("image_only", 40, config=config, image_input="features")
    text = build_model("text_only", 40, config=config)
    fusion = build_model("multimodal", 40, config=config, image_input="features")
    copied = transfer_branch_weights(fusion, [image, text])
    assert set(copied) == {"image_projection", "word_embedding", "bidirectional_gru", "text_projection"}
    for name in copied:
        source = image if name == "image_projection" else text
        for a, b in zip(source.get_layer(name).get_weights(), fusion.get_layer(name).get_weights()):
            np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        ModelConfig(fusion_training="bogus")
