import numpy as np
import pytest
import tensorflow as tf

from src.captions import NO_CAPTION, augment_caption_tf, mask_class_words
from src.models import ModelConfig
from src.text_embeddings import standardize

CAPTION = "A man riding a Motorcycle past two buses. . Two dogs and a puppy near bikes."


def test_mask_removes_class_words_and_synonyms_only():
    assert standardize(mask_class_words(CAPTION)) == standardize(
        "A riding a past two . . Two and a near .")  # "man" is a person word


def test_tf_masking_matches_python_masking():
    out = augment_caption_tf(tf.constant(CAPTION), mask_prob=1.0, drop_prob=0.0).numpy().decode()
    assert standardize(out) == standardize(mask_class_words(CAPTION))


def test_tf_augmentation_probabilities():
    tf.random.set_seed(0)
    outputs = [augment_caption_tf(tf.constant(CAPTION), 0.3, 0.2).numpy().decode() for _ in range(400)]
    dropped = np.mean([o == NO_CAPTION for o in outputs])
    kept = np.mean([o == CAPTION for o in outputs])
    assert 0.12 < dropped < 0.28 and 0.42 < kept < 0.58
    assert augment_caption_tf(tf.constant(CAPTION), 0.0, 0.0).numpy().decode() == CAPTION


def test_config_rejects_invalid_augmentation():
    with pytest.raises(ValueError):
        ModelConfig(caption_mask_prob=0.8, caption_drop_prob=0.5)
