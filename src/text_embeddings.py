"""Pretrained word embeddings for the text branch (Word2Vec or GloVe).

Word2Vec is trained with gensim on the captions of the current training
partition only, so no validation caption ever influences the embeddings. GloVe
vectors (e.g. glove.6B.100d.txt from https://nlp.stanford.edu/projects/glove/)
can be used instead if the file is available locally.

The resulting matrix is aligned with the TextVectorization vocabulary:
row 0 is the padding token (zeros), row 1 is [UNK], and row i holds the vector
of vocabulary word i. Words without a pretrained vector get small random values.
"""
from __future__ import annotations

import re
import string

import numpy as np

from src.config import SEED

# Same characters that TextVectorization(standardize="lower_and_strip_punctuation") removes.
_PUNCTUATION = re.compile("[%s]" % re.escape(string.punctuation))


def standardize(text: str) -> list[str]:
    return _PUNCTUATION.sub("", text.lower()).split()


def caption_sentences(captions) -> list[list[str]]:
    """Split each joined caption string into its individual sentences.

    The manifest joins the five COCO captions of an image with " . ", so
    splitting on full stops keeps Word2Vec context windows inside one caption.
    """
    sentences = []
    for caption in captions:
        for part in str(caption).split("."):
            tokens = standardize(part)
            if tokens:
                sentences.append(tokens)
    return sentences


def train_word2vec(captions, dim=128, window=5, min_count=2, epochs=20, sg=1, seed=SEED):
    from gensim.models import Word2Vec

    sentences = caption_sentences(captions)
    if not sentences:
        raise ValueError("No caption text available to train Word2Vec.")
    # workers=1 makes training deterministic for a given seed.
    return Word2Vec(
        sentences=sentences, vector_size=dim, window=window, min_count=min_count,
        sg=sg, epochs=epochs, seed=seed, workers=1,
    )


def load_glove(path, dim):
    vectors = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip().split(" ")
            if len(parts) != dim + 1:
                continue
            vectors[parts[0]] = np.asarray(parts[1:], dtype="float32")
    if not vectors:
        raise ValueError(f"No {dim}-dimensional vectors found in {path}.")
    return vectors


def embedding_matrix(vocabulary, lookup, dim, seed=SEED):
    """Build a (len(vocabulary), dim) matrix; returns (matrix, coverage)."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0.0, 0.05, size=(max(len(vocabulary), 2), dim)).astype("float32")
    matrix[0] = 0.0
    found = 0
    for index, word in enumerate(vocabulary[2:], start=2):
        vector = lookup(word)
        if vector is not None:
            matrix[index] = vector
            found += 1
    coverage = found / max(len(vocabulary) - 2, 1)
    return matrix, coverage


def build_embedding_matrix(kind, vectorizer, train_captions, dim, glove_path=None):
    """Return (matrix, info) for an embedding kind, or (None, info) for "learned"."""
    base = kind.replace("_frozen", "")
    vocabulary = vectorizer.get_vocabulary()
    if base == "learned":
        return None, {"embedding": kind}
    if base == "word2vec":
        model = train_word2vec(train_captions, dim=dim)
        matrix, coverage = embedding_matrix(
            vocabulary, lambda w: model.wv[w] if w in model.wv else None, dim
        )
        return matrix, {"embedding": kind, "coverage": round(coverage, 4),
                        "word2vec_vocabulary": len(model.wv)}
    if base == "glove":
        if not glove_path:
            raise ValueError("GloVe embeddings need --glove-path pointing to e.g. glove.6B.100d.txt")
        vectors = load_glove(glove_path, dim)
        matrix, coverage = embedding_matrix(vocabulary, vectors.get, dim)
        return matrix, {"embedding": kind, "coverage": round(coverage, 4), "glove_path": str(glove_path)}
    raise ValueError(kind)
