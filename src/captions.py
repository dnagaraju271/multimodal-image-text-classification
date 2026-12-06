"""Caption manipulation shared by training-time augmentation and evaluation.

COCO captions usually name the object directly, so a fusion model can learn to
rely on those words alone. Removing the class words (and synonyms), or the whole
caption, during fusion training forces the model to keep using the image.
"""
from __future__ import annotations

import re

import tensorflow as tf

# Class names and common synonyms seen in COCO captions (checked against the
# Word2Vec nearest neighbours of each class name).
CLASS_WORDS = {
    "bicycle": ["bicycle", "bicycles", "bike", "bikes", "biking", "biker", "bikers", "cyclist",
                "cyclists", "cycle", "cycles", "cycling"],
    "bird": ["bird", "birds", "seagull", "seagulls", "gull", "gulls", "pigeon", "pigeons", "duck",
             "ducks", "parrot", "parrots", "hawk", "hawks", "owl", "owls", "sparrow", "sparrows",
             "goose", "geese", "swan", "swans", "crow", "crows", "eagle", "eagles", "jay"],
    "bus": ["bus", "buses", "busses", "buss", "trolley", "trolleys"],
    "cat": ["cat", "cats", "kitten", "kittens", "kitty", "kitties", "feline", "felines"],
    "dog": ["dog", "dogs", "puppy", "puppies", "pup", "pups", "canine", "canines", "terrier",
            "terriers", "retriever", "retrievers", "shepherd", "shepherds", "shepard"],
    "horse": ["horse", "horses", "pony", "ponies", "foal", "foals", "stallion", "stallions",
              "mare", "mares", "equestrian", "jockey", "jockeys"],
    "motorcycle": ["motorcycle", "motorcycles", "motorbike", "motorbikes", "motorcyclist",
                   "motorcyclists", "moped", "mopeds", "scooter", "scooters"],
}
_WORDS = sorted({w for ws in CLASS_WORDS.values() for w in ws}, key=len, reverse=True)
CLASS_WORD_PATTERN = re.compile(r"\b(" + "|".join(_WORDS) + r")\b", re.IGNORECASE)
# Same pattern in RE2 syntax for tf.strings.regex_replace inside tf.data pipelines.
CLASS_WORD_RE2 = r"(?i)\b(" + "|".join(_WORDS) + r")\b"
# A truly empty string yields a zero-length token sequence in the tf.data
# pipeline, so "no caption" is represented by one out-of-vocabulary word.
NO_CAPTION = "zzznocaptionzzz"


def mask_class_words(caption: str) -> str:
    return re.sub(r"\s+", " ", CLASS_WORD_PATTERN.sub(" ", str(caption))).strip()


def augment_caption_tf(caption, mask_prob: float, drop_prob: float):
    """Inside tf.data: drop the caption with drop_prob, else mask class words with mask_prob."""
    u = tf.random.uniform([])
    masked = tf.strings.regex_replace(caption, CLASS_WORD_RE2, " ")
    return tf.cond(u < drop_prob, lambda: tf.constant(NO_CAPTION),
                   lambda: tf.cond(u < drop_prob + mask_prob, lambda: masked, lambda: caption))
