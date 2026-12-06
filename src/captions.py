"""Caption manipulation shared by training-time augmentation and evaluation.

COCO captions usually name the object directly, so a fusion model can learn to
rely on those words alone. Removing the class words (and synonyms), or the whole
caption, during fusion training forces the model to keep using the image.
"""
from __future__ import annotations

import re

import tensorflow as tf

# Class names and common synonyms seen in COCO captions.
CLASS_WORDS = {
    "person": [
        "person",
        "persons",
        "people",
        "man",
        "men",
        "woman",
        "women",
        "boy",
        "boys",
        "girl",
        "girls",
        "child",
        "children",
        "kid",
        "kids",
        "guy",
        "guys",
        "lady",
        "ladies",
        "player",
        "players",
        "skier",
        "skiers",
        "surfer",
        "surfers",
        "skateboarder",
        "skateboarders",
        "snowboarder",
        "snowboarders",
        "rider",
        "riders",
        "baby",
        "babies",
        "toddler",
        "toddlers",
        "adult",
        "adults",
        "teenager",
        "teenagers",
        "someone",
        "crowd"
    ],
    "bicycle": [
        "bicycle",
        "bicycles",
        "bike",
        "bikes",
        "biking",
        "biker",
        "bikers",
        "cyclist",
        "cyclists",
        "cycling"
    ],
    "car": [
        "car",
        "cars",
        "automobile",
        "automobiles",
        "sedan",
        "sedans",
        "taxi",
        "taxis",
        "cab",
        "cabs",
        "suv"
    ],
    "motorcycle": [
        "motorcycle",
        "motorcycles",
        "motorbike",
        "motorbikes",
        "motorcyclist",
        "motorcyclists",
        "moped",
        "mopeds",
        "scooter",
        "scooters"
    ],
    "airplane": [
        "airplane",
        "airplanes",
        "aeroplane",
        "aeroplanes",
        "plane",
        "planes",
        "jet",
        "jets",
        "airliner",
        "airliners",
        "aircraft"
    ],
    "bus": [
        "bus",
        "buses",
        "busses"
    ],
    "train": [
        "train",
        "trains",
        "locomotive",
        "locomotives",
        "subway"
    ],
    "truck": [
        "truck",
        "trucks",
        "lorry",
        "pickup"
    ],
    "boat": [
        "boat",
        "boats",
        "ship",
        "ships",
        "sailboat",
        "sailboats",
        "canoe",
        "canoes",
        "kayak",
        "kayaks",
        "yacht",
        "yachts",
        "ferry"
    ],
    "traffic light": [
        "traffic light",
        "traffic lights",
        "stoplight",
        "stoplights",
        "traffic signal",
        "traffic signals"
    ],
    "fire hydrant": [
        "fire hydrant",
        "fire hydrants",
        "hydrant",
        "hydrants"
    ],
    "stop sign": [
        "stop sign",
        "stop signs"
    ],
    "parking meter": [
        "parking meter",
        "parking meters",
        "meter",
        "meters"
    ],
    "bench": [
        "bench",
        "benches"
    ],
    "bird": [
        "bird",
        "birds",
        "seagull",
        "seagulls",
        "gull",
        "gulls",
        "pigeon",
        "pigeons",
        "duck",
        "ducks",
        "parrot",
        "parrots",
        "goose",
        "geese",
        "swan",
        "swans"
    ],
    "cat": [
        "cat",
        "cats",
        "kitten",
        "kittens",
        "kitty"
    ],
    "dog": [
        "dog",
        "dogs",
        "puppy",
        "puppies",
        "pup"
    ],
    "horse": [
        "horse",
        "horses",
        "pony",
        "ponies"
    ],
    "sheep": [
        "sheep",
        "lamb",
        "lambs"
    ],
    "cow": [
        "cow",
        "cows",
        "cattle",
        "bull",
        "bulls",
        "calf"
    ],
    "elephant": [
        "elephant",
        "elephants"
    ],
    "bear": [
        "bear",
        "bears"
    ],
    "zebra": [
        "zebra",
        "zebras"
    ],
    "giraffe": [
        "giraffe",
        "giraffes"
    ],
    "backpack": [
        "backpack",
        "backpacks"
    ],
    "umbrella": [
        "umbrella",
        "umbrellas",
        "parasol"
    ],
    "handbag": [
        "handbag",
        "handbags",
        "purse",
        "purses"
    ],
    "tie": [
        "tie",
        "ties",
        "necktie"
    ],
    "suitcase": [
        "suitcase",
        "suitcases",
        "luggage"
    ],
    "frisbee": [
        "frisbee",
        "frisbees"
    ],
    "skis": [
        "skis",
        "ski",
        "skiing"
    ],
    "snowboard": [
        "snowboard",
        "snowboards",
        "snowboarding"
    ],
    "sports ball": [
        "ball",
        "balls",
        "soccer",
        "football",
        "baseball",
        "basketball",
        "volleyball"
    ],
    "kite": [
        "kite",
        "kites"
    ],
    "baseball bat": [
        "baseball bat",
        "bat",
        "bats"
    ],
    "baseball glove": [
        "baseball glove",
        "glove",
        "gloves",
        "mitt"
    ],
    "skateboard": [
        "skateboard",
        "skateboards",
        "skateboarding"
    ],
    "surfboard": [
        "surfboard",
        "surfboards",
        "surfing"
    ],
    "tennis racket": [
        "tennis racket",
        "racket",
        "rackets",
        "racquet",
        "racquets"
    ],
    "bottle": [
        "bottle",
        "bottles"
    ],
    "wine glass": [
        "wine glass",
        "wine glasses"
    ],
    "cup": [
        "cup",
        "cups",
        "mug",
        "mugs"
    ],
    "fork": [
        "fork",
        "forks"
    ],
    "knife": [
        "knife",
        "knives"
    ],
    "spoon": [
        "spoon",
        "spoons"
    ],
    "bowl": [
        "bowl",
        "bowls"
    ],
    "banana": [
        "banana",
        "bananas"
    ],
    "apple": [
        "apple",
        "apples"
    ],
    "sandwich": [
        "sandwich",
        "sandwiches"
    ],
    "orange": [
        "orange",
        "oranges"
    ],
    "broccoli": [
        "broccoli"
    ],
    "carrot": [
        "carrot",
        "carrots"
    ],
    "hot dog": [
        "hot dog",
        "hot dogs",
        "hotdog",
        "hotdogs"
    ],
    "pizza": [
        "pizza",
        "pizzas"
    ],
    "donut": [
        "donut",
        "donuts",
        "doughnut",
        "doughnuts"
    ],
    "cake": [
        "cake",
        "cakes",
        "cupcake",
        "cupcakes"
    ],
    "chair": [
        "chair",
        "chairs"
    ],
    "couch": [
        "couch",
        "couches",
        "sofa",
        "sofas"
    ],
    "potted plant": [
        "potted plant",
        "potted plants",
        "plant",
        "plants"
    ],
    "bed": [
        "bed",
        "beds"
    ],
    "dining table": [
        "dining table",
        "table",
        "tables"
    ],
    "toilet": [
        "toilet",
        "toilets"
    ],
    "tv": [
        "tv",
        "tvs",
        "television",
        "televisions"
    ],
    "laptop": [
        "laptop",
        "laptops",
        "notebook"
    ],
    "mouse": [
        "mouse",
        "mice"
    ],
    "remote": [
        "remote",
        "remotes",
        "controller",
        "controllers"
    ],
    "keyboard": [
        "keyboard",
        "keyboards"
    ],
    "cell phone": [
        "cell phone",
        "cell phones",
        "cellphone",
        "cellphones",
        "phone",
        "phones",
        "smartphone"
    ],
    "microwave": [
        "microwave",
        "microwaves"
    ],
    "oven": [
        "oven",
        "ovens",
        "stove"
    ],
    "toaster": [
        "toaster",
        "toasters"
    ],
    "sink": [
        "sink",
        "sinks"
    ],
    "refrigerator": [
        "refrigerator",
        "refrigerators",
        "fridge",
        "fridges"
    ],
    "book": [
        "book",
        "books"
    ],
    "clock": [
        "clock",
        "clocks"
    ],
    "vase": [
        "vase",
        "vases"
    ],
    "scissors": [
        "scissors"
    ],
    "teddy bear": [
        "teddy bear",
        "teddy bears",
        "teddy"
    ],
    "hair drier": [
        "hair drier",
        "hair dryer",
        "hairdryer",
        "blow dryer"
    ],
    "toothbrush": [
        "toothbrush",
        "toothbrushes"
    ]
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
