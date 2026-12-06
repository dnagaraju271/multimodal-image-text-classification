from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "raw" / "coco2017"
PROCESSED = ROOT / "dataset" / "processed"
MANIFEST = PROCESSED / "manifest.csv"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

# All 80 COCO object categories (name: COCO category id), in COCO order.
# The seven-class version of the project is kept under the Git tag seven-class-v1.
TARGET_CATEGORIES = {
    "person": 1, "bicycle": 2, "car": 3, "motorcycle": 4, "airplane": 5,
    "bus": 6, "train": 7, "truck": 8, "boat": 9, "traffic light": 10,
    "fire hydrant": 11, "stop sign": 13, "parking meter": 14, "bench": 15, "bird": 16,
    "cat": 17, "dog": 18, "horse": 19, "sheep": 20, "cow": 21,
    "elephant": 22, "bear": 23, "zebra": 24, "giraffe": 25, "backpack": 27,
    "umbrella": 28, "handbag": 31, "tie": 32, "suitcase": 33, "frisbee": 34,
    "skis": 35, "snowboard": 36, "sports ball": 37, "kite": 38, "baseball bat": 39,
    "baseball glove": 40, "skateboard": 41, "surfboard": 42, "tennis racket": 43, "bottle": 44,
    "wine glass": 46, "cup": 47, "fork": 48, "knife": 49, "spoon": 50,
    "bowl": 51, "banana": 52, "apple": 53, "sandwich": 54, "orange": 55,
    "broccoli": 56, "carrot": 57, "hot dog": 58, "pizza": 59, "donut": 60,
    "cake": 61, "chair": 62, "couch": 63, "potted plant": 64, "bed": 65,
    "dining table": 67, "toilet": 70, "tv": 72, "laptop": 73, "mouse": 74,
    "remote": 75, "keyboard": 76, "cell phone": 77, "microwave": 78, "oven": 79,
    "toaster": 80, "sink": 81, "refrigerator": 82, "book": 84, "clock": 85,
    "vase": 86, "scissors": 87, "teddy bear": 88, "hair drier": 89, "toothbrush": 90,
}
CLASSES = list(TARGET_CATEGORIES)
CATEGORY_TO_CLASS = {v: k for k, v in TARGET_CATEGORIES.items()}

# Dataset: a random sample of train2017, topped up so every class has at least
# MIN_IMAGES_PER_CLASS examples, and every image of the official val2017 split.
# Random sampling keeps COCO's natural mix, including its photos with none of
# the 80 classes (about 1%), so the models also see "nothing to find".
TRAIN_IMAGES = 16000
VAL_IMAGES = 5000
MIN_IMAGES_PER_CLASS = 150
# Images are stored with their longer side at this size; the models use 224 x 224.
STORED_IMAGE_SIDE = 320

IMAGE_SIZE = (224, 224)
MAX_TOKENS = 20000
SEQUENCE_LENGTH = 60
SEED = 42
THRESHOLD = 0.5
