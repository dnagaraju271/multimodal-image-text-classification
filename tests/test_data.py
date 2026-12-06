import pytest

from src.config import CATEGORY_TO_CLASS, CLASSES
from src.data_pipeline import class_image_counts, label_matrix
from src.data_pipeline import load_manifest, _coverage_subset


def test_candidate_category_map_is_unique():
    assert len(CATEGORY_TO_CLASS) == len(CLASSES) == 80
    assert CLASSES[:4] == ["person", "bicycle", "car", "motorcycle"]
    assert CLASSES[-1] == "toothbrush"


def test_label_matrix_encodes_multiple_labels():
    import pandas as pd
    frame = pd.DataFrame({"labels_list": [["cat", "bicycle"], ["dog"], []]})
    matrix = label_matrix(frame)
    assert matrix.shape == (3, len(CLASSES))
    assert {CLASSES[i] for i in matrix[0].nonzero()[0]} == {"cat", "bicycle"}
    assert {CLASSES[i] for i in matrix[1].nonzero()[0]} == {"dog"}
    assert matrix[2].sum() == 0


def test_manifest_requires_prepared_data():
    from src.config import MANIFEST
    if not MANIFEST.exists():
        with pytest.raises(FileNotFoundError):
            load_manifest()



def test_class_coverage_counts_in_memory_label_lists():
    import pandas as pd

    frame = pd.DataFrame({
        "labels": [["cat", "bicycle"], ["dog"], ["cat", "dog", "horse"]]
    })
    counts = class_image_counts(frame)
    assert counts["bicycle"] == 1
    assert counts["cat"] == 2
    assert counts["dog"] == 2
    assert counts["horse"] == 1


def test_class_coverage_counts_json_serialized_labels():
    import json
    import pandas as pd

    frame = pd.DataFrame({
        "labels": [json.dumps(["bird", "cat"]), json.dumps(["bird", "bus"])]
    })
    counts = class_image_counts(frame)
    assert counts["bird"] == 2
    assert counts["cat"] == 1
    assert counts["bus"] == 1



def test_coverage_subset_is_reproducible_and_meets_the_minimum_per_class():
    import random
    rng = random.Random(0)
    rows = [{"image_id": i, "labels": rng.sample(CLASSES[:5], rng.randint(0, 2))} for i in range(1, 2001)]
    # Rare classes: a few images each.
    rows += [{"image_id": 3000 + i, "labels": [CLASSES[5 + i % (len(CLASSES) - 5)]]}
             for i in range(3 * (len(CLASSES) - 5))]
    first = _coverage_subset(rows, limit=400, seed=7, min_per_class=3)
    second = _coverage_subset(rows, limit=400, seed=7, min_per_class=3)
    assert [r["image_id"] for r in first] == [r["image_id"] for r in second]
    assert len({r["image_id"] for r in first}) == 400
    counts = class_image_counts(__import__("pandas").DataFrame({"labels": [r["labels"] for r in first]}))
    assert min(counts.values()) >= 3
    assert any(not r["labels"] for r in first)  # images with no class stay in the sample


def test_coverage_subset_rejects_a_minimum_larger_than_the_limit():
    rows = [{"image_id": i, "labels": [c]} for i, c in enumerate(CLASSES * 5)]
    with pytest.raises(ValueError, match="more than limit"):
        _coverage_subset(rows, limit=len(CLASSES) * 2, seed=1, min_per_class=5)


def test_candidates_keep_images_without_a_class(tmp_path):
    import json
    from src.data_pipeline import _candidates

    instances = {"categories": [{"id": k, "name": v} for k, v in CATEGORY_TO_CLASS.items()],
                 "images": [{"id": i, "file_name": f"{i}.jpg"} for i in (1, 2, 3)],
                 "annotations": [{"image_id": 1, "category_id": 18},   # dog
                                 {"image_id": 1, "category_id": 1}]}   # person
    captions = {"annotations": [{"image_id": i, "caption": f"caption {i}"} for i in (1, 2)]}
    (tmp_path / "instances_train2017.json").write_text(json.dumps(instances))
    (tmp_path / "captions_train2017.json").write_text(json.dumps(captions))
    rows = _candidates("train", tmp_path)
    # Image 2 has no object, so its label list is empty; image 3 has no caption and is skipped.
    assert [(r["image_id"], r["labels"]) for r in rows] == [(1, ["dog", "person"]), (2, [])]


def test_metrics_report_false_labels_on_images_without_a_class():
    import numpy as np
    from src.metrics import calculate_metrics

    n = len(CLASSES)
    y = np.array([[1] + [0] * (n - 1), [0] * n, [0] * n])
    p = np.array([[0.9] + [0.1] * (n - 1), [0.1] * n, [0.8] + [0.1] * (n - 1)])
    m = calculate_metrics(y, p)
    assert m["images_without_class"] == 2
    assert m["false_label_rate_without_class"] == 0.5


def test_positive_weights_ignore_images_without_a_class():
    import pandas as pd
    from src.training import positive_weights

    labels = [["cat"], ["dog"], ["cat", "dog"]]
    base = positive_weights(pd.DataFrame({"labels_list": labels}))
    more = positive_weights(pd.DataFrame({"labels_list": labels + [[]] * 10}))
    assert base == more


def test_early_stopping_split_keeps_images_without_a_class():
    import pandas as pd
    from src.training import split_early_stopping

    labels = [[c] for c in CLASSES[:7] for _ in range(10)] + [[]] * 30
    frame = pd.DataFrame({"image_id": range(len(labels)), "labels_list": labels})
    fit, stop = split_early_stopping(frame, fraction=0.2)
    assert sum(not l for l in stop.labels_list) == 6
