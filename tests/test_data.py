import pytest

from src.config import CATEGORY_TO_CLASS, CLASSES
from src.data_pipeline import class_image_counts, label_matrix
from src.data_pipeline import load_manifest, _stratified_subset


def test_candidate_category_map_is_unique():
    assert len(CATEGORY_TO_CLASS) == len(CLASSES)
    assert CLASSES == [
        "bicycle", "bird", "bus", "cat", "dog", "horse", "motorcycle"
    ]


def test_label_matrix_encodes_multiple_labels():
    import pandas as pd
    frame = pd.DataFrame({"labels_list": [["cat", "bicycle"], ["dog"]]})
    matrix = label_matrix(frame)
    assert matrix.tolist() == [
        [1, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0],
    ]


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



def test_stratified_subset_is_reproducible_and_covers_seven_classes():
    from collections import Counter
    from src.config import CLASSES

    rows = []
    image_id = 1

    # Supply enough examples in each single-label stratum.
    for name in CLASSES:
        for _ in range(12):
            rows.append({"image_id": image_id, "labels": [name]})
            image_id += 1

    # Supply enough multi-label examples for the configured quota.
    for index in range(12):
        rows.append({
            "image_id": image_id,
            "labels": [CLASSES[index % len(CLASSES)],
                       CLASSES[(index + 1) % len(CLASSES)]],
        })
        image_id += 1

    first = _stratified_subset(rows, limit=75, seed=123)
    second = _stratified_subset(rows, limit=75, seed=123)

    first_ids = [row["image_id"] for row in first]
    second_ids = [row["image_id"] for row in second]

    assert len(first) == 75
    assert first_ids == second_ids
    assert len(first_ids) == len(set(first_ids))

    single_counts = Counter(
        row["labels"][0]
        for row in first
        if len(row["labels"]) == 1
    )
    assert set(single_counts) == set(CLASSES)
    assert min(single_counts.values()) >= 9
    assert sum(len(row["labels"]) > 1 for row in first) == 10


def test_stratified_subset_rejects_insufficient_class_candidates():
    rows = []
    image_id = 1

    # The first six single-label strata have enough examples; motorcycle does not.
    for name in CLASSES[:-1]:
        for _ in range(12):
            rows.append({"image_id": image_id, "labels": [name]})
            image_id += 1

    # Include enough multi-label candidates so the missing stratum is the failure.
    for index in range(12):
        rows.append({
            "image_id": image_id,
            "labels": [CLASSES[index % 6], CLASSES[(index + 1) % 6]],
        })
        image_id += 1

    with pytest.raises(ValueError, match="Not enough motorcycle-only candidates"):
        _stratified_subset(rows, limit=75, seed=42)


def test_candidates_split_into_images_with_and_without_classes(tmp_path):
    import json
    from src.data_pipeline import _candidates

    instances = {"images": [{"id": i, "file_name": f"{i}.jpg"} for i in (1, 2, 3)],
                 "annotations": [{"image_id": 1, "category_id": 18},   # dog
                                 {"image_id": 2, "category_id": 1}]}   # person only
    captions = {"annotations": [{"image_id": i, "caption": f"caption {i}"} for i in (1, 2)]}
    (tmp_path / "instances_train2017.json").write_text(json.dumps(instances))
    (tmp_path / "captions_train2017.json").write_text(json.dumps(captions))
    with_class = _candidates("train", tmp_path)
    without = _candidates("train", tmp_path, negatives=True)
    assert [(r["image_id"], r["labels"]) for r in with_class] == [(1, ["dog"])]
    # Image 3 has no caption, so it is skipped in both lists.
    assert [(r["image_id"], r["labels"]) for r in without] == [(2, [])]


def test_metrics_report_false_labels_on_images_without_a_class():
    import numpy as np
    from src.metrics import calculate_metrics

    y = np.array([[1, 0, 0, 0, 0, 0, 0], [0] * 7, [0] * 7])
    p = np.array([[0.9] + [0.1] * 6, [0.1] * 7, [0.8] + [0.1] * 6])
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

    labels = [[c] for c in CLASSES for _ in range(10)] + [[]] * 30
    frame = pd.DataFrame({"image_id": range(len(labels)), "labels_list": labels})
    fit, stop = split_early_stopping(frame, fraction=0.2)
    assert sum(not l for l in stop.labels_list) == 6
