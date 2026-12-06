"""End-to-end check of the FastAPI service with the trained seven-class models.

Runs the real app in-process (no server or tunnel needed) and verifies:
1. /api/health and /api/models/status (all three models ready, 7 outputs each);
2. /api/predict on val2017 images with no caption, the true COCO caption and a
   deliberately wrong caption: the image-only prediction must be identical in
   all three cases, and text/fusion results appear only when a caption is given;
3. a non-image upload is rejected with HTTP 400.

Usage:  python -m scripts.check_api
"""
from __future__ import annotations

import json
import sys

from fastapi.testclient import TestClient

from src.api.main import app
from src.config import CLASSES, ROOT
from src.data_pipeline import load_manifest

IMAGE_IDS = (7816, 1584, 61108)  # motorcycle; bus; dog + bicycle (val2017)
WRONG_CAPTION = "A cat sleeping on a sofa next to a sleeping cat."


def main():
    client = TestClient(app)
    failures = []

    def check(ok, message):
        print(("  PASS  " if ok else "  FAIL  ") + message)
        if not ok:
            failures.append(message)

    print("Endpoints")
    health = client.get("/api/health")
    check(health.status_code == 200 and health.json().get("status") == "ok", "/api/health returns ok")
    status = client.get("/api/models/status").json()
    check(status.get("ready") is True, f"/api/models/status ready: {status.get('message')}")
    outputs = status.get("model_output_classes", {})
    check(outputs and all(v == len(CLASSES) for v in outputs.values()),
          f"every model has {len(CLASSES)} outputs: {outputs}")

    frame = load_manifest().set_index("image_id")
    image_ids = [i for i in IMAGE_IDS if i in frame.index]
    if not image_ids:  # a reduced manifest: fall back to the first validation images
        image_ids = list(frame[frame.split == "official_val"].index[:3])
    print("\nPredictions (threshold 0.5)")
    for image_id in image_ids:
        row = frame.loc[image_id]
        data = (ROOT / row.image_path).read_bytes()
        true_caption = str(row.caption).split(" . ")[0].strip(" .") + "."
        conditions = {"no caption": "", "true caption": true_caption, "wrong caption": WRONG_CAPTION}
        print(f"\n  image {image_id}  true labels: {sorted(row.labels_list)}")
        image_scores = {}
        for name, caption in conditions.items():
            response = client.post("/api/predict", files={"file": (f"{image_id}.jpg", data, "image/jpeg")},
                                   data={"caption": caption})
            check(response.status_code == 200, f"{name}: HTTP 200")
            if response.status_code != 200:
                continue
            body = response.json()
            results = body["results"]
            expected_mode = "image_only" if not caption else "image_plus_caption"
            check(body["prediction_mode"] == expected_mode, f"{name}: prediction_mode = {expected_mode}")
            check(set(results) == ({"image_only"} if not caption else {"image_only", "text_only", "multimodal"}),
                  f"{name}: returns {sorted(results)}")
            image_scores[name] = results["image_only"]["ranked_classes"]
            line = "  ".join(f"{model}={results[model]['predicted_labels']}" for model in results)
            print(f"        {name:<14} {line}" + (f"   caption: {caption!r}" if caption else ""))
        identical = len(image_scores) == 3 and all(s == image_scores["no caption"] for s in image_scores.values())
        check(identical, "image-only predictions identical across all three caption conditions")

    print("\nInput validation")
    bad = client.post("/api/predict", files={"file": ("notes.txt", b"not an image", "text/plain")})
    check(bad.status_code == 400, f"non-image upload rejected with 400 (got {bad.status_code})")

    print("\n" + ("API CHECK PASSED" if not failures else f"API CHECK FAILED: {len(failures)} problem(s)"))
    for message in failures:
        print("  - " + message)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
