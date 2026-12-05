"""Deploy the seven-class inference API as an always-on Hugging Face Space.

What it does, in order:
1. Tags the current state of the private model repository as `six-class-v1`
   (so the old models stay retrievable), then uploads the seven-class models.
2. Creates (or updates) a Docker Space that runs src/api/main.py.
3. Sets the Space variables and the read-only token secret the API needs.
4. Optionally waits until /api/models/status reports ready.

Run `hf auth login` (or `huggingface-cli login`) first with a WRITE token.
The script then asks for a separate READ-only token for the Space; it is sent
straight to Hugging Face as a Space secret and is never printed or saved.

Usage:
    python -m scripts.deploy_huggingface --wait
"""
from __future__ import annotations

import argparse
import getpass
import json
import sys
import time
import urllib.request

from huggingface_hub import HfApi

from src.config import CLASSES, MODELS, ROOT

MODEL_FILES = ["image_only.keras", "text_only.keras", "multimodal.keras", "text_vocabulary.json"]
SPACE_FILES = {"README.md": "deploy/huggingface/README.md",
               "Dockerfile": "deploy/huggingface/Dockerfile",
               "requirements.txt": "deploy/huggingface/requirements.txt"}


def space_url(space_id: str) -> str:
    owner, name = space_id.split("/")
    return f"https://{owner}-{name}".lower().replace("_", "-").replace(".", "-") + ".hf.space"


def check_local_models():
    import tensorflow as tf
    for name in MODEL_FILES:
        if not (MODELS / name).is_file():
            sys.exit(f"Missing models/{name}. Train the models first.")
    for name in MODEL_FILES[:3]:
        outputs = tf.keras.models.load_model(MODELS / name, compile=False).output_shape[-1]
        if outputs != len(CLASSES):
            sys.exit(f"models/{name} has {outputs} outputs, expected {len(CLASSES)}. Not uploading.")
    print(f"Local models verified: three models with {len(CLASSES)} outputs each.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-repo", default="Nagaraju271/multimodal-image-text-classification-model")
    parser.add_argument("--space", default=None, help="default: <your username>/multimodal-classifier-api")
    parser.add_argument("--origin", default="https://dnagaraju271.github.io")
    parser.add_argument("--skip-model-upload", action="store_true")
    parser.add_argument("--wait", action="store_true", help="wait until the Space reports ready (up to 20 min)")
    args = parser.parse_args()

    api = HfApi()
    user = api.whoami()["name"]
    space_id = args.space or f"{user}/multimodal-classifier-api"
    print(f"Signed in to Hugging Face as {user}")

    if not args.skip_model_upload:
        check_local_models()
        api.create_repo(args.model_repo, repo_type="model", private=True, exist_ok=True)
        try:
            api.create_tag(args.model_repo, tag="six-class-v1", repo_type="model",
                           tag_message="Six-class models before the seven-class update")
            print("Tagged the previous model version as six-class-v1")
        except Exception as exc:  # tag exists already, or the repository is empty
            print(f"Tag six-class-v1 not created ({type(exc).__name__}); continuing")
        api.upload_folder(repo_id=args.model_repo, repo_type="model", folder_path=str(MODELS),
                          allow_patterns=MODEL_FILES,
                          commit_message="Seven-class models: EfficientNetB0, BiGRU + Word2Vec, two-stage fusion")
        print(f"Uploaded seven-class models to {args.model_repo} (private)")

    api.create_repo(space_id, repo_type="space", space_sdk="docker", private=False, exist_ok=True)
    for target, source in SPACE_FILES.items():
        api.upload_file(path_or_fileobj=str(ROOT / source), path_in_repo=target, repo_id=space_id,
                        repo_type="space", commit_message=f"Update {target}")
    api.add_space_variable(space_id, "HF_MODEL_REPO", args.model_repo)
    api.add_space_variable(space_id, "ALLOWED_ORIGINS", args.origin)
    token = getpass.getpass("Paste a READ-only Hugging Face token for the Space (input hidden): ").strip()
    if not token:
        sys.exit("No token entered; the Space cannot download the private models without it.")
    api.add_space_secret(space_id, "HF_TOKEN", token)
    api.restart_space(space_id, factory_reboot=True)
    url = space_url(space_id)
    print(f"Space {space_id} is building. API address: {url}")

    if args.wait:
        print("Waiting for the Space to build and load the models (first build takes 5-15 minutes)...")
        deadline = time.time() + 20 * 60
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(url + "/api/models/status", timeout=60) as response:
                    status = json.load(response)
                print(f"  status: ready={status.get('ready')}  {status.get('message', '')}")
                if status.get("ready"):
                    print(f"\nSPACE READY: {url}")
                    return 0
            except Exception as exc:
                print(f"  not up yet ({type(exc).__name__})")
            time.sleep(30)
        print("Timed out. Check the build logs on the Space page: https://huggingface.co/spaces/" + space_id)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
