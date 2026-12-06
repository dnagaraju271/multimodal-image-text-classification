#!/usr/bin/env bash
# One entry point for the project.
#
#   bash run.sh            test the project, then start the API server (default)
#   bash run.sh test       run the automated tests and the API check only
#   bash run.sh retrain    add photos without any of the classes, retrain and evaluate (about 30 minutes)
#   bash run.sh reproduce  re-run every experiment and the final training (about 2 hours)
#   bash run.sh demo       open the live in-browser demo
#
# It creates the Python environment and downloads the trained models on first use.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

MODE="${1:-server}"
PORT="${PORT:-8000}"
MODEL_REPO="Nagaraju271/multimodal-image-text-classification-model"
DEMO_URL="https://dnagaraju271.github.io/projects/multimodal-classification/live/"

step() { printf '\n==> %s\n' "$1"; }

open_url() { command -v open >/dev/null && open "$1" || echo "Open $1 in your browser."; }

case "$MODE" in
  server|test|retrain|reproduce|demo) ;;
  *) echo "Unknown mode '$MODE'. Use: bash run.sh [server|test|retrain|reproduce|demo]"; exit 1 ;;
esac

if [ "$MODE" = "demo" ]; then
  open_url "$DEMO_URL"
  exit 0
fi

step "Python environment"
if [ ! -x .venv/bin/python ]; then
  PY="$(command -v python3.12 || command -v python3)"
  echo "Creating .venv with $PY"
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
if ! python -c "import tensorflow, keras, fastapi, gensim, sklearn" 2>/dev/null; then
  echo "Installing requirements (first run only, several minutes)"
  python -m pip install -q --upgrade pip
  python -m pip install -q -r requirements.txt
fi
python -c "import tensorflow as tf, keras; print('TensorFlow', tf.__version__, '| Keras', keras.__version__)" 2>/dev/null

step "Trained models"
missing=0
for f in image_only.keras text_only.keras multimodal.keras text_vocabulary.json; do
  [ -f "models/$f" ] || missing=1
done
if [ "$missing" = 1 ]; then
  echo "Downloading the models from the private Hugging Face repository $MODEL_REPO"
  echo "(run 'hf auth login' first if this fails with an authorisation error)"
  python - "$MODEL_REPO" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir="models",
                  allow_patterns=["*.keras", "text_vocabulary.json"])
PY
else
  echo "All three models are present in models/"
fi

run_checks() {
  step "Automated tests"
  python -m pytest -q -p no:warnings
  if [ -f dataset/processed/manifest.csv ]; then
    step "API check with real images"
    python -m scripts.check_api
  else
    echo "Skipping the API check: the dataset is not prepared (python -m src.data_pipeline)."
  fi
}

case "$MODE" in
  server)
    run_checks
    step "API server on http://127.0.0.1:$PORT (press Ctrl+C to stop)"
    (sleep 4 && open_url "http://127.0.0.1:$PORT/docs") &
    python -m uvicorn src.api.main:app --host 127.0.0.1 --port "$PORT"
    ;;
  test)
    run_checks
    ;;
  retrain)
    step "Back up the current models"
    STAMP="$(date +%Y%m%d-%H%M%S)"; mkdir -p "backups/models-$STAMP"
    cp models/*.keras models/*.json "backups/models-$STAMP/" && echo "Saved to backups/models-$STAMP"
    step "Dataset: the same 3,750 photos plus 2,500 photos with none of the classes"
    python -m src.data_pipeline --max-train-images 3000 --max-val-images 750 --workers 8
    step "Train the three models"
    python -m src.train --config results/experiments/best_config.json --epochs 12 --fine-tune
    step "Per-class thresholds chosen on the early-stopping split"; python -m src.thresholds
    step "Bootstrap intervals and caption robustness"; python -m src.analysis
    run_checks
    echo; echo "Done. Results are in results/. Previous models: backups/models-$STAMP"
    ;;
  reproduce)
    run_checks
    [ -f dataset/processed/manifest.csv ] || python -m src.data_pipeline --max-train-images 3000 --max-val-images 750 --workers 8
    step "Cache CNN features";            python -m src.features --backbones efficientnetb0 resnet50
    step "Compare CNNs, RNNs, embeddings"; python -m src.experiments_fast compare
    step "Random search of the fusion head"; python -m src.experiments_fast search
    step "Caption-augmentation study";    python -m src.experiments_fast robust
    step "Final 5-fold cross-validation"; python -m src.experiments_fast cv
    step "Final training and held-out evaluation"
    python -m src.train --config results/experiments/best_config.json --epochs 12 --fine-tune
    step "Per-class thresholds chosen on the early-stopping split"; python -m src.thresholds
    step "Bootstrap intervals and caption robustness"; python -m src.analysis
    echo; echo "Done. Results are in results/."
    ;;
esac
