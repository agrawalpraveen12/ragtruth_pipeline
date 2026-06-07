#!/bin/bash
# run_pipeline.sh — Run the full pipeline after D/E rerun
# From hallu_rag/ root with venv activated:
#   bash systems/run_pipeline.sh

set -e
cd "$(dirname "$0")/.."

echo "=== Step 1: Score all raw_v2 files ==="
python detection/run_detection_v2.py

echo "=== Step 2: Run experiments & figures ==="
python experiments/run_all_experiments.py

echo "=== Step 3: Run multi-model pipeline (llama/mistral/gemma) ==="
python systems/run_all_models.py

echo "=== Step 4: Score new model files ==="
python detection/run_detection_v2.py

echo "=== Step 5: Regenerate experiments with all model data ==="
python experiments/run_all_experiments.py

echo "=== Step 6: Check phases ==="
python check_phases.py

echo "=== PIPELINE COMPLETE ==="
