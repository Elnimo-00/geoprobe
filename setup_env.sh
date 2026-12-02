#!/bin/bash
# One-time setup. Run it inside an interactive GPU job, not on the submission node:
#   regular account: srun --pty --cpus-per-task=4 --mem=16gb --gres=gpu:1 --time=01:00:00 bash
#   class account:   srun --partition=class --account=class --qos=default --pty \
#                         --cpus-per-task=4 --mem=16gb --gres=gpu:1 --time=01:00:00 bash
# then:  bash setup_env.sh
set -euo pipefail
cd "$(dirname "$0")"
source config.sh
echo "Working directory for big files: $WORK"

# Find a Python >= 3.10; otherwise install Miniforge into $WORK
PY=""
for c in python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && \
     "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    PY="$(command -v "$c")"; break
  fi
done
if [ -z "$PY" ]; then
  echo "No Python >= 3.10 found; installing Miniforge into $WORK/miniforge3"
  curl -L -o "$WORK/miniforge.sh" \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$WORK/miniforge.sh" -b -p "$WORK/miniforge3"
  PY="$WORK/miniforge3/bin/python3"
fi
echo "Using $PY ($("$PY" --version))"

"$PY" -m venv "$ENV"
source "$ENV/bin/activate"
pip install --upgrade pip
pip install torch transformers accelerate scikit-learn scipy matplotlib pandas tqdm

python - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__)
print("CUDA available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU in this shell")
EOF

# Download the model now so batch jobs don't all download it at once
python -c "from huggingface_hub import snapshot_download as d; print(d('$MODEL'))"
echo "Setup done. Activate later with: source $ENV/bin/activate"
