# Settings shared by setup_env.sh and the sbatch scripts. Edit once.

# Where big files go (Python env, model weights, activations).
#   Regular UMIACS account: network scratch, 200GB.
#   Class account: there is no nexus-scratch. Ask your TA for class-project storage
#   (/fs/class-projects/<semester><year>/<course>/<you>) and put that path in WORK below.
#   Your class home directory is only 30GB.
if [ -z "${WORK:-}" ]; then
  if [ -d "/fs/nexus-scratch/$USER" ]; then
    WORK="/fs/nexus-scratch/$USER/geoprobe_work"
  else
    WORK="/fs/class-projects/fall2026/cmsc848k/nthoma14/geoprobe_work"
  fi
fi
export WORK
export HF_HOME="$WORK/hf_cache"     # keep model downloads out of your home quota
ENV="$WORK/venv"

# Which model to probe. Start small, then scale up:
#   Qwen/Qwen3-1.7B (~3.4GB)  ->  Qwen/Qwen3-4B  ->  Qwen/Qwen3-8B (~16GB)
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
TAG="$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')"

mkdir -p "$WORK" "$HF_HOME"
