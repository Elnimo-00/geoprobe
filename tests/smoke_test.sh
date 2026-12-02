#!/bin/bash
# CPU-only end-to-end check of make_dataset.py + train_probes.py using fake activations.
# Runs in about a minute. Does NOT exercise the model code (extract/generate need a GPU).
set -euo pipefail
cd "$(dirname "$0")/.."
T=$(mktemp -d)
python make_dataset.py --n_per_family 400 --out "$T/geometry.jsonl"
python tests/fake_acts.py "$T/geometry.jsonl" "$T/acts_prompt" prompt
python train_probes.py --data "$T/geometry.jsonl" --acts "$T/acts_prompt" --out "$T/res_prompt"
python tests/fake_acts.py "$T/geometry.jsonl" "$T/acts_trace" trace
python train_probes.py --data "$T/geometry.jsonl" --acts "$T/acts_trace" --out "$T/res_trace" --min_items 30
python - "$T" <<'PY'
import sys, pandas as pd
d = pd.read_csv(f"{sys.argv[1]}/res_prompt/results.csv")
dist = d[(d.family == "distance") & (d.target == "dist")]
hid = dist[dist.probe == "hidden"]["main"].max()
lin = dist[dist.probe == "numbers_linear"]["main"].iloc[0]
shuf = dist[dist.probe == "shuffled"]["main"].iloc[0]
print(f"distance/dist: best probe R2={hid:.2f}  linear baseline={lin:.2f}  shuffled={shuf:.2f}")
assert hid > 0.7 and lin < 0.2 and shuf < 0.2, "planted signal not recovered: something is broken"
print("SMOKE TEST PASSED")
PY
echo "outputs in $T"
