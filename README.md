# geoprobe: do LLMs represent geometry while they solve geometry problems?

This is a Gurnee & Tegmark-style probing study ("Language Models Represent Space and Time",
arXiv:2310.02207) applied to math. We give an open-weight model geometry problems and save
its hidden states at every layer. Then we train small linear probes to read out quantities
the problem never states, such as the distance between two points or a rectangle's missing
side. If a probe can recover those quantities, and beats a baseline that only sees the
numbers in the prompt, the model computed them internally.

**You don't train the LLM.** It stays frozen. You only train linear probes, which are ridge
regressions that take about a second each on a CPU.

## Files

| File | What it does |
|---|---|
| `make_dataset.py` | Generates synthetic geometry problems with hidden "target" quantities |
| `extract_activations.py` | Runs the model and saves hidden states (`--mode prompt` or `--mode trace`) |
| `generate_traces.py` | Phase 2: lets the model reason (thinking mode) and saves the exact tokens |
| `train_probes.py` | Trains per-layer probes and baselines; writes `results.csv` and plots |
| `common.py` | Shared helpers (chat template, answer parsing) |
| `config.sh` | Where big files go and which model to use. **Edit once.** |
| `setup_env.sh` | One-time Python environment and model download |
| `run_phase1.sbatch`, `run_phase2.sbatch` | Slurm jobs for Nexus |
| `tests/smoke_test.sh` | CPU-only check of the dataset + probe code using fake activations |
| `CLAUDE.md`, `docs/RESEARCH_NOTES.md` | Full project context, data formats, status, roadmap |

## The dataset

`python make_dataset.py` writes about 7,000 problems in 5 families:

| Family | Asked | Hidden targets the probe looks for |
|---|---|---|
| `midpoint` | x of midpoint | mid_x, mid_y, dx. **Control:** all are linear in the stated numbers |
| `distance` | distance AB | dist, dist², abs_dx, abs_dy |
| `triangle_area` | area | area, perimeter, longest side, orientation (yes/no) |
| `circle_inside` | inside? (yes/no) | inside, distance to center, margin (distance − radius) |
| `rect_diagonal` | area | **height**, which is never stated or asked: it's the intermediate step |

Each problem stores `prompt_numbers`, the numbers written in the prompt, which feed the
baselines. Problems with the same numbers always fall in the same train/test split.

