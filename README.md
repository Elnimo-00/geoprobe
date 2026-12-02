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

## Step 0: get onto Nexus (once)

1. Connect to the UMD GlobalProtect VPN, then SSH in:
   - Regular UMIACS account: your `nexus<lab>00` host (shown in the Directory CR app)
   - Class account: `ssh <you>@nexusclass.umiacs.umd.edu`
2. Copy this folder over (`scp -r geoprobe <you>@<host>:~/`), or push it to UMIACS GitLab
   and clone it.
3. Open `config.sh` and check `WORK`. Regular accounts default to `/fs/nexus-scratch/$USER`.
   **Class accounts have no scratch space:** ask your TA for class-project storage and put
   that path in `WORK`.
4. `cd geoprobe && mkdir -p logs`, then start an interactive GPU shell
   (class accounts add `--partition=class --account=class --qos=default`):
   ```
   srun --pty --cpus-per-task=4 --mem=16gb --gres=gpu:1 --time=01:00:00 bash
   bash setup_env.sh
   exit
   ```
   Don't run jobs on the submission node itself.

## Step 1: Phase 1, probing after the model reads the problem (start here)

```
sbatch run_phase1.sbatch                      # class account: add --partition=class --account=class --qos=default
squeue -u $USER                               # watch the job
tail -f logs/geoprobe-phase1-<jobid>.out
```

This runs one forward pass per problem, with no generation. It saves hidden states at two
positions: the last token of the problem (`problem_end`) and the token just before the model
starts answering (`prompt_end`). It then trains probes. With Qwen3-1.7B this takes minutes.
After it works, run `MODEL=Qwen/Qwen3-8B sbatch run_phase1.sbatch` to compare model sizes.

**What to look for** in `results/<model>_prompt/probe_*.png`:
- The blue curve (probe R² by layer) should **rise above the dashed line** (linear baseline
  on the stated numbers) for targets like `dist`, `dist_to_center`, and `height`. That's the
  evidence that the model computed the quantity.
- `midpoint` is the sanity check: the baseline already gets it, so the probe should too.
- The × (shuffled-label control) should sit near 0 R² or 0.5 AUROC. If it doesn't, something
  is leaking.
- The dotted degree-2 baseline is deliberately strong. `dist_sq` is exactly degree 2, so it
  will hit 1.0 there.
- Note which layer the curve plateaus at. Tegmark found about halfway through the network.

## Step 2: Phase 2, probing during the reasoning trace (the new part)

```
N_PER_FAMILY=20 sbatch run_phase2.sbatch      # speed test; too few items to train probes
N_PER_FAMILY=200 sbatch run_phase2.sbatch     # the real run
```

The model solves problems in thinking mode. The exact tokens are then replayed and hidden
states are saved at these points: `prompt_end`, `think_10/25/50/75` (fractions of the
`<think>` block), `pre_mention` (the token just before the answer value first appears in the
text), `think_end`, and `final`. Accuracy per family prints at the end of generation.

**What to look for** in `results/<model>_trace_n200/positions_*.png`:
- Is the answer decodable at `pre_mention`, before the model writes it down? That's the
  "answer represented before it's said" finding.
- Does decodability grow during thinking (`prompt_end` → `think_50` → `think_end`)?
- `results.csv` rows with `subset=correct/incorrect`: is the representation worse when the
  model gets the problem wrong? You need at least 20 wrong test answers per family for this,
  so raise `N_PER_FAMILY` if the model is very accurate.

## Caveats to keep in mind (and mention in the presentation)

- Decodable is not the same as used. A probe finding a quantity doesn't prove the model relies
  on it. The causal test is to add the probe direction to the residual stream and see if the
  answer shifts (stretch goal below).
- Once the model has written a number in its trace, a probe can just read that token.
  That's why `pre_mention` matters. But the model may write intermediate steps (√34, say)
  before the rounded answer, so check a few traces by hand.
- The "best layer" is chosen on the test set, which is slightly optimistic. Rerun with
  `--seed 1`, `--seed 2` and report the spread.
- Phase 2 test sets are small (about 40 per family at 200/family), so expect noisy curves.

## Stretch goals

1. **Causal steering:** add α × (probe direction) at the best layer and check whether the
   model's answer moves the way the probe predicts.
2. **Transfer:** train the `dist` probe on `distance`, then test it on `dist_to_center` in
   `circle_inside`. Is there one shared "distance" direction?
3. **Thinking vs non-thinking:** `--no_thinking` in both scripts, then compare.
4. **Real problems:** the MATH dataset's geometry subset, probing for correctness rather than
   specific quantities.
5. **Tie-in with the graph project:** probe whether hidden states at a proof step encode which
   earlier claims it depends on.
