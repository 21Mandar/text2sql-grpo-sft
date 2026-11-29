# Harsha's CS6120 text-to-SQL implementation

Target completion is **December 8, 2026**. This package covers the GRPO method,
shared execution checker and evaluator, and untuned BIRD baseline. SFT and
the commercial baseline belong to Person A. Integration with the existing
private repo and its shared prompt code is pending.

## 1. Integrate and check on CPU

Review `src/execute.py` against the repository's existing checker before merging.
This version exposes `run_sql(db_path, sql, timeout)` and
`check_sql(db_path, predicted_sql, gold_rows, timeout)`. Keep a common prompt
format and model checkpoint with Person A before generating study results.
The fallback adapter in `src/grpo_data.py` uses SQLite DDL and includes available
BIRD evidence. It defaults to the plain base checkpoint `Qwen/Qwen2.5-Coder-3B`.
If the team picks an Instruct checkpoint, update the shared prompt adapter to
render that tokenizer's chat template consistently across methods.

Use Python 3.11. Commands run from the checkout or unpacked package root.
The BIRD database root is the directory containing `<db_id>/<db_id>.sqlite`.
Pass the original train/dev JSON paths from your download.

```bash
python -m unittest discover -s tests -v
python -m src.evaluate gold --data "$DEV_JSON" --db-root "$DEV_DB" \
  --output results/bird-gold.json
```

Review `gold_errors` before training. The evaluator compares unordered **sets
of rows**, ignores duplicates, and counts failures in the denominator. It imposes
a configurable SQLite progress deadline and a 100,000-row cap. Record these
choices. Check parity with the official BIRD scorer on the same sample before
using the scores as BIRD benchmark results. Record any differences and the
official scorer version. The deadline is checked during SQLite VM instructions
and is approximate. A shaped reward can favor queries that execute but return
unrelated results, so choose the winning reward using execution accuracy.

External predictions use JSONL with one row per selected dataset example,
each containing `{"id":"0","sql":"SELECT ..."}`. IDs are BIRD question IDs
where supplied and zero-based input row indices otherwise. Spider-format
records use `query` and typically have no evidence. Use `--no-evidence`
for the optional BIRD evidence ablation. Report Spider results as scores
under this execution checker unless official Spider evaluation is also run.

## 2. Explorer setup after access is active

Confirm with the course whether TRL's trainer is permitted. On Explorer,
create a venv with a CUDA-compatible PyTorch installation using the pinned
dependencies and stage the same model snapshot for training and evaluation.
Set `MODEL` to that snapshot's absolute path. Stage BIRD train and dev
separately and use absolute paths for the JSONs, databases, and venv.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-grpo.txt
export TEXT2SQL_VENV="$PWD/.venv"
GPU_ARGS=(--partition=gpu --gres=gpu:1)
```

Check partition, account, GPU type, and time limits against your allocation.
Add the account to `GPU_ARGS` if the allocation requires it. Request a
BF16-capable GPU with at least 40 GB VRAM as a starting point. This is a
single-GPU configuration using standard LoRA and Transformers generation.
The same Python modules can run on a single-GPU fallback outside Slurm.

## 3. Run baseline and smoke test first

```bash
sbatch "${GPU_ARGS[@]}" --time=04:00:00 grpo/explorer.sbatch \
  src.evaluate generate --model "$MODEL" --data "$DEV_JSON" --db-root "$DEV_DB" \
  --predictions results/base-bird.jsonl --output results/base-bird.json

sbatch "${GPU_ARGS[@]}" --time=02:00:00 grpo/explorer.sbatch \
  grpo.train --model "$MODEL" --data "$TRAIN_JSON" --db-root "$TRAIN_DB" \
  --seed 42 --reward binary --limit 200 --steps 10 --output runs/smoke
```

These walltimes are submission examples. Use the smoke log to size subsequent
jobs. Inspect GPU memory, completion lengths, rewards, and training step time.
Ten optimizer steps check the pipeline on a pool of about 200 examples.
Remove `--steps 10` for a full pass through that smoke pool.
Gold SQL is passed to the reward callback to compute the reference result.
The policy receives the prompt only. Each group contains four sampled
completions. Binary rewards are 1 for a result match and 0 otherwise.
Shaped rewards add 0.1 for successful execution with an incorrect result.

## 4. Compare rewards and run final seeds

Use a fixed train-only pilot validation split, saved before running either
reward. Exclude those examples from pilot training and keep the BIRD dev set
for final evaluation. Compare both rewards using seed 42, the same training
data, and the same optimizer step budget. Evaluate their adapters on the
pilot validation split with `src.evaluate generate --adapter RUN/adapter`.
Keep the subset selection seed at 42 throughout. Report the subset size
and step budget if GPU time limits the run.

Then submit one job per seed using the chosen reward. Use full BIRD train
if timing permits. Set a fixed `--limit` and `--steps` on all three jobs if
the Dec 8 deadline requires a smaller run.

```bash
for seed in 42 43 44; do
  sbatch "${GPU_ARGS[@]}" --time=24:00:00 grpo/explorer.sbatch \
    grpo.train --model "$MODEL" --data "$TRAIN_JSON" --db-root "$TRAIN_DB" \
    --seed "$seed" --reward "$WINNING_REWARD" --output "runs/final-$seed"
done
```

For each final adapter, generate BIRD dev predictions with the baseline
command, adding `--adapter "runs/final-$seed/adapter"` and using distinct
prediction and result paths per seed. The evaluator resumes a completed
prefix when generation is rerun against the same configuration. Keep each
run directory and prediction path assigned to one job. Resume interrupted
training with the same arguments plus `--resume` once a checkpoint exists.
Save the per-seed scores, mean, sample standard deviation, per-difficulty
counts, raw outputs, and logs. Reuse the evaluator for the SFT adapters and
the teammate's commercial prediction file.

## Deadline plan

| Date | Completion target |
| --- | --- |
| Nov 24–30 | Merge checker and prompt contract, verify official scorer parity, stage BIRD and model. |
| Dec 1–2 | Run baseline and GRPO smoke. If Explorer access is still pending, use the course-approved single-GPU fallback and size the runs from its throughput. |
| Dec 3–4 | Run matched reward pilots and choose the final reward. |
| Dec 5–7 | Run three seeds and evaluate BIRD dev. Prioritize finishing all three seeds at a shared budget. |
| Dec 8 | Deliver metrics, per-example error analysis, run logs, and the AI usage entry. Attempt SFT→GRPO only if the core runs and write-up are complete. |

Development verification used synthetic SQLite data. BIRD-wide scoring,
official scorer parity, and CUDA training require the datasets and compute.
AI assistance generated this implementation, tests, and runbook.
