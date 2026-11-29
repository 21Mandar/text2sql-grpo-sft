# SFT with QLoRA (Person A)

Same base checkpoint (`Qwen/Qwen2.5-Coder-3B`), prompt builder, evaluator and
execution checker as GRPO. Setup follows `README-HARSHA.md`; install with
`pip install -r requirements-sft.txt` (adds `bitsandbytes`).

## Shared pieces

| Module | What it does |
| --- | --- |
| `src/data.py` | Loads BIRD/Spider into the shared record format (`question`, `evidence`, `SQL`, `db_id`, `db_path`) and makes a **database-level** train/validation split. |
| `src/prompts.py` | Schema formatters (`ddl` = full CREATE TABLE, `compact` = `table(col, ...)` + foreign keys), the prompt builder, and `extract_sql`. |
| `src/grpo_data.py` | Thin adapter over the two modules above. The default `ddl` prompt is byte-identical to the original. |

`extract_sql` now also handles fences that are not the whole output, a
trailing `Question:` block or blank line (base-model run-on), and keeps only the
first statement. GRPO rewards use the same function.

## 1. Split BIRD train once

```bash
python -m src.data split --data "$TRAIN_JSON" --db-root "$TRAIN_DB" \
  --out-dir data/splits --val-fraction 0.1 --seed 42
cp data/splits/split.json configs/bird_split.json   # commit this
```

Both methods use `data/splits/train.json` for training and
`data/splits/val.json` for model selection. BIRD dev stays untouched until final
evaluation.

## 2. Smoke test

```bash
sbatch "${GPU_ARGS[@]}" --time=01:00:00 grpo/explorer.sbatch \
  sft.train --model "$MODEL" --data data/splits/train.json --db-root "$TRAIN_DB" \
  --seed 42 --limit 200 --steps 20 --output runs/sft-smoke
```

## 3. Ablations (seed 42, evaluate on the validation split)

| Run | Flags |
| --- | --- |
| baseline | `--schema-format ddl --rank 16` |
| compact schema | `--schema-format compact --rank 16` |
| no evidence | `--schema-format ddl --rank 16 --no-evidence` |
| rank 8 / 64 | `--rank 8` / `--rank 64` |

```bash
sbatch "${GPU_ARGS[@]}" --time=12:00:00 grpo/explorer.sbatch \
  sft.train --model "$MODEL" --data data/splits/train.json --db-root "$TRAIN_DB" \
  --val-data data/splits/val.json --seed 42 --schema-format ddl --rank 16 \
  --output runs/sft-ddl-r16

python -m src.evaluate generate --model "$MODEL" --adapter runs/sft-ddl-r16/adapter \
  --data data/splits/val.json --db-root "$TRAIN_DB" --schema-format ddl \
  --predictions results/sft-ddl-r16-val.jsonl --output results/sft-ddl-r16-val.json
```

Always pass the same `--schema-format` and `--no-evidence` to `src.evaluate` that
the adapter was trained with.

## 4. Final seeds on BIRD dev

Run the best config with `--seed 42`, `43`, `44`, then evaluate each adapter on
BIRD dev with distinct prediction/result paths.

## Notes

- Loss is on SQL tokens only (`completion_only_loss=True`); the prompt is masked.
- Examples whose gold SQL fails or that exceed `--max-length` tokens are skipped
  and counted in `run.json`.
- Training loads the base model in 4-bit NF4. `src.evaluate` loads it in
  bf16 and applies the adapter, which is the usual way to serve QLoRA adapters.
