# CS6120 text-to-SQL experiments

All three trained models started independently from `Qwen/Qwen2.5-Coder-3B`. Training used BIRD. Final evaluation used BIRD dev and Spider dev. Spider was used only for evaluation.

## Final execution accuracy

| Model | BIRD dev correct | Accuracy | Gain vs. base | Spider dev correct | Accuracy | Gain vs. base |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Untuned Qwen | 415 / 1,504 | 27.59% | 0.00 pp | 654 / 1,032 | 63.37% | 0.00 pp |
| SFT with QLoRA | 751 / 1,504 | 49.93% | +22.34 pp | 700 / 1,032 | 67.83% | +4.46 pp |
| Binary GRPO | 444 / 1,504 | 29.52% | +1.93 pp | 649 / 1,032 | 62.89% | −0.48 pp |
| Shaped GRPO | 430 / 1,504 | 28.59% | +1.00 pp | 652 / 1,032 | 63.18% | −0.19 pp |

Within each benchmark, all four models were scored on the same question IDs. The common set excludes any question whose reference SQL failed or timed out in any of the four reports. This excluded 30 of 1,534 BIRD dev questions and 2 of 1,034 Spider dev questions. Accuracy comes from the project’s SQLite execution checker. Gains are percentage points against untuned Qwen and use exact counts before rounding.

SFT led both benchmarks. Binary and shaped GRPO improved slightly on BIRD and scored slightly below untuned Qwen on Spider. Each training configuration used one seed, and the methods used different step budgets.

## Run settings

- BIRD training and internal validation were split by database using seed 42. The split contained 8,413 training questions across 62 databases and 1,015 validation questions across seven databases before method-specific filters.
- SFT used QLoRA, DDL prompts, rank 16, and 500 update steps. Binary and shaped GRPO each used rank 16 and 200 update steps, with a 1,536-token prompt cap and a 192-token completion cap. The final runs used seed 42.
- The final evaluation used the DDL schema, batch size 2, at most 192 new tokens, and a 15-second query timeout. All four final Spider evaluations ran on the same Apple M5 Pro with PyTorch MPS and FP16.

From the repository root, run the evaluator once per model and benchmark, substituting the paths from your environment. Add `--adapter path/to/adapter` for a trained model.

```bash
python -m src.evaluate generate \
  --model Qwen/Qwen2.5-Coder-3B \
  --data "$DEV_JSON" --db-root "$DEV_DB_ROOT" \
  --schema-format ddl --batch-size 2 --max-new-tokens 192 --timeout 15 \
  --predictions "$OUT.jsonl" --output "$OUT.json"
```

For the final comparison, check that each report contains the same unique question IDs. Intersect the IDs whose `gold_error` is null in all four reports. For each model, count `correct` over that intersection and divide by its size.

## Handoff and run records

- [Detailed presentation handoff](CS6120_Text-to-SQL_Presentation_Handoff.docx)
- [Machine-readable aggregate results](results.csv)
- Final adapter directories in the experiment workspace were `runs/sft-recovery-12580325/adapter`, `runs/grpo-binary-12579286/adapter`, and `runs/grpo-shaped-12579287/adapter`.
- The BIRD evaluation jobs were 12580461 (base), 12602822 (SFT), 12602852 (binary), and 12603514 (shaped). SFT and shaped predictions were graded after the generation jobs ended.
- The full Spider prediction and score files were written locally under `~/cs6120-spider/results/`. This handoff includes the aggregate results.
