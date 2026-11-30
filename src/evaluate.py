"""Generate resumable predictions or score a complete external prediction file."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from src.grpo_data import extract_sql, records
from src.execute import check_sql, execute_query
from src.prompts import SCHEMA_FORMATS

BASE = "Qwen/Qwen2.5-Coder-3B"


def read_predictions(path):
    predictions = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = str(row["id"])
        if key in predictions:
            raise ValueError(f"Duplicate prediction ID {key}")
        predictions[key] = row["sql"]
    return predictions


def generate(args, examples, path):
    from peft import PeftModel
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    identity = {
        "model": args.model, "adapter": args.adapter, "max_new_tokens": args.max_new_tokens,
        "prompt_hash": hashlib.sha256(json.dumps(examples).encode()).hexdigest(),
    }
    manifest = path.with_suffix(path.suffix + ".manifest.json")
    if path.exists() and (not manifest.exists() or json.loads(manifest.read_text()) != identity):
        raise ValueError("Prediction file already exists with a different generation configuration")
    manifest.write_text(json.dumps(identity, indent=2))
    completed = read_predictions(path) if path.exists() else {}
    pending = [row for row in examples if row["id"] not in completed]
    if not pending:
        return completed
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for generation")
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    ).to("cuda")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    with path.open("a", encoding="utf-8") as output, torch.inference_mode():
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            inputs = tokenizer([row["prompt"] for row in batch], padding=True,
                               return_tensors="pt").to("cuda")
            tokens = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                    do_sample=False, pad_token_id=tokenizer.pad_token_id)
            tails = tokens[:, inputs["input_ids"].shape[1]:]
            for row, raw in zip(batch, tokenizer.batch_decode(tails, skip_special_tokens=True)):
                sql = extract_sql(raw)
                completed[row["id"]] = sql
                output.write(json.dumps({"id": row["id"], "sql": sql, "completion": raw}) + "\n")
            output.flush()
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["gold", "score", "generate"])
    parser.add_argument("--data", required=True)
    parser.add_argument("--db-root", required=True)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=BASE)
    parser.add_argument("--adapter")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--no-evidence", action="store_true")
    parser.add_argument("--schema-format", choices=SCHEMA_FORMATS, default="ddl",
                        help="Must match the format the adapter was trained with")
    args = parser.parse_args()
    examples = list(records(args.data, args.db_root, not args.no_evidence,
                            args.schema_format))[:args.limit]
    ids = {row["id"] for row in examples}
    if not examples or len(ids) != len(examples):
        parser.error("Expected a nonempty dataset with unique IDs")
    if args.mode != "gold" and args.predictions is None:
        parser.error("--predictions is required in score and generate modes")
    predictions = {row["id"]: row["gold_sql"] for row in examples}
    if args.mode == "generate":
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        predictions = generate(args, examples, args.predictions)
    elif args.mode == "score":
        predictions = read_predictions(args.predictions)
    if set(predictions) != ids:
        parser.error("Predictions must contain exactly the selected dataset IDs")

    counts = defaultdict(list)
    details = []
    for row in examples:
        gold, gold_error = execute_query(row["db_path"], row["gold_sql"], args.timeout)
        sql = predictions[row["id"]]
        correct, error = (False, None) if gold_error else check_sql(
            row["db_path"], sql, gold, args.timeout)
        for group in ("all", "difficulty/" + row["difficulty"]):
            counts[group].append(correct)
        details.append({"id": row["id"], "difficulty": row["difficulty"],
                        "correct": correct, "error": error, "gold_error": gold_error})
    result = {
        "metrics": {key: {"correct": sum(group), "total": len(group),
                          "execution_accuracy": sum(group) / len(group)}
                    for key, group in counts.items()},
        "gold_errors": sum(row["gold_error"] is not None for row in details),
        "examples": details,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "examples"}, indent=2))


if __name__ == "__main__":
    main()
