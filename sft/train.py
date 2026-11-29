"""Single-GPU QLoRA supervised fine-tuning on gold SQL using TRL's SFTTrainer.

Loss is computed on the SQL completion only; the prompt (instruction, schema,
question, evidence) is masked. Prompts come from the shared builder in
``src.prompts`` so SFT and GRPO adapters are evaluated on identical inputs.
"""
import argparse
import json
import random
from pathlib import Path

from src.evaluate import BASE
from src.execute import execute_query
from src.grpo_data import records
from src.prompts import SCHEMA_FORMATS


def prepare_examples(rows, count_tokens, eos_token, max_length, timeout=5, limit=None,
                     subset_seed=42):
    """Turn shared records into prompt/completion pairs and drop unusable ones.

    Skips examples whose gold SQL fails to execute (bad labels) and examples
    longer than ``max_length`` tokens, which would otherwise be truncated
    mid-SQL. Returns ``(examples, stats)``.
    """
    rows = list(rows)
    random.Random(subset_seed).shuffle(rows)
    target = limit or len(rows)
    examples, stats = [], {"long_examples_skipped": 0, "gold_errors_skipped": 0}
    for row in rows:
        completion = row["gold_sql"].strip() + eos_token
        if count_tokens(row["prompt"] + completion) > max_length:
            stats["long_examples_skipped"] += 1
            continue
        _, error = execute_query(row["db_path"], row["gold_sql"], timeout)
        if error:
            stats["gold_errors_skipped"] += 1
            continue
        examples.append({"prompt": row["prompt"], "completion": completion})
        if len(examples) >= target:
            break
    return examples, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Training JSON (e.g. data/splits/train.json)")
    parser.add_argument("--db-root", required=True)
    parser.add_argument("--val-data", help="Validation JSON from the same db root, for eval loss")
    parser.add_argument("--val-limit", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=BASE)
    parser.add_argument("--schema-format", choices=SCHEMA_FORMATS, default="ddl")
    parser.add_argument("--no-evidence", action="store_true")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, help="LoRA alpha (default: 2 * rank)")
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--subset-seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--steps", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=3456,
                        help="Prompt + SQL tokens; matches GRPO's 3072 prompt + 384 completion")
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              set_seed)
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    if torch.cuda.device_count() != 1:
        raise RuntimeError("This configuration expects exactly one visible CUDA GPU")
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

    def count_tokens(text):
        return len(tokenizer(text)["input_ids"])

    def load(path, limit):
        rows = records(path, args.db_root, not args.no_evidence, args.schema_format)
        return prepare_examples(rows, count_tokens, tokenizer.eos_token, args.max_length,
                                args.timeout, limit, args.subset_seed)

    train, train_stats = load(args.data, args.limit)
    if not train:
        raise RuntimeError("No training examples passed preflight")
    val, val_stats = load(args.val_data, args.val_limit) if args.val_data else ([], {})

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "run.json"
    config = {k: v for k, v in vars(args).items() if k not in {"output", "resume", "wandb"}}
    config.update(method="sft-qlora", train_examples=len(train), val_examples=len(val),
                  **train_stats, **{f"val_{k}": v for k, v in val_stats.items()})
    checkpoint = get_last_checkpoint(str(args.output))
    if args.resume:
        if not checkpoint or not manifest.exists() or json.loads(manifest.read_text()) != config:
            raise RuntimeError("Resume needs a checkpoint and an identical run configuration")
    elif any(args.output.iterdir()):
        raise RuntimeError("Output already contains a run. Use a fresh path or --resume.")
    manifest.write_text(json.dumps(config, indent=2) + "\n")

    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, attn_implementation="sdpa", device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
        ),
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(train),
        eval_dataset=Dataset.from_list(val) if val else None,
        peft_config=LoraConfig(
            r=args.rank, lora_alpha=args.alpha or 2 * args.rank, lora_dropout=args.dropout,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        ),
        args=SFTConfig(
            output_dir=str(args.output), seed=args.seed, data_seed=args.seed,
            completion_only_loss=True, packing=False, max_length=args.max_length,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs, max_steps=args.steps,
            learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
            optim="paged_adamw_8bit", bf16=bf16, fp16=not bf16,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            eval_strategy="steps" if val else "no", eval_steps=args.save_steps,
            logging_steps=10, save_steps=args.save_steps, save_total_limit=2,
            report_to="wandb" if args.wandb else "none",
        ),
    )
    result = trainer.train(resume_from_checkpoint=checkpoint if args.resume else None)
    trainer.save_model(str(args.output / "adapter"))
    trainer.save_metrics("train", result.metrics)
    if val:
        trainer.save_metrics("eval", trainer.evaluate())
    trainer.save_state()


if __name__ == "__main__":
    main()
