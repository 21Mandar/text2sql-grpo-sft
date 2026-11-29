"""Single-GPU, execution-reward LoRA training using TRL GRPO."""
import argparse
import json
import random
from functools import lru_cache
from pathlib import Path

from src.evaluate import BASE
from src.execute import check_sql, execute_query
from src.grpo_data import extract_sql, records


def reward_callback(reward, timeout=5):
    @lru_cache(maxsize=256)
    def reference(db_path, gold_sql):
        return execute_query(db_path, gold_sql, timeout)

    def execution_reward(completions, db_path, gold_sql, **kwargs):
        scores = []
        for completion, path, target in zip(completions, db_path, gold_sql, strict=True):
            gold, gold_error = reference(path, target)
            if gold_error:
                raise RuntimeError(f"Gold SQL failed during training for {path}: {gold_error}")
            correct, error = check_sql(path, extract_sql(completion), gold, timeout)
            scores.append(1.0 if correct else float(reward == "shaped" and error is None) * 0.1)
        return scores

    return execution_reward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--db-root", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=BASE)
    parser.add_argument("--reward", choices=["binary", "shaped"], default="binary")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--subset-seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--steps", type=int, default=-1)
    parser.add_argument("--prompt-tokens", type=int, default=3072)
    parser.add_argument("--completion-tokens", type=int, default=384)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer

    if torch.cuda.device_count() != 1:
        raise RuntimeError("This configuration expects exactly one visible CUDA GPU")
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    rows = list(records(args.data, args.db_root))
    eligible = []
    long_prompts = gold_errors = 0
    # Keep experiment subsets identical across optimization seeds and reward designs.
    random.Random(args.subset_seed).shuffle(rows)
    target = args.limit or len(rows)
    for row in rows:
        if len(tokenizer(row["prompt"])["input_ids"]) > args.prompt_tokens:
            long_prompts += 1
            continue
        _, error = execute_query(row["db_path"], row["gold_sql"], args.timeout)
        if error:
            gold_errors += 1
            continue
        eligible.append({key: row[key] for key in ("prompt", "db_path", "gold_sql")})
        if len(eligible) >= target:
            break
    if not eligible:
        raise RuntimeError("No training examples passed preflight")

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "run.json"
    config = {k: v for k, v in vars(args).items() if k not in {"output", "resume"}}
    config.update(train_examples=len(eligible), long_prompts_skipped=long_prompts,
                  gold_errors_skipped=gold_errors)
    checkpoint = get_last_checkpoint(str(args.output))
    if args.resume:
        if not checkpoint or not manifest.exists() or json.loads(manifest.read_text()) != config:
            raise RuntimeError("Resume needs a checkpoint and an identical run configuration")
    elif any(args.output.iterdir()):
        raise RuntimeError("Output already contains a run. Use a fresh path or --resume.")
    manifest.write_text(json.dumps(config, indent=2) + "\n")

    bf16 = torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        attn_implementation="sdpa",
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_callback(args.reward, args.timeout),
        train_dataset=Dataset.from_list(eligible),
        peft_config=LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        ),
        args=GRPOConfig(
            output_dir=str(args.output), seed=args.seed, data_seed=args.seed,
            per_device_train_batch_size=1, gradient_accumulation_steps=4,
            num_generations=4, num_train_epochs=1, max_steps=args.steps,
            max_prompt_length=args.prompt_tokens, max_completion_length=args.completion_tokens,
            learning_rate=5e-6, beta=0.0, bf16=bf16, fp16=not bf16,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            remove_unused_columns=False, use_vllm=False, logging_steps=1, report_to="none",
            save_steps=25, save_total_limit=2,
        ),
    )
    result = trainer.train(resume_from_checkpoint=checkpoint if args.resume else None)
    trainer.save_model(str(args.output / "adapter"))
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()


if __name__ == "__main__":
    main()
