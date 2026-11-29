"""Record adapter used by evaluation and GRPO. Prompts come from src.prompts."""
from pathlib import Path

from src.data import load_examples, resolve_db_path
from src.prompts import build_prompt, extract_sql, format_schema  # noqa: F401  (re-exported)


def schema(path):
    """Backward-compatible alias for the full DDL schema."""
    return format_schema(path, "ddl")


def records(filename, db_root, use_evidence=True, schema_format="ddl"):
    root = Path(db_root).resolve(strict=True)
    for index, item in enumerate(load_examples(filename)):
        db_path = resolve_db_path(root, item["db_id"])
        evidence = item.get("evidence", "") if use_evidence else ""
        yield {
            "id": str(item.get("question_id", index)),
            "db_path": str(db_path),
            "difficulty": item.get("difficulty") or "unknown",
            "gold_sql": item.get("SQL") or item["query"],
            "prompt": build_prompt(item["question"], format_schema(db_path, schema_format),
                                   evidence),
        }
