"""Fallback prompt adapter. Keep the same prompt contract across all methods."""
import json
import re
import sqlite3
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=128)
def schema(path):
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as connection:
        rows = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type IN ('table', 'view') "
            "AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY name"
        ).fetchall()
    connection.close()
    return "\n".join(ddl + ";" for (ddl,) in rows)


def records(filename, db_root, use_evidence=True):
    path = Path(filename)
    raw = path.read_text(encoding="utf-8")
    items = [json.loads(line) for line in raw.splitlines() if line.strip()] if (
        path.suffix == ".jsonl"
    ) else json.loads(raw)
    root = Path(db_root).resolve(strict=True)
    for index, item in enumerate(items):
        db_id = item["db_id"]
        db_path = (root / db_id / (db_id + ".sqlite")).resolve(strict=True)
        if not db_path.is_relative_to(root):
            raise ValueError(f"Database outside root: {db_id}")
        evidence = item.get("evidence", "") if use_evidence else ""
        prompt = (
            "Write one read-only SQLite query that answers the question. "
            "Return SQL only.\n\n"
            f"Schema:\n{schema(db_path)}\n\nQuestion: {item['question']}\n"
            + (f"Evidence: {evidence}\n" if evidence else "")
            + "SQL:\n"
        )
        yield {
            "id": str(item.get("question_id", index)),
            "db_path": str(db_path),
            "difficulty": item.get("difficulty") or "unknown",
            "gold_sql": item.get("SQL") or item["query"],
            "prompt": prompt,
        }


def extract_sql(text):
    text = text.strip()
    fence = re.fullmatch(r"```(?:sql|sqlite)?\s*(.*?)\s*```", text, re.I | re.S)
    if fence:
        text = fence[1].strip()
    return re.sub(r"^SQL:\s*", "", text, count=1, flags=re.I)
