"""BIRD/Spider loading and a database-level train/validation split.

Shared record fields: ``question``, ``evidence``, ``SQL``, ``db_id``,
``db_path``, plus ``difficulty`` and ``question_id`` when the source has them.

Split BIRD train so no database appears in both halves::

    python -m src.data split --data "$TRAIN_JSON" --db-root "$TRAIN_DB" \
        --out-dir data/splits --val-fraction 0.1 --seed 42

Add ``--skip-db-check`` (and drop ``--db-root``) to split from the JSON alone
when the databases are not on this machine; the result is identical.

This writes ``train.json`` and ``val.json`` in the original BIRD format (so
``src.evaluate`` and both trainers read them unchanged) plus ``split.json``
listing the validation databases. ``data/`` is git-ignored, so copy
``split.json`` to ``configs/bird_split.json`` and commit it so both methods
use the same split.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path


def load_examples(filename):
    """Read a BIRD/Spider JSON array or a JSONL file into a list of dicts."""
    path = Path(filename)
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    return json.loads(raw)


def resolve_db_path(root, db_id):
    """``<root>/<db_id>/<db_id>.sqlite``, refusing paths that escape the root."""
    root = Path(root).resolve(strict=True)
    db_path = (root / db_id / f"{db_id}.sqlite").resolve(strict=True)
    if not db_path.is_relative_to(root):
        raise ValueError(f"Database outside root: {db_id}")
    return db_path


def load_records(filename, db_root, use_evidence=True):
    """Examples in the shared record format, with ``db_path`` resolved."""
    records = []
    for item in load_examples(filename):
        record = {
            "question": item["question"],
            "evidence": item.get("evidence", "") if use_evidence else "",
            "SQL": item.get("SQL") or item["query"],
            "db_id": item["db_id"],
            "db_path": str(resolve_db_path(db_root, item["db_id"])),
        }
        for key in ("difficulty", "question_id"):
            if key in item:
                record[key] = item[key]
        records.append(record)
    return records


def split_by_database(examples, val_fraction=0.1, seed=42):
    """Assign whole databases to validation until it holds ~``val_fraction`` of examples.

    Databases are visited in a seeded random order, so the split is
    reproducible and never shares a database between train and validation.
    """
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    counts = Counter(item["db_id"] for item in examples)
    if len(counts) < 2:
        raise ValueError("Need at least two databases to split by database")
    order = sorted(counts)
    random.Random(seed).shuffle(order)
    target = val_fraction * len(examples)
    val_dbs, size = set(), 0
    for db_id in order:
        if size >= target or len(val_dbs) == len(counts) - 1:
            break
        val_dbs.add(db_id)
        size += counts[db_id]
    train = [item for item in examples if item["db_id"] not in val_dbs]
    val = [item for item in examples if item["db_id"] in val_dbs]
    return train, val, sorted(val_dbs)


def main():
    parser = argparse.ArgumentParser(description="Database-level train/validation split")
    sub = parser.add_subparsers(dest="command", required=True)
    split = sub.add_parser("split")
    split.add_argument("--data", required=True, help="BIRD train.json")
    split.add_argument("--db-root", help="Directory of <db_id>/<db_id>.sqlite")
    split.add_argument("--out-dir", type=Path, required=True)
    split.add_argument("--val-fraction", type=float, default=0.1)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--skip-db-check", action="store_true",
                       help="Split from the JSON alone, without the databases on disk")
    args = parser.parse_args()
    if not args.skip_db_check and not args.db_root:
        parser.error("--db-root is required unless --skip-db-check is set")

    examples = load_examples(args.data)
    if not args.skip_db_check:
        for db_id in sorted({item["db_id"] for item in examples}):
            resolve_db_path(args.db_root, db_id)  # fail early if a database is missing
    train, val, val_dbs = split_by_database(examples, args.val_fraction, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.json", train), ("val.json", val)):
        (args.out_dir / name).write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    summary = {
        "source": str(args.data), "seed": args.seed, "val_fraction": args.val_fraction,
        "train_examples": len(train), "val_examples": len(val),
        "train_databases": len({item["db_id"] for item in train}),
        "val_databases": val_dbs,
    }
    (args.out_dir / "split.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
