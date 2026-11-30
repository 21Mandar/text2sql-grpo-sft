import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from sft.train import prepare_examples
from src.data import load_records, split_by_database
from src.grpo_data import records
from src.prompts import build_prompt, compact_schema, extract_sql, format_schema


def make_db(root, db_id, script):
    folder = root / db_id
    folder.mkdir()
    path = folder / f"{db_id}.sqlite"
    connection = sqlite3.connect(path)
    connection.executescript(script)
    connection.commit()
    connection.close()
    return path


class SFTPipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.school = make_db(self.root, "school", """
            CREATE TABLE schools(id INTEGER PRIMARY KEY, "School Name" TEXT);
            CREATE TABLE scores(school_id INTEGER, score REAL,
                                FOREIGN KEY (school_id) REFERENCES schools(id));
            INSERT INTO schools VALUES (1, 'A'), (2, 'B');
            INSERT INTO scores VALUES (1, 90), (2, 70);
        """)
        make_db(self.root, "shop", "CREATE TABLE items(x); INSERT INTO items VALUES (1);")
        self.data = self.root / "train.json"
        self.data.write_text(json.dumps([
            {"db_id": "school", "question": "Best score?", "evidence": "best = max",
             "SQL": "SELECT MAX(score) FROM scores"},
            {"db_id": "school", "question": "Broken", "evidence": "", "SQL": "SELECT nope FROM x"},
            {"db_id": "shop", "question": "Count items?", "evidence": "",
             "SQL": "SELECT COUNT(*) FROM items"},
        ]))

    def test_ddl_prompt_matches_original_contract(self):
        row = next(records(self.data, self.root))
        ddl = format_schema(self.school, "ddl")
        self.assertEqual(row["prompt"], (
            "Write one read-only SQLite query that answers the question. Return SQL only.\n\n"
            f"Schema:\n{ddl}\n\nQuestion: Best score?\nEvidence: best = max\nSQL:\n"))
        self.assertTrue(ddl.startswith("CREATE TABLE schools") and ddl.endswith(";"))
        no_evidence = next(records(self.data, self.root, use_evidence=False))
        self.assertNotIn("Evidence:", no_evidence["prompt"])

    def test_compact_schema(self):
        self.assertEqual(compact_schema(str(self.school)), (
            "schools(id, `School Name`)\nscores(school_id, score)\n\n"
            "Foreign keys:\nscores.school_id = schools.id"))
        row = next(records(self.data, self.root, schema_format="compact"))
        self.assertIn("schools(id, `School Name`)", row["prompt"])
        with self.assertRaises(ValueError):
            format_schema(self.school, "xml")

    def test_extract_sql(self):
        cases = {
            "```sql\nSELECT 1;\n```": "SELECT 1;",
            "SQL: SELECT a FROM t": "SELECT a FROM t",
            "Here you go:\n```sqlite\nSELECT a\nFROM t\n```\nDone.": "SELECT a\nFROM t",
            "SELECT a FROM t\n\nQuestion: next one\nSQL:\nSELECT b": "SELECT a FROM t",
            "SELECT a FROM t;\nSELECT b FROM t;": "SELECT a FROM t;",
            "SELECT ';' AS s FROM t; DROP": "SELECT ';' AS s FROM t;",
            "SELECT a\nFROM t\nQuestion: x": "SELECT a\nFROM t",
            "```sql\nSELECT 2": "SELECT 2",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(extract_sql(raw), expected)

    def test_split_by_database(self):
        examples = [{"db_id": f"db{i % 7}", "n": i} for i in range(70)]
        train, val, val_dbs = split_by_database(examples, 0.2, seed=1)
        self.assertEqual(len(train) + len(val), 70)
        self.assertFalse({e["db_id"] for e in train} & {e["db_id"] for e in val})
        self.assertEqual(set(val_dbs), {e["db_id"] for e in val})
        self.assertGreaterEqual(len(val), 14)
        self.assertEqual(split_by_database(examples, 0.2, seed=1)[2], val_dbs)
        with self.assertRaises(ValueError):
            split_by_database([{"db_id": "only"}], 0.5)

    def test_split_cli_and_shared_records(self):
        out = self.root / "splits"
        subprocess.run([sys.executable, "-m", "src.data", "split", "--data", str(self.data),
                        "--db-root", str(self.root), "--out-dir", str(out),
                        "--val-fraction", "0.3"], check=True, capture_output=True)
        summary = json.loads((out / "split.json").read_text())
        self.assertEqual(summary["train_examples"] + summary["val_examples"], 3)
        self.assertEqual(len(summary["val_databases"]), 1)
        no_db = self.root / "splits-no-db"
        subprocess.run([sys.executable, "-m", "src.data", "split", "--data", str(self.data),
                        "--out-dir", str(no_db), "--val-fraction", "0.3", "--skip-db-check"],
                       check=True, capture_output=True)
        for name in ("train.json", "val.json"):
            self.assertEqual((no_db / name).read_text(), (out / name).read_text())
        rows = load_records(self.data, self.root)
        self.assertEqual(set(rows[0]), {"question", "evidence", "SQL", "db_id", "db_path"})
        self.assertEqual(rows[0]["db_path"], str(self.school.resolve()))

    def test_prepare_examples(self):
        rows = list(records(self.data, self.root))
        examples, stats = prepare_examples(rows, len, "<eos>", max_length=10_000)
        self.assertEqual(len(examples), 2)
        self.assertEqual(stats, {"long_examples_skipped": 0, "gold_errors_skipped": 1})
        for example in examples:
            self.assertTrue(example["prompt"].endswith("SQL:\n"))
            self.assertTrue(example["completion"].endswith("<eos>"))
            self.assertNotIn("SQL:", example["completion"])
        short, stats = prepare_examples(rows, len, "<eos>", max_length=50)
        self.assertEqual((short, stats["long_examples_skipped"]), ([], 3))
        self.assertEqual(len(prepare_examples(rows, len, "<eos>", 10_000, limit=1)[0]), 1)

    def test_eval_cli_compact_schema(self):
        out = self.root / "result.json"
        subprocess.run([sys.executable, "-m", "src.evaluate", "gold", "--data", str(self.data),
                        "--db-root", str(self.root), "--output", str(out),
                        "--schema-format", "compact"], check=True, capture_output=True)
        result = json.loads(out.read_text())
        self.assertEqual(result["gold_errors"], 1)
        self.assertEqual(result["metrics"]["all"]["correct"], 2)

    def test_build_prompt_is_stable(self):
        self.assertEqual(build_prompt("Q", "S"), (
            "Write one read-only SQLite query that answers the question. Return SQL only.\n\n"
            "Schema:\nS\n\nQuestion: Q\nSQL:\n"))


if __name__ == "__main__":
    unittest.main()
