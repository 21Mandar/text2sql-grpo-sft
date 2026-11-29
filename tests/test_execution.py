import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from grpo.train import reward_callback
from src.execute import check_sql, execute_query
from src.grpo_data import extract_sql


class ExecutionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        folder = self.root / "demo"
        folder.mkdir()
        self.db = folder / "demo.sqlite"
        with sqlite3.connect(self.db) as connection:
            connection.executescript("CREATE TABLE t(x); INSERT INTO t VALUES (1),(2),(2);")
        connection.close()

    def test_read_only_and_comparison(self):
        expected = [(1,), (2,)]
        self.assertEqual(check_sql(self.db, "SELECT x FROM t ORDER BY x DESC", expected),
                         (True, None))
        for sql in ("DROP TABLE t", "SELECT x FROM missing", "PRAGMA query_only=OFF",
                    "ATTACH DATABASE ':memory:' AS external", "SELECT 1; SELECT 2"):
            with self.subTest(sql=sql):
                self.assertIsNotNone(execute_query(self.db, sql)[1])
        self.assertEqual(execute_query(self.db, "SELECT count(*) FROM t"), ([(3,)], None))

    def test_timeout(self):
        sql = ("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) "
               "SELECT x FROM n ORDER BY x DESC")
        self.assertEqual(execute_query(self.db, sql, timeout=0.02), (None, "timeout"))

    def test_rewards(self):
        self.assertEqual(extract_sql("```sql\nSELECT 1;\n```"), "SELECT 1;")
        inputs = dict(completions=["SELECT x FROM t", "SELECT 20", "bad"],
                      db_path=[str(self.db)] * 3, gold_sql=["SELECT x FROM t"] * 3)
        self.assertEqual(reward_callback("binary")(**inputs), [1, 0, 0])
        self.assertEqual(reward_callback("shaped")(**inputs), [1, 0.1, 0])

    def test_eval_cli(self):
        data = self.root / "dev.json"
        data.write_text(json.dumps([{"question": "What values are present?",
                                     "db_id": "demo", "SQL": "SELECT x FROM t",
                                     "difficulty": "simple"}]))
        out = self.root / "result.json"
        args = [sys.executable, "-m", "src.evaluate", "gold", "--data", str(data),
                "--db-root", str(self.root), "--output", str(out)]
        subprocess.run(args, check=True, capture_output=True)
        result = json.loads(out.read_text())
        self.assertEqual(result["metrics"]["difficulty/simple"]["execution_accuracy"], 1)
        pred = self.root / "pred.jsonl"
        pred.write_text(json.dumps({"id": "0", "sql": "SELECT 99"}) + "\n")
        args[3] = "score"
        subprocess.run(args + ["--predictions", str(pred)], check=True, capture_output=True)
        self.assertEqual(json.loads(out.read_text())["metrics"]["all"]["execution_accuracy"], 0)


if __name__ == "__main__":
    unittest.main()
