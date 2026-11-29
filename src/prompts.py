"""Shared schema formatters, prompt builder, and SQL extractor.

Both SFT and GRPO must build prompts through this module so the two methods
see byte-identical inputs. The default ``ddl`` format reproduces the original
prompt from ``src/grpo_data.py`` exactly.
"""
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

SCHEMA_FORMATS = ("ddl", "compact")
INSTRUCTION = "Write one read-only SQLite query that answers the question. Return SQL only."
_SIMPLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _connect(db_path):
    return sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)


def _quote(name):
    """Backtick-quote identifiers that SQLite would not accept bare."""
    return name if _SIMPLE_NAME.fullmatch(name) else "`" + name.replace("`", "``") + "`"


@lru_cache(maxsize=256)
def ddl_schema(db_path):
    """Full CREATE TABLE / CREATE VIEW statements, sorted by object name."""
    connection = _connect(db_path)
    try:
        rows = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type IN ('table', 'view') "
            "AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY name"
        ).fetchall()
    finally:
        connection.close()
    return "\n".join(ddl + ";" for (ddl,) in rows)


@lru_cache(maxsize=256)
def compact_schema(db_path):
    """One ``table(col, col, ...)`` line per table, then foreign-key links."""
    connection = _connect(db_path)
    try:
        names = [name for (name,) in connection.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
            "AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY name")]
        lines, links = [], []
        for name in names:
            table = _quote(name)
            columns = connection.execute(
                "SELECT name FROM pragma_table_info(?) ORDER BY cid", (name,)).fetchall()
            lines.append(f"{table}({', '.join(_quote(col) for (col,) in columns)})")
            for _, _, ref_table, source, target, *_ in connection.execute(
                    "SELECT * FROM pragma_foreign_key_list(?)", (name,)):
                if target is not None:
                    links.append(f"{table}.{_quote(source)} = {_quote(ref_table)}.{_quote(target)}")
    finally:
        connection.close()
    if links:
        lines += ["", "Foreign keys:"] + links
    return "\n".join(lines)


def format_schema(db_path, schema_format="ddl"):
    if schema_format == "ddl":
        return ddl_schema(str(db_path))
    if schema_format == "compact":
        return compact_schema(str(db_path))
    raise ValueError(f"Unknown schema format {schema_format!r}; choose from {SCHEMA_FORMATS}")


def build_prompt(question, schema_text, evidence=""):
    """Prompt contract shared by SFT, GRPO, and evaluation. Ends with ``SQL:\\n``."""
    return (
        f"{INSTRUCTION}\n\n"
        f"Schema:\n{schema_text}\n\nQuestion: {question}\n"
        + (f"Evidence: {evidence}\n" if evidence else "")
        + "SQL:\n"
    )


_STOP_LINE = re.compile(r"^\s*(?:Question|Schema|Evidence|SQL)\s*:|^\s*(?:#{2,}|```)", re.I)


def _first_statement(sql):
    """Cut after the first ``;`` that is not inside a quoted string or identifier."""
    quote = None
    for index, char in enumerate(sql):
        if quote:
            if char == quote:
                quote = None
        elif char in "'\"`":
            quote = char
        elif char == "[":
            quote = "]"
        elif char == ";":
            return sql[:index + 1]
    return sql


def extract_sql(text):
    """Pull a single SQL statement out of raw model output.

    Handles fenced code blocks anywhere in the text, a leading ``SQL:`` label,
    and base-model run-on (a new ``Question:`` block or blank line after the
    query). Only the first statement is kept.
    """
    text = text.strip()
    fence = re.search(r"```(?:sqlite|sql)?[ \t]*\n?(.*?)(?:```|$)", text, re.I | re.S)
    if fence:
        text = fence[1].strip()
    text = re.sub(r"^SQL:\s*", "", text, count=1, flags=re.I)
    kept = []
    for line in text.splitlines():
        if kept and (not line.strip() or _STOP_LINE.match(line)):
            break
        if line.strip():
            kept.append(line)
    return _first_statement("\n".join(kept)).strip()
