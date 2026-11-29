import sqlite3
import time
from pathlib import Path

MAX_ROWS = 100_000
ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


def execute_query(db_path, sql, timeout=5.0):
    """Return (rows, None) on success or (None, error) on failure."""
    deadline = time.monotonic() + timeout
    connection = None
    try:
        path = Path(db_path).resolve(strict=True)
        connection = sqlite3.connect(
            path.as_uri() + "?mode=ro", uri=True, timeout=min(timeout, 1.0)
        )
        connection.execute("PRAGMA query_only=ON")
        connection.set_authorizer(
            lambda action, arg1, arg2, *_: sqlite3.SQLITE_OK
            if action in ALLOWED_ACTIONS and arg2 != "load_extension"
            else sqlite3.SQLITE_DENY
        )
        connection.set_progress_handler(
            lambda: int(time.monotonic() >= deadline), 1000
        )

        cursor = connection.execute(sql)
        if cursor.description is None:
            return None, "query returned no result set"
        rows = cursor.fetchmany(MAX_ROWS + 1)
        if len(rows) > MAX_ROWS:
            return None, "row limit exceeded"
        return rows, None
    except (OSError, sqlite3.Error, ValueError, OverflowError) as exc:
        return None, "timeout" if time.monotonic() >= deadline else str(exc)
    finally:
        if connection is not None:
            connection.close()


def run_sql(db_path, sql, timeout=30):
    """Return (status, result) for existing scripts."""
    rows, error = execute_query(db_path, sql, timeout)
    if error is None:
        return "ok", rows
    if error == "timeout":
        return "timeout", None
    return "error", error


def check_sql(db_path, predicted_sql, gold_rows, timeout=5.0):
    """Compare predicted and reference results as unordered sets of rows."""
    rows, error = execute_query(db_path, predicted_sql, timeout)
    return error is None and set(rows) == set(gold_rows), error