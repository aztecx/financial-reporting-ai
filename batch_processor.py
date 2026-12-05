"""Crash-safe batch scoring: every finished report is appended to CSV + SQLite at once."""
import csv
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import ollama_client
import report_parser

INPUT_DIR = Path("data/input_reports")
OUTPUT_DIR = Path("data/output_results")
RUBRIC_DIR = Path("data/rubrics")

COLUMNS = ["file", "company_name", "stock_code", "overall_score",
           "profitability", "financial_health", "governance_risk", "growth",
           "key_strengths", "risk_flags", "reasoning_summary",
           "model", "seconds", "scored_at"]


def scan_reports(root=INPUT_DIR):
    """Relative paths (posix style) of all .txt files, recursively, sorted."""
    root = Path(root)
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.suffix.lower() == ".txt")


def safe_name(filename):
    name = Path(filename.strip() or "scores.csv").name
    if not name.lower().endswith(".csv"):
        name += ".csv"
    return name


def done_files(csv_path):
    """Files already recorded in the output CSV."""
    if not Path(csv_path).exists():
        return set()
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        return {row["file"] for row in csv.DictReader(f) if row.get("file")}


def _row(rel, result, model, seconds):
    s = result["sub_scores"]
    return {
        "file": rel, "company_name": result["company_name"], "stock_code": result["stock_code"],
        "overall_score": result["overall_score"],
        "profitability": s["profitability"], "financial_health": s["financial_health"],
        "governance_risk": s["governance_risk"], "growth": s["growth"],
        "key_strengths": " | ".join(result["key_strengths"]),
        "risk_flags": " | ".join(result["risk_flags"]),
        "reasoning_summary": result["reasoning_summary"],
        "model": model, "seconds": round(seconds, 1),
        "scored_at": datetime.now().isoformat(timespec="seconds"),
    }


def _append(csv_path, db_path, row):
    new = not Path(csv_path).exists() or Path(csv_path).stat().st_size == 0
    with open(csv_path, "a", newline="", encoding="utf-8-sig") as f:  # BOM: Excel opens Chinese correctly
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())
    con = sqlite3.connect(db_path)
    try:
        con.execute(f"CREATE TABLE IF NOT EXISTS scores ({', '.join(c + ' TEXT' for c in COLUMNS)})")
        con.execute(f"INSERT INTO scores VALUES ({','.join('?' * len(COLUMNS))})",
                    [str(row[c]) for c in COLUMNS])
        con.commit()
    finally:
        con.close()


def run_batch(files, csv_filename, system_prompt, rubric_prompt, model, temperature, seed,
              num_ctx, mode, max_chars):
    """Generator. Yields a progress dict after every file (processed or failed).

    Files already in the CSV are skipped (resume). Failures are written to a
    separate *_errors.log and NOT to the CSV, so they are retried next time.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    name = safe_name(csv_filename)
    csv_path = OUTPUT_DIR / name
    db_path = csv_path.with_suffix(".db")
    err_path = csv_path.with_name(csv_path.stem + "_errors.log")

    already = done_files(csv_path)
    todo = [f for f in files if f not in already]
    total = len(files)
    base = len(already & set(files))
    start = time.time()
    errors = 0
    yield {"processed": base, "total": total, "elapsed": 0.0, "avg": 0.0, "eta": None,
           "last_row": None, "errors": 0, "skipped": base, "finished": not todo}

    for i, rel in enumerate(todo, 1):
        t0 = time.time()
        row, err = None, None
        try:
            text, _enc = report_parser.read_text_file(INPUT_DIR / rel)
            text, _info = report_parser.preprocess(text, mode, max_chars)
            res = ollama_client.score_report(text, system_prompt, rubric_prompt, model,
                                             temperature, seed, num_ctx)
            row = _row(rel, res, model, time.time() - t0)
            _append(csv_path, db_path, row)
        except Exception as e:  # noqa: BLE001
            err = str(e)
            errors += 1
            with open(err_path, "a", encoding="utf-8") as f:
                f.write(f"{datetime.now().isoformat(timespec='seconds')}\t{rel}\t{err}\n")
        elapsed = time.time() - start
        avg = elapsed / i
        yield {"processed": base + i, "total": total, "elapsed": elapsed, "avg": avg,
               "eta": avg * (len(todo) - i), "last_row": row, "last_error": (rel, err) if err else None,
               "errors": errors, "skipped": base, "finished": i == len(todo)}


def list_rubrics():
    RUBRIC_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(p.stem for p in RUBRIC_DIR.glob("*.json"))


def save_rubric(name, system_prompt, rubric_prompt):
    import json
    RUBRIC_DIR.mkdir(parents=True, exist_ok=True)
    clean = "".join(c for c in name.strip() if c.isalnum() or c in "-_ ").strip() or "rubric"
    (RUBRIC_DIR / f"{clean}.json").write_text(
        json.dumps({"system_prompt": system_prompt, "rubric_prompt": rubric_prompt},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return clean


def load_rubric(name):
    import json
    return json.loads((RUBRIC_DIR / f"{name}.json").read_text(encoding="utf-8"))


def list_result_csvs():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(p.name for p in OUTPUT_DIR.glob("*.csv"))
