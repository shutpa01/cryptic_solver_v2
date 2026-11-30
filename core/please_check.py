"""The night's "please check" list — clues published unattended that carry a real risk.

User design 2026-11-30: everything is published overnight (nothing waits for the
05:00 look), but the clues where the night's judgement could be wrong are listed
in the nightly email for the user to check AFTER publishing:

    "you could just forward to me the ones you think where there could be a danger
    that it's wrong. The chances are that it won't be."

Two writers today:
  * core.auto_cd.file_pending_cd      — a whole-clue CRYPTIC DEFINITION filed by the
    prefill. A CD has no letters to rebuild, so nothing mechanical checks it.
  * the nightly PASS REVIEW            — an engine pass it demoted AND re-filed with
    its own corrected reading.
The prefill may also add a clue it filed but is unsure of (kind "unsure").

Two readers:
  * scripts/nightly_run.py _summary   — the "PLEASE CHECK" block of the one email;
  * scripts/nightly_run.py Step 9     — a puzzle holding ANY entry is not filmed for
    YouTube overnight: the site can be corrected next morning, an uploaded video
    cannot (it must be deleted and re-uploaded).

Storage: logs/please_check.json, {clue_id: {...}}. A log file, not a DB table — no
schema change, and it is the night's record like the other logs/ files. Writes are
best-effort: a failure here must never stop a filing.
"""

import json
import os
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "logs" / "please_check.json"
CLUES_DB = ROOT / "data" / "clues_master.db"

KINDS = ("cryptic_definition", "review_corrected", "unsure")


def _read():
    try:
        return json.loads(PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def add(clue_id, kind, note):
    """Record one clue. Returns True when written. Never raises."""
    try:
        clue_id = int(clue_id)
        con = sqlite3.connect(str(CLUES_DB))
        try:
            row = con.execute(
                "SELECT source, puzzle_number, publication_date, clue_number, direction, "
                "answer FROM clues WHERE id = ?", (clue_id,)).fetchone()
        finally:
            con.close()
        if row is None:
            return False
        src, pnum, pub, num, dirn, ans = row
        data = _read()
        data[str(clue_id)] = {
            "kind": kind if kind in KINDS else "unsure",
            "note": (note or "").strip(),
            "source": src, "puzzle_number": str(pnum), "date": pub,
            "clue": "%s%s" % (num, (dirn or "")[:1]), "answer": ans or "",
            "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, PATH)
        return True
    except Exception:
        return False


def for_date(day):
    """[(clue_id, entry)] for clues published on `day` (YYYY-MM-DD), puzzle order."""
    out = [(int(k), v) for k, v in _read().items() if v.get("date") == day]
    return sorted(out, key=lambda kv: (kv[1]["source"], kv[1]["puzzle_number"],
                                       kv[1]["clue"]))


def held_puzzles(day):
    """{(source, puzzle_number)} with at least one entry on `day`."""
    return {(v["source"], v["puzzle_number"]) for _, v in for_date(day)}
