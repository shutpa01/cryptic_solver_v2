"""Data access layer — queries against clues_master.db."""

import json
import re
from pathlib import Path

from flask import current_app

from web.db import get_db


# ---------------------------------------------------------------------------
# Slug generation
# ---------------------------------------------------------------------------

import json as _json_mod

# --- Blog attribution for human explanations ---
_tftt_index = None
_TFTT_INDEX_PATH = Path(__file__).resolve().parent.parent / "scraper" / "timesforthetimes" / "tftt_post_index.json"


def _get_tftt_index():
    global _tftt_index
    if _tftt_index is None:
        try:
            with open(_TFTT_INDEX_PATH, encoding="utf-8") as f:
                _tftt_index = _json_mod.load(f)
        except (FileNotFoundError, _json_mod.JSONDecodeError):
            _tftt_index = {}
    return _tftt_index



def get_blog_attribution(source, puzzle_number, publication_date=None):
    """Return (blog_name, blog_url) for a human explanation, or (None, None)."""
    if source == "times":
        idx = _get_tftt_index()
        entry = idx.get(str(puzzle_number))
        if entry and entry.get("link"):
            return "Times for the Times", entry["link"]
        return "Times for the Times", None
    elif source == "guardian":
        return "Fifteensquared", f"https://fifteensquared.net/?s=guardian+{puzzle_number}"
    elif source == "independent":
        return "Fifteensquared", f"https://fifteensquared.net/?s=independent+{puzzle_number}"
    elif source == "telegraph":
        return "Big Dave's Crossword Blog", f"https://bigdave44.com/?s=dt+{puzzle_number}"
    return None, None


def get_source_puzzle_url(source, puzzle_number):
    """Return the URL to the original puzzle on the newspaper's website, or None."""
    if source == "guardian":
        return f"https://www.theguardian.com/crosswords/cryptic/{puzzle_number}"
    elif source == "telegraph":
        return "https://www.telegraph.co.uk/puzzles/puzzle/crosswords/"
    elif source == "times":
        return "https://www.thetimes.com/puzzles/crossword"
    elif source == "independent":
        return "https://puzzles.independent.co.uk/games/cryptic-crossword-independent"
    elif source == "dailymail":
        return "https://www.dailymail.co.uk/puzzles/index.html"
    return None


def clue_slug(clue_text, enumeration=None):
    """Generate a URL slug from clue text + enumeration.

    'Staggers back with beers' (7) -> 'staggers-back-with-beers-7'
    """
    text = clue_text.lower().strip()
    # Replace non-alphanumeric with hyphens
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = text.strip("-")
    # Append enumeration if present
    if enumeration:
        enum_clean = re.sub(r"[^0-9,/-]+", "", enumeration)
        if enum_clean:
            text += "-" + re.sub(r"[^0-9]", "-", enum_clean).strip("-")
    return text

# ---------------------------------------------------------------------------
# Puzzle-type classification
# ---------------------------------------------------------------------------
# Telegraph prize cryptic = Sunday 3xxx series + Saturday puzzles in 31xxx series.
# Telegraph cryptic = Mon-Fri puzzles in 31xxx series.
# Classification uses publication_date day-of-week for the 31xxx split.

# All browsable source/type combinations
BROWSE_SOURCES = [
    ("telegraph", "cryptic", "Telegraph Cryptic"),
    ("telegraph", "prize", "Telegraph Prize Cryptic"),
    ("telegraph", "prize-toughie", "Telegraph Prize Toughie"),
    ("times", "cryptic", "Times Cryptic"),
    ("times", "sunday", "Times Sunday"),
    ("guardian", "cryptic", "Guardian Cryptic"),
    ("guardian", "everyman", "Observer Everyman"),
    ("independent", "cryptic", "Independent Cryptic"),
    ("dailymail", "cryptic", "Daily Mail Cryptic"),
    ("cordelia", "daily-mashup", "Cordelia's Daily Mash-up"),
    # Clues written by other people (Reddit clue-writing threads) that Cordelia
    # answers. Not a publication and never public: 'custom' is absent from
    # web.serving.SERVED_BROWSE and SERVED_SOURCES, so only an admin session
    # sees the card, the list, or any clue in it (user, 2026-09-10).
    ("custom", "clues", "Custom"),
]

# Label lookup for display
TYPE_LABELS = {
    ("telegraph", "cryptic"): "Cryptic",
    ("telegraph", "prize"): "Prize Cryptic",
    ("telegraph", "prize-toughie"): "Prize Toughie",
    ("times", "cryptic"): "Cryptic",
    ("times", "sunday"): "Sunday",
    ("guardian", "cryptic"): "Cryptic",
    ("guardian", "everyman"): "Everyman",
    ("independent", "cryptic"): "Cryptic",
    ("dailymail", "cryptic"): "Cryptic",
    ("cordelia", "tutorial"): "Tutorial",
    ("cordelia", "daily-mashup"): "Daily Mash-up",
    ("custom", "clues"): "Custom",
}


def _is_valid_type(source, type_slug):
    """Check if a source/type combination is browsable."""
    return (source, type_slug) in TYPE_LABELS


def classify_puzzle(source, puzzle_number, publication_date=None):
    """Return (type_slug, type_label) for a puzzle, or (None, None).

    For Telegraph 31xxx, needs publication_date to distinguish Sat prize from
    Mon-Fri cryptic.  If date not provided, looks it up from the DB.
    """
    try:
        num = int(puzzle_number)
    except (ValueError, TypeError):
        return None, None

    if source == "telegraph":
        if num == 99999:
            return "cryptic", "Tutorial"
        if 1 <= num <= 2999:
            # Prize Toughie (Sunday, weekly) — filed source='telegraph', number = the
            # "No N" from the title (No 233 -> 233). Low range, no collision: prize
            # cryptics are 3xxx, cryptics 31xxx (ingest 2026-07-15).
            return "prize-toughie", "Prize Toughie"
        if 3000 <= num <= 3999:
            return "prize", "Prize Cryptic"
        if 31000 <= num <= 31999:
            if publication_date is None:
                db = get_db()
                row = db.execute(
                    "SELECT publication_date FROM clues WHERE source = ? AND puzzle_number = ? LIMIT 1",
                    (source, str(puzzle_number)),
                ).fetchone()
                publication_date = row["publication_date"] if row else None
            if publication_date and _is_saturday(publication_date):
                return "prize", "Prize Cryptic"
            return "cryptic", "Cryptic"
        return None, None

    elif source == "times":
        if 5000 <= num <= 9999:
            return "sunday", "Sunday"
        if 26000 <= num <= 39999:
            return "cryptic", "Cryptic"
        return None, None

    elif source == "guardian":
        if 4000 <= num <= 5999:
            return "everyman", "Everyman"
        if 20000 <= num <= 39999:
            if publication_date is None:
                db = get_db()
                row = db.execute(
                    "SELECT publication_date FROM clues WHERE source = ? AND puzzle_number = ? LIMIT 1",
                    (source, str(puzzle_number)),
                ).fetchone()
                publication_date = row["publication_date"] if row else None
            if publication_date and _is_saturday(publication_date):
                return None, None
            return "cryptic", "Cryptic"
        return None, None

    elif source == "independent":
        if 1 <= num <= 19999:
            return "cryptic", "Cryptic"
        return None, None

    elif source == "dailymail":
        if 16000 <= num <= 19999:
            return "cryptic", "Cryptic"
        return None, None

    elif source == "cordelia":
        if num == 1:
            return "tutorial", "Tutorial"
        if num >= 1001:
            return "daily-mashup", "Daily Mash-up"
        return None, None

    elif source == "custom":
        # One pasted clue = one puzzle_number, allocated in sequence from 1.
        # The number is plumbing (it is what lets the existing per-puzzle
        # Cascade / Prefill / hand-solver run unchanged); the Custom section
        # itself is a flat list of clues, not a list of puzzles.
        if num >= 1:
            return "clues", "Custom"
        return None, None

    return None, None


def _is_saturday(date_str):
    """Check if a YYYY-MM-DD date string is a Saturday."""
    from datetime import date
    try:
        d = date.fromisoformat(date_str)
        return d.weekday() == 5  # Monday=0, Saturday=5
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# Puzzle list
# ---------------------------------------------------------------------------

def _puzzle_filter_sql(source, type_slug):
    """Return (WHERE clause fragment, params) for filtering puzzles by type.

    Telegraph prize = 3xxx Sunday series + 31xxx Saturdays.
    Telegraph cryptic = 31xxx Mon-Fri only.
    """
    if source == "telegraph" and type_slug == "prize":
        return (
            """(source = ? AND (
                (CAST(puzzle_number AS INTEGER) BETWEEN 3000 AND 3999
                    AND CAST(strftime('%w', publication_date) AS INTEGER) = 0)
                OR (CAST(puzzle_number AS INTEGER) BETWEEN 31000 AND 31999
                    AND CAST(strftime('%w', publication_date) AS INTEGER) = 6)
            ))""",
            [source],
        )
    elif source == "telegraph" and type_slug == "prize-toughie":
        return (
            "source = ? AND CAST(puzzle_number AS INTEGER) BETWEEN 1 AND 2999",
            [source],
        )
    elif source == "telegraph" and type_slug == "cryptic":
        return (
            """(source = ? AND CAST(puzzle_number AS INTEGER) BETWEEN 31000 AND 31999
                AND CAST(strftime('%w', publication_date) AS INTEGER) != 6)""",
            [source],
        )
    elif source == "times" and type_slug == "sunday":
        return (
            "source = ? AND CAST(puzzle_number AS INTEGER) BETWEEN 5000 AND 9999",
            [source],
        )
    elif source == "times" and type_slug == "cryptic":
        return (
            "source = ? AND CAST(puzzle_number AS INTEGER) BETWEEN 26000 AND 39999",
            [source],
        )
    elif source == "guardian" and type_slug == "everyman":
        return (
            "source = ? AND CAST(puzzle_number AS INTEGER) BETWEEN 4000 AND 5999",
            [source],
        )
    elif source == "guardian" and type_slug == "cryptic":
        return (
            "source = ? AND CAST(puzzle_number AS INTEGER) BETWEEN 20000 AND 39999"
            " AND CAST(strftime('%w', publication_date) AS INTEGER) != 6",
            [source],
        )
    elif source == "independent" and type_slug == "cryptic":
        return (
            "source = ? AND puzzle_number IS NOT NULL AND puzzle_number != ''",
            [source],
        )
    elif source == "dailymail" and type_slug == "cryptic":
        return (
            "source = ? AND puzzle_number IS NOT NULL AND puzzle_number != ''",
            [source],
        )
    elif source == "cordelia" and type_slug == "daily-mashup":
        from flask import g
        if g.get("is_admin"):
            return (
                "source = ? AND CAST(puzzle_number AS INTEGER) >= 1001",
                [source],
            )
        return (
            "source = ? AND CAST(puzzle_number AS INTEGER) >= 1001"
            " AND publication_date <= date('now')",
            [source],
        )
    return None, None


def get_custom_clues():
    """Every CUSTOM clue, newest first, with its WFW verdict — the whole Custom
    section (user, 2026-09-10: "one list ordered by date newest first").

    Custom clues are not a publication and are not grouped into puzzles for
    display: each is filed as its own one-clue puzzle purely so the existing
    per-puzzle Cascade / Prefill / hand-solver machinery runs on it unchanged
    (see core/custom_clues.py). The list is what the user walks.

    No serving filter and no pagination: `custom` is in neither SERVED_SOURCES
    nor SERVED_BROWSE, so nothing here is ever public, and the caller has
    already required an admin session.
    """
    return get_db().execute(
        """SELECT c.id, c.puzzle_number, c.publication_date, c.clue_text,
                  c.enumeration, c.answer,
                  s.status, s.solved_by,
                  n.note AS note
           FROM clues c
           LEFT JOIN wfw_solve s ON s.clue_id = c.id
           LEFT JOIN wfw_notes  n ON n.clue_id = c.id
           WHERE c.source = 'custom'
           ORDER BY c.publication_date DESC, c.id DESC""").fetchall()


def get_puzzle_list(source, type_slug, page=1):
    """Return paginated puzzle list with clue counts and coverage stats.

    Returns (puzzles, total_pages) where each puzzle is a dict with:
    puzzle_number, publication_date, clue_count, hints_high, coverage_pct
    """
    db = get_db()
    per_page = current_app.config["PUZZLES_PER_PAGE"]
    where, params = _puzzle_filter_sql(source, type_slug)
    if where is None:
        return [], 0

    # Qualify the WHERE clause column names for the JOIN
    qualified_where = (where
        .replace("source", "c.source")
        .replace("puzzle_number", "c.puzzle_number")
        .replace("publication_date", "c.publication_date"))
    # Fix any double-qualification from nested replacements
    qualified_where = qualified_where.replace("c.c.", "c.")

    # PUZZLE-LEVEL DISPLAY RULE (user 2026-07-15): the public browse list shows a
    # puzzle only when EVERY clue is served — a pass, or an INVALID-with-comment
    # (mirrors web.serving.is_served / puzzle_is_served). Admin sees every puzzle
    # so the walk work-list stays complete. We narrow the candidate
    # puzzle_numbers with SQL (fast, keeps pagination honest) rather than filter
    # after the fact.
    from flask import g as _g
    served_filter = ""
    served_params = []
    if not _g.get("is_admin"):
        served_rows = db.execute(
            """SELECT c.puzzle_number
               FROM clues c
               LEFT JOIN wfw_solve w  ON w.clue_id = c.id AND w.status = 'pass'
               LEFT JOIN wfw_solve wi ON wi.clue_id = c.id AND wi.status = 'invalid'
               LEFT JOIN wfw_notes  n ON n.clue_id = c.id
               WHERE %s
               GROUP BY c.puzzle_number
               HAVING COUNT(*) = SUM(CASE WHEN w.clue_id IS NOT NULL
                   OR (wi.clue_id IS NOT NULL AND n.note IS NOT NULL
                       AND TRIM(n.note) != '') THEN 1 ELSE 0 END)""" % qualified_where,
            params,
        ).fetchall()
        served_pnums = [r["puzzle_number"] for r in served_rows]
        if not served_pnums:
            return [], 0
        served_filter = " AND c.puzzle_number IN (%s)" % ",".join("?" for _ in served_pnums)
        served_params = served_pnums

    # Count total puzzles for pagination
    total = db.execute(
        "SELECT COUNT(DISTINCT c.puzzle_number) FROM clues c WHERE %s%s"
        % (qualified_where, served_filter),
        params + served_params,
    ).fetchone()[0]

    total_pages = max(1, (total + per_page - 1) // per_page)
    offset = (page - 1) * per_page

    # A WFW pass parse (human-checked, publish-first) counts as both a definition
    # and a full explanation — same rule as the hint ladder (wfw_read).
    rows = db.execute(
        """SELECT c.puzzle_number,
                  MAX(c.publication_date) AS publication_date,
                  COUNT(*) AS clue_count,
                  SUM(CASE WHEN (c.answer IS NOT NULL AND c.answer != '')
                            OR TRIM(c.clue_text) GLOB 'See [0-9]*' THEN 1 ELSE 0 END) AS with_answer,
                  SUM(CASE WHEN (c.definition IS NOT NULL AND c.definition != '')
                            OR w.clue_id IS NOT NULL THEN 1 ELSE 0 END) AS with_def,
                  SUM(CASE WHEN se.confidence >= 0.7
                            OR w.clue_id IS NOT NULL THEN 1 ELSE 0 END) AS with_expl
           FROM clues c
           LEFT JOIN structured_explanations se ON se.clue_id = c.id
           LEFT JOIN wfw_solve w ON w.clue_id = c.id AND w.status = 'pass'
           WHERE %s%s
           GROUP BY c.puzzle_number
           ORDER BY MAX(c.publication_date) DESC
           LIMIT ? OFFSET ?""" % (qualified_where, served_filter),
        params + served_params + [per_page, offset],
    ).fetchall()

    puzzles = []
    for r in rows:
        clue_count = r["clue_count"]
        with_answer = r["with_answer"] or 0
        with_def = r["with_def"] or 0
        with_expl = r["with_expl"] or 0
        puzzles.append({
            "puzzle_number": r["puzzle_number"],
            "publication_date": r["publication_date"],
            "clue_count": clue_count,
            "answer_pct": round(100 * with_answer / clue_count) if clue_count else 0,
            "def_pct": round(100 * with_def / clue_count) if clue_count else 0,
            "expl_pct": round(100 * with_expl / clue_count) if clue_count else 0,
        })

    return puzzles, total_pages


# ---------------------------------------------------------------------------
# Puzzle clues
# ---------------------------------------------------------------------------

def get_puzzle_clues(source, puzzle_number):
    """Return all clues for a puzzle, ordered by direction then clue number.

    Joins structured_explanations to get component data where available.
    """
    db = get_db()
    rows = db.execute(
        """SELECT c.id, c.clue_number, c.direction, c.clue_text, c.enumeration,
                  c.answer, c.definition, c.wordplay_type, c.explanation, c.ai_explanation,
                  c.silly_award,
                  se.components, se.confidence, se.model_version
           FROM clues c
           LEFT JOIN structured_explanations se ON se.clue_id = c.id
           WHERE c.source = ? AND c.puzzle_number = ?
           ORDER BY
               CASE c.direction WHEN 'across' THEN 0 WHEN 'down' THEN 1 ELSE 2 END,
               CAST(c.clue_number AS INTEGER)""",
        (source, str(puzzle_number)),
    ).fetchall()
    return rows


def get_puzzle_date(source, puzzle_number):
    """Return the publication date for a puzzle, or None."""
    db = get_db()
    row = db.execute(
        "SELECT publication_date FROM clues WHERE source = ? AND puzzle_number = ? LIMIT 1",
        (source, str(puzzle_number)),
    ).fetchone()
    return row["publication_date"] if row else None


def get_puzzle_grid_data(source, puzzle_number):
    """Return lightweight clue data for grid reconstruction.

    Returns list of dicts with clue_number, direction, answer — or empty list.
    """
    db = get_db()
    rows = db.execute(
        """SELECT clue_number, direction, answer FROM clues
           WHERE source = ? AND puzzle_number = ? AND answer IS NOT NULL AND answer != ''""",
        (source, str(puzzle_number)),
    ).fetchall()
    return [dict(r) for r in rows]


def get_puzzle_grid_solution(source, puzzle_number):
    """Return stored grid solution string from puzzle_grids table.

    Returns (solution, grid_rows, grid_cols) or None if not available.
    """
    db = get_db()
    try:
        row = db.execute(
            """SELECT solution, grid_rows, grid_cols FROM puzzle_grids
               WHERE source = ? AND puzzle_number = ?""",
            (source, str(puzzle_number)),
        ).fetchone()
    except Exception:
        # Table may not exist yet
        return None
    if row is None:
        return None
    return row["solution"], row["grid_rows"], row["grid_cols"]


# ---------------------------------------------------------------------------
# Hint tier
# ---------------------------------------------------------------------------

def _has_explanation(clue):
    """Check if a clue has any explanation content we can serve.

    Checks our own content first (components, ai_explanation), then falls
    back to blog-sourced explanation field.  All are served only behind
    the progressive hint button — never shown automatically.
    """
    for field in ("components", "ai_explanation", "explanation"):
        val = clue[field] if field in clue.keys() else None
        if val:
            return True
    return False


def compute_hint_tier(clue):
    """Return (tier_name, max_steps) for a clue row.

    Tier is based on the pipeline confidence score (matching puzzle reports):
      HIGH:    confidence >= 80
      MEDIUM:  confidence 40-79
      LOW:     confidence < 40
      FAIL:    pipeline ran but produced no usable result
      PENDING: never processed by any pipeline

    max_steps is based on available hint data (definition, type, explanation).

    WFW override (live-site plumbing phase 1): a clue with a WFW pass parse is
    human-checked by construction (publish-first process) — full hints, HIGH.
    Clues without one keep the old behaviour untouched.
    """
    from web.wfw_read import has_wfw_pass
    if has_wfw_pass(clue["id"]):
        return "HIGH", 4

    # Step count based on what hint data exists
    has_def = bool(clue["definition"])
    has_type = bool(clue["wordplay_type"])
    has_expl = _has_explanation(clue)

    if has_def and has_type and has_expl:
        max_steps = 4
    elif has_def and has_type:
        max_steps = 3
    elif has_def:
        max_steps = 2
    else:
        max_steps = 0

    # Tier based on pipeline confidence score (stored as 0-1 decimal in DB)
    # Threshold aligned with verifier: HIGH >= 70, MEDIUM >= 40, LOW < 40
    confidence = clue["confidence"] if "confidence" in clue.keys() else None
    if confidence is not None:
        # Normalise to 0-100 scale if stored as decimal
        score = confidence * 100 if confidence <= 1 else confidence
        if score >= 70:
            return "HIGH", max_steps
        elif score >= 40:
            return "MEDIUM", max_steps
        else:
            return "LOW", max_steps
    else:
        # Distinguish "never run" from "ran but no confidence"
        mv = clue["model_version"] if "model_version" in clue.keys() else None
        if mv is not None:
            return "FAIL", max_steps
        return "PENDING", max_steps


def compute_solve_source(clue):
    """Return engine source label: W (WFW pass parse), S, SE, P, or fail."""
    from web.wfw_read import has_wfw_pass
    if has_wfw_pass(clue["id"]):
        return "W"
    mv = clue["model_version"] if "model_version" in clue.keys() else None
    if mv is None:
        return "fail"
    if mv == "signature_solver_v1":
        return "S"
    if mv == "signature_solver_enriched_v1":
        return "SE"
    # Any other model version = P (Sonnet pipeline)
    return "P"


def get_hint_steps(clue, tier=None, is_admin=False):
    """Return ordered list of available hint steps for a clue.

    Each step is a dict: {step: int, label: str, type: str}
    Types: 'definition', 'wordplay_type', 'explanation', 'answer'

    For non-admin users, LOW and FAIL tiers only show definition + answer
    (wordplay type and explanation are hidden to avoid showing bad content).

    A WFW pass parse serves the full 4-step ladder regardless of the old-system
    columns (which are empty for publish-first puzzles).
    """
    from web.wfw_read import has_wfw_pass
    if has_wfw_pass(clue["id"]):
        # 2026-11-30 (user): the Definition step is GONE — the definition is now one
        # of the elements in "Step by step", which gives a hint for every element of
        # the word-for-word breakdown (its job, then what it gives).
        return [{"step": 1, "label": "Wordplay type", "type": "wordplay_type"},
                {"step": 2, "label": "Step by step", "type": "elements"},
                {"step": 3, "label": "Explanation", "type": "explanation"},
                {"step": 4, "label": "Answer", "type": "answer"}]

    steps = []
    n = 1

    # Determine if we should show the full explanation
    show_full = is_admin or tier in ("HIGH", "MEDIUM", "PENDING", None)

    if clue["definition"]:
        steps.append({"step": n, "label": "Definition", "type": "definition"})
        n += 1
    if show_full and clue["wordplay_type"]:
        steps.append({"step": n, "label": "Wordplay type", "type": "wordplay_type"})
        n += 1
    if show_full and _has_explanation(clue):
        steps.append({"step": n, "label": "Explanation", "type": "explanation"})
        n += 1
    # Answer is always available as the final step
    steps.append({"step": n, "label": "Answer", "type": "answer"})
    return steps


def get_clues_by_slug(slug):
    """Find clues matching a slug, most recent first.

    Returns a list of clue rows (with structured_explanations joined).
    Generates slugs on the fly and matches against the requested slug.
    Since SQLite can't do regex slug generation, we search by the words
    in the slug and filter in Python.
    """
    db = get_db()
    # Extract search words from the slug (drop the trailing enumeration digits)
    parts = slug.split("-")
    # Find the content words (non-numeric, or numeric but not at the end)
    search_words = []
    for i, p in enumerate(parts):
        if p and not (p.isdigit() and i >= len(parts) - 2):
            search_words.append(p)

    if not search_words:
        return []

    # Use LIKE for the first few words to narrow candidates
    where_clauses = []
    params = []
    for w in search_words[:3]:
        where_clauses.append("LOWER(c.clue_text) LIKE ?")
        params.append(f"%{w}%")

    sql = """SELECT c.id, c.source, c.puzzle_number, c.publication_date,
                    c.clue_number, c.direction, c.clue_text, c.enumeration,
                    c.answer, c.definition, c.wordplay_type, c.explanation,
                    c.ai_explanation, se.components, se.confidence, se.model_version
             FROM clues c
             LEFT JOIN structured_explanations se ON se.clue_id = c.id
             WHERE c.source IN ('telegraph', 'times', 'guardian', 'independent', 'dailymail')
               AND c.clue_text IS NOT NULL
               AND %s
             ORDER BY c.publication_date DESC
             LIMIT 50""" % " AND ".join(where_clauses)

    rows = db.execute(sql, params).fetchall()

    # Filter to exact slug match in Python
    matches = []
    for row in rows:
        row_slug = clue_slug(row["clue_text"], row["enumeration"])
        if row_slug == slug:
            matches.append(row)

    return matches


def get_clue_by_id(clue_id):
    """Fetch a full clue row with structured_explanations data, or None."""
    db = get_db()
    row = db.execute(
        """SELECT c.*, se.components, se.confidence, se.model_version
           FROM clues c
           LEFT JOIN structured_explanations se ON se.clue_id = c.id
           WHERE c.id = ?""",
        (clue_id,),
    ).fetchone()
    return row


def get_hint_content(clue, step_type):
    """Return the display content for a given hint step type.

    A WFW pass parse feeds definition / wordplay type / explanation (the one-line
    mechanical summary); the answer always comes from the clues row. Old-system
    content is untouched when there is no WFW parse."""
    if step_type != "answer":
        from web.wfw_read import wfw_hint, has_wfw_pass
        if has_wfw_pass(clue["id"]):
            content = wfw_hint(clue["id"], step_type)
            if content:
                return content

    if step_type == "definition":
        return clue["definition"]
    elif step_type == "wordplay_type":
        return clue["wordplay_type"]
    elif step_type == "explanation":
        return _build_explanation(clue)
    elif step_type == "answer":
        return clue["answer"]
    return None


def _correct_mechanism(mech, word, letters):
    """Fix mislabelled piece mechanisms based on actual letter positions."""
    import re
    w = re.sub(r"[^A-Za-z]", "", word).upper()
    lt = letters.upper()
    if not w or len(w) < 2:
        return mech
    # "first_letter" producing 2+ chars that are first+last = outer_letters
    if mech == "first_letter" and len(lt) >= 2 and lt == w[0] + w[-1]:
        return "outer_letters"
    # "first_letter" but letters don't start with first char = last_letter check
    if mech == "first_letter" and len(lt) == 1 and lt != w[0] and lt == w[-1]:
        return "last_letter"
    return mech


def _describe_p_piece(p):
    """Describe a single P pipeline piece in the same style as S explanations.

    Each piece has: mechanism, clue_word, letters, and optionally
    indicator, source, deleted, deleted_word.
    """
    import re
    mech = p.get("mechanism", "")
    word = p.get("clue_word", "")
    letters = p.get("letters", "")
    indicator = p.get("indicator", "")
    source = p.get("source", "")
    deleted = p.get("deleted", "")
    deleted_word = p.get("deleted_word", "")

    if not mech or not word or not letters:
        return None

    # Fix mislabelled mechanisms
    mech = _correct_mechanism(mech, word, letters)

    # Mechanism-specific descriptions
    if mech == "synonym":
        return f'{letters} (synonym of "{word}")'
    elif mech == "abbreviation":
        return f'{letters} (abbreviation of "{word}")'
    elif mech == "anagram_fodder":
        return f'"{word}"'
    elif mech == "first_letter":
        if indicator:
            return f'{letters} ("{indicator}" of "{word}" = first letter(s))'
        return f'{letters} (first letter(s) of "{word}")'
    elif mech == "last_letter":
        if indicator:
            return f'{letters} ("{indicator}" of "{word}" = last letter(s))'
        return f'{letters} (last letter(s) of "{word}")'
    elif mech == "outer_letters":
        if indicator:
            return f'{letters} ("{indicator}" of "{word}" = outer letters)'
        return f'{letters} (outer letters of "{word}")'
    elif mech == "inner_letters":
        if indicator:
            return f'{letters} ("{indicator}" of "{word}" = inner letters)'
        return f'{letters} (inner letters of "{word}")'
    elif mech == "alternating":
        if indicator:
            return f'{letters} ("{indicator}" of "{word}" = alternating letters)'
        return f'{letters} (alternating letters of "{word}")'
    elif mech == "reversal":
        if indicator:
            return f'{letters} (reverse ["{indicator}"] of "{word}")'
        return f'{letters} (reverse of "{word}")'
    elif mech == "deletion":
        if source and deleted:
            if deleted_word:
                return f'{letters} ({source} minus {deleted} ["{deleted_word}"])'
            elif indicator:
                return f'{letters} ({source} minus {deleted} ["{indicator}"])'
            return f'{letters} ({source} minus {deleted})'
        if indicator:
            return f'{letters} ("{indicator}" of "{word}")'
        return f'{letters} (from "{word}")'
    elif mech == "homophone":
        if indicator:
            return f'{letters} (sounds like ["{indicator}"] "{word}")'
        return f'{letters} (sounds like "{word}")'
    elif mech == "hidden":
        return f'"{word}"'
    elif mech == "raw":
        return f'{letters} ("{word}")'
    else:
        return f'{letters} ("{word}", {mech})'


def _build_explanation(clue):
    """Build a human-readable explanation from components or raw text."""
    # Manual ai_explanation takes priority (human-curated)
    ai_expl = clue["ai_explanation"] if "ai_explanation" in clue.keys() else None
    if ai_expl:
        return ai_expl

    # Fall back to structured components from pipeline
    comps_json = clue["components"] if "components" in clue.keys() else None
    if comps_json:
        try:
            comps = json.loads(comps_json)
            if isinstance(comps, list):
                return None
            pieces = comps.get("ai_pieces", [])
            wtype = comps.get("wordplay_type", "")
            if pieces:
                part_strs = []
                for p in pieces:
                    desc = _describe_p_piece(p)
                    if desc:
                        part_strs.append(desc)
                if not part_strs:
                    return None

                # Format based on wordplay type
                if wtype == "anagram":
                    ana_words = [p.get("clue_word", "") for p in pieces
                                 if p.get("mechanism") == "anagram_fodder"]
                    extras = [s for s, p in zip(part_strs, pieces)
                              if p.get("mechanism") != "anagram_fodder"]
                    fodder = " ".join(ana_words) if ana_words else ""
                    # Find indicator from non-piece clue words (not yet available)
                    if fodder:
                        result = f'Anagram of "{fodder}"'
                        if extras:
                            result = f'{" + ".join(extras)} + {result}'
                        answer = clue["answer"] if "answer" in clue.keys() else ""
                        return f'{result} = {answer}'
                elif wtype == "hidden":
                    hid_words = [p.get("clue_word", "") for p in pieces
                                 if p.get("mechanism") == "hidden"]
                    answer = clue["answer"] if "answer" in clue.keys() else ""
                    if hid_words:
                        return f'Hidden in "{" ".join(hid_words)}" = {answer}'

                answer = clue["answer"] if "answer" in clue.keys() else ""
                return f'{" + ".join(part_strs)} = {answer}'
        except (json.JSONDecodeError, TypeError):
            pass

    return None
