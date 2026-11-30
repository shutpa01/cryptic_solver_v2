"""Browse routes — home page, puzzle lists, and clue search."""

import re

from flask import Blueprint, render_template, request, abort, jsonify, g

from web.db import get_db
from web.models import (BROWSE_SOURCES, TYPE_LABELS, _is_valid_type,
                        get_puzzle_list, get_custom_clues, classify_puzzle)

bp = Blueprint("browse", __name__)

SEARCH_SOURCES = ('telegraph', 'times', 'dailymail', 'guardian', 'independent')

_SOURCE_NAMES = {
    "telegraph": "Telegraph", "times": "Times", "dailymail": "Daily Mail",
    "guardian": "Guardian", "independent": "Independent", "cordelia": "Cordelia",
    "custom": "Custom",
}


def _source_name(source):
    return _SOURCE_NAMES.get(source, source.title())


def _public_sources():
    """BROWSE_SOURCES filtered for non-admin visitors: only the SERVED browse
    options (week-only relaunch, user 2026-07-13 — DT + DT prize, Times +
    Times Sunday, Guardian, Observer Everyman). Admin sees everything."""
    if getattr(g, "is_admin", False):
        return BROWSE_SOURCES
    from web.serving import SERVED_BROWSE
    return [s for s in BROWSE_SOURCES if (s[0], s[1]) in SERVED_BROWSE]


_PRIZE_CACHE = {}          # {date_iso: (built_at, [cards])}, per worker process
_PRIZE_TTL = 600           # seconds


def _this_weeks_prizes():
    """THIS WEEK'S PRIZE PUZZLES for the home page (user, 2026-11-30).

    The home page is the only page Google indexes, and Googlebot fetches it every
    1-4 days (nginx, 16-30 Nov). A day-old puzzle has almost no market, but a prize
    puzzle is worked on all week — so these are the one thing whose demand outlasts
    Google's lag. The prize puzzles are the weekend ones whose grids the nightly fills
    (scripts/fill_prize_grids.py): Saturday = Telegraph Prize Cryptic + Times; Sunday
    = Telegraph Prize Cryptic, Prize Toughie, Sunday Times, Everyman. So: every
    FULLY served (puzzle_is_served — never a 410/503 link) Saturday or Sunday puzzle
    from the last 7 days, newest first, with its first three clues as plain text.
    The Guardian's Saturday prize is not served (classify_puzzle returns None)."""
    import time
    from datetime import date, timedelta
    today = date.today()
    hit = _PRIZE_CACHE.get(today.isoformat())
    if hit and time.time() - hit[0] < _PRIZE_TTL:
        return hit[1]

    from web.serving import SERVED_SOURCES, puzzle_is_served
    from web.routes.clue import generate_clue_slug
    db = get_db()
    since = (today - timedelta(days=6)).isoformat()
    ph = ",".join("?" for _ in SERVED_SOURCES)
    rows = db.execute(
        "SELECT source, puzzle_number, MAX(publication_date) AS pub FROM clues "
        "WHERE source IN (%s) AND publication_date BETWEEN ? AND ? "
        "GROUP BY source, puzzle_number ORDER BY pub DESC, source" % ph,
        (*SERVED_SOURCES, since, today.isoformat())).fetchall()
    cards = []
    for r in rows:
        pub = date.fromisoformat(r["pub"][:10])
        if pub.weekday() not in (5, 6):                     # Saturday, Sunday
            continue
        slug, label = classify_puzzle(r["source"], r["puzzle_number"], r["pub"])
        if not slug or not puzzle_is_served(r["source"], r["puzzle_number"]):
            continue
        clues = db.execute(
            "SELECT id, clue_text, enumeration, clue_number, direction FROM clues "
            "WHERE source = ? AND puzzle_number = ? AND clue_text NOT LIKE 'See %' "
            "ORDER BY CASE WHEN direction = 'across' THEN 0 ELSE 1 END, "
            "CAST(clue_number AS INTEGER) LIMIT 3",
            (r["source"], str(r["puzzle_number"]))).fetchall()
        cards.append({
            "name": "%s %s %s" % (_source_name(r["source"]), label, r["puzzle_number"]),
            "date": "%s %d %s" % (pub.strftime("%a"), pub.day, pub.strftime("%b")),
            "url": "/%s/%s/%s" % (r["source"], slug, r["puzzle_number"]),
            "clues": [{"text": c["clue_text"], "enum": c["enumeration"] or "",
                       "ref": "%s%s" % (c["clue_number"], (c["direction"] or "")[:1]),
                       "url": "/clue/" + generate_clue_slug(c["clue_text"],
                                                            clue_id=c["id"])}
                      for c in clues],
        })
    _PRIZE_CACHE.clear()
    _PRIZE_CACHE[today.isoformat()] = (time.time(), cards)
    return cards


@bp.route("/")
def home():
    """Home page — browse by source and type."""
    try:
        prizes = _this_weeks_prizes()
    except Exception:
        prizes = []                # the home page must never fail over this block
    return render_template("home.html", sources=_public_sources(), prizes=prizes)


@bp.route("/puzzles")
def puzzles():
    """Puzzles page — browse all publications."""
    return render_template("puzzles.html", sources=_public_sources())


@bp.route("/about")
def about():
    """About Cordelia."""
    return render_template("about.html")


@bp.route("/privacy")
def privacy():
    """Privacy policy. Required as a public, linked page on the verified domain
    for Google's OAuth verification of the YouTube upload scopes."""
    return render_template("privacy.html")


@bp.route("/terms")
def terms():
    """Terms of use, including the prohibition on scraping."""
    return render_template("terms.html")


@bp.route("/search")
def search():
    """Search clues by text or puzzle number."""
    q = request.args.get("q", "").strip()
    if not q or len(q) < 3:
        return render_template("search.html", q=q, results=[], too_short=len(q) > 0)

    db = get_db()
    placeholders = ",".join("?" for _ in SEARCH_SOURCES)

    # PUZZLE-LEVEL DISPLAY RULE (user 2026-07-15): never surface a result that
    # links to a 410. A puzzle result shows only when the whole puzzle is served;
    # a clue result only when that clue is served. Admin sees everything.
    from web.serving import is_served, puzzle_is_served
    is_admin = g.get("is_admin", False)

    # Check if it looks like a puzzle number (e.g. "DT 31180", "29504", "times 5212")
    puzzle_match = re.match(
        r'^(?:dt|telegraph|times|guardian|independent|daily\s*mail)?\s*#?(\d{4,6})$',
        q, re.IGNORECASE,
    )
    if puzzle_match:
        num = puzzle_match.group(1)
        rows = db.execute(
            f"""SELECT DISTINCT source, puzzle_number, publication_date
               FROM clues
               WHERE puzzle_number = ? AND source IN ({placeholders})
               LIMIT 10""",
            (num, *SEARCH_SOURCES),
        ).fetchall()
        puzzles = []
        for r in rows:
            type_slug, type_label = classify_puzzle(r["source"], r["puzzle_number"], r["publication_date"])
            if type_slug and (is_admin or puzzle_is_served(r["source"], r["puzzle_number"])):
                puzzles.append({
                    "source": r["source"],
                    "puzzle_number": r["puzzle_number"],
                    "type_slug": type_slug,
                    "type_label": type_label,
                    "publication_date": r["publication_date"],
                })
        if puzzles:
            return render_template("search.html", q=q, results=[], puzzles=puzzles)

    # Search by clue text
    words = q.split()[:6]
    conditions = []
    params = []
    for word in words:
        conditions.append("lower(c.clue_text) LIKE ?")
        params.append(f"%{word.lower()}%")

    where_clause = " AND ".join(conditions)
    rows = db.execute(
        f"""SELECT c.id, c.clue_text, c.answer, c.enumeration,
                   c.source, c.puzzle_number, c.publication_date
           FROM clues c
           WHERE {where_clause}
             AND c.answer IS NOT NULL AND length(c.answer) > 0
             AND c.source IN ({placeholders})
           ORDER BY c.publication_date DESC
           LIMIT 50""",
        (*params, *SEARCH_SOURCES),
    ).fetchall()

    from web.routes.clue import generate_clue_slug
    from web.serving import archive_answer
    results = []
    for r in rows:
        # A result may be a fully solved clue OR an archive page (the answer
        # alone — web/serving.archive_answer). Both are real pages, so both
        # belong in search; the rule remains that we never link to a 410.
        # Before this, someone typing a clue we hold the answer to got "no
        # results" while Google was being offered the very same page (user,
        # 2026-08-29).
        if not (is_admin or is_served(r["source"], r["id"]) or archive_answer(r)):
            continue
        slug = generate_clue_slug(r["clue_text"], clue_id=r["id"])
        results.append({**dict(r), "slug": slug})

    return render_template("search.html", q=q, results=results, puzzles=[])


@bp.route("/search/suggest")
def search_suggest():
    """Typeahead suggestions for the search box."""
    q = request.args.get("q", "").strip()
    if not q or len(q) < 3:
        return jsonify([])

    db = get_db()
    placeholders = ",".join("?" for _ in SEARCH_SOURCES)

    # Same display rule as /search — suggestions must never link to a 410.
    from web.serving import is_served, puzzle_is_served
    is_admin = g.get("is_admin", False)

    # Puzzle number search
    puzzle_match = re.match(
        r'^(?:dt|telegraph|times|guardian|independent|daily\s*mail)?\s*#?(\d{4,6})$',
        q, re.IGNORECASE,
    )
    if puzzle_match:
        num = puzzle_match.group(1)
        rows = db.execute(
            f"""SELECT DISTINCT source, puzzle_number, publication_date
               FROM clues
               WHERE puzzle_number = ? AND source IN ({placeholders})
               LIMIT 10""",
            (num, *SEARCH_SOURCES),
        ).fetchall()
        results = []
        for r in rows:
            type_slug, type_label = classify_puzzle(r["source"], r["puzzle_number"], r["publication_date"])
            if type_slug and (is_admin or puzzle_is_served(r["source"], r["puzzle_number"])):

                sname = _source_name(r["source"])
                results.append({
                    "type": "puzzle",
                    "text": f"{sname} {type_label} #{r['puzzle_number']}",
                    "date": r["publication_date"] or "",
                    "url": f"/{r['source']}/{type_slug}/{r['puzzle_number']}",
                })
        if results:
            return jsonify(results)

    # Clue text search
    words = q.split()[:6]
    conditions = []
    params = []
    for word in words:
        conditions.append("lower(c.clue_text) LIKE ?")
        params.append(f"%{word.lower()}%")

    where_clause = " AND ".join(conditions)
    rows = db.execute(
        f"""SELECT c.id, c.clue_text, c.answer, c.enumeration, c.source
           FROM clues c
           WHERE {where_clause}
             AND c.answer IS NOT NULL AND length(c.answer) > 0
             AND c.source IN ({placeholders})
           ORDER BY c.publication_date DESC
           LIMIT 8""",
        (*params, *SEARCH_SOURCES),
    ).fetchall()

    from web.routes.clue import generate_clue_slug
    from web.serving import archive_answer
    results = []
    for r in rows:
        # Same rule as /search above: solved clue or archive page, never a 410.
        if not (is_admin or is_served(r["source"], r["id"]) or archive_answer(r)):
            continue
        slug = generate_clue_slug(r["clue_text"], clue_id=r["id"])
        if slug:
            enum = f" ({r['enumeration']})" if r["enumeration"] else ""
            results.append({
                "type": "clue",
                "text": r["clue_text"] + enum,
                "answer": r["answer"],
                "source": _source_name(r["source"]),
                "url": f"/clue/{slug}",
            })
    return jsonify(results)


@bp.route("/<source>/<puzzle_type>/")
def puzzle_list(source, puzzle_type):
    """Paginated puzzle list for a source/type combination."""
    if not _is_valid_type(source, puzzle_type):
        abort(404)

    # CUSTOM is not a publication (user, 2026-09-10): clues written by other
    # people, pasted one at a time, shown as ONE list ordered newest first —
    # not a list of puzzles. Admin only: `custom` is absent from SERVED_BROWSE
    # so the card never appears for the public, and this 404 makes guessing the
    # URL no better than not knowing it.
    if source == "custom":
        if not g.get("is_admin"):
            abort(404)
        from flask import current_app
        return render_template(
            "custom_list.html",
            clues=get_custom_clues(),
            solver_base=current_app.config.get("WFW_ADMIN_BASE", "/solver"),
        )

    page = request.args.get("page", 1, type=int)
    if page < 1:
        page = 1

    type_label = TYPE_LABELS[(source, puzzle_type)]
    puzzles, total_pages = get_puzzle_list(source, puzzle_type, page)

    return render_template(
        "puzzle_list.html",
        source=source,
        puzzle_type=puzzle_type,
        type_label=type_label,
        puzzles=puzzles,
        page=page,
        total_pages=total_pages,
    )
