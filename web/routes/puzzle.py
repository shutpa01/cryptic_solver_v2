"""Puzzle routes — individual puzzle page with clues."""

import json
import re

from flask import Blueprint, render_template, abort, make_response, request, Response, g

from web.models import (
    classify_puzzle, TYPE_LABELS, _is_valid_type, get_puzzle_clues,
    get_puzzle_date, compute_hint_tier, get_hint_steps, compute_solve_source,
    get_puzzle_grid_data, get_puzzle_grid_solution,
)
from web.routes.hints import generate_token
from web.routes.clue import generate_clue_slug
from web.grid import reconstruct_grid, parse_grid_solution, build_grid_from_json
from web.rate_limit import rate_limit
from web.session_token import issue_session_cookie

bp = Blueprint("puzzle", __name__)


@bp.route("/<source>/<puzzle_type>/<int:puzzle_number>")
@rate_limit(scope="puzzle_page", limit=60, window=60)
def puzzle(source, puzzle_type, puzzle_number):
    """Puzzle page showing all clues with hint tier badges and reveal buttons."""
    # Validate source/type
    if not _is_valid_type(source, puzzle_type):
        abort(404)

    # Verify puzzle_number falls within the expected range for this type
    actual_slug, _ = classify_puzzle(source, puzzle_number)
    if actual_slug != puzzle_type:
        abort(404)

    clues = get_puzzle_clues(source, puzzle_number)

    # Don't show future-dated cordelia puzzles (prepared a day ahead) — except for admin
    if clues and source == "cordelia" and not g.get("is_admin"):
        from datetime import date as _date
        pub = get_puzzle_date(source, puzzle_number)
        if pub and pub > _date.today().isoformat():
            clues = None

    if not clues:
        abort(404)

    # PUZZLE-LEVEL DISPLAY RULE (user 2026-07-15): a puzzle page exists for the
    # public only when EVERY one of its clues is served (week-only, no legacy —
    # clues serve one by one, the puzzle displays when all of them do). One
    # unserved clue hides the whole puzzle at its stable URL; it returns
    # (resurrection) when the last clue is solved. Admin always sees the page —
    # it is the walk-the-puzzle workspace (Cascade/Prefill, /hs links).
    from web.serving import (puzzle_is_served, puzzle_in_progress,
                             IN_PROGRESS_RETRY_AFTER)
    if not g.get("is_admin") and not puzzle_is_served(source, puzzle_number):
        # A recent puzzle still being finished is temporary, not gone (user,
        # 2026-11-16) — see web/serving.py IN-PROGRESS PUZZLES ANSWER 503.
        if puzzle_in_progress(source, puzzle_number):
            resp = make_response(
                "<!doctype html><title>Coming shortly</title>"
                "<meta name=\"robots\" content=\"noindex\">"
                "<p>This puzzle's explanations are being finished. "
                "Please try again shortly.</p>", 503)
            resp.headers["Retry-After"] = str(IN_PROGRESS_RETRY_AFTER)
            resp.headers["Cache-Control"] = "no-store"
            return resp
        abort(410)

    pub_date = get_puzzle_date(source, puzzle_number)
    type_label = TYPE_LABELS[(source, puzzle_type)]

    # Split into across/down and attach tier info + tokens
    across = []
    down = []
    from web.coverage import coverage_warning as _coverage_warning
    for clue in clues:
        tier, max_steps = compute_hint_tier(clue)
        steps = get_hint_steps(clue, tier=tier, is_admin=g.get("is_admin", False))
        clue_dict = dict(clue)
        clue_dict["tier"] = tier
        clue_dict["solve_source"] = compute_solve_source(clue)
        clue_dict["coverage_warning"] = _coverage_warning(
            clue["id"], clue["answer"], clue["wordplay_type"], tier,
            ai_explanation=clue["ai_explanation"],
        )
        clue_dict["max_steps"] = max_steps
        clue_dict["total_steps"] = len(steps)
        clue_dict["steps"] = steps
        # Generate token for clues that have hints to reveal
        if steps:
            clue_dict["token"] = generate_token(clue["id"])
        else:
            clue_dict["token"] = None
        # Slug for individual clue page link
        clue_dict["slug"] = generate_clue_slug(clue["clue_text"] or "", clue_id=clue["id"])
        if clue["direction"] == "across":
            across.append(clue_dict)
        else:
            down.append(clue_dict)

    # Detect linked clues: "See N Across/Down" or "See N"
    all_clues_list = across + down
    clue_by_key = {}  # (clue_number, direction) -> clue_dict
    for c in all_clues_list:
        clue_by_key[(str(c["clue_number"]), c["direction"])] = c

    for c in all_clues_list:
        c["is_linked_ref"] = False  # "See X" pointer clue
        c["linked_to"] = None       # ID of the "See X" clue that points to us
        c["linked_label"] = None    # e.g. "8d"
        c["linked_id"] = None       # clue ID of the linked clue

    for c in all_clues_list:
        text = (c.get("clue_text") or "").strip()
        # Match "See N Across/Down" or "See N"
        m = re.match(r"^See (\d+)\s*(Across|Down|across|down)?$", text)
        if m:
            ref_num = m.group(1)
            ref_dir = (m.group(2) or "").lower()
            if not ref_dir:
                # Bare "See N" — guess direction from context
                ref_dir = "across" if (ref_num, "across") in clue_by_key else "down"
            target = clue_by_key.get((ref_num, ref_dir))
            if target:
                c["is_linked_ref"] = True
                target["linked_to"] = c["id"]
                target["linked_label"] = str(c["clue_number"]) + c["direction"][0]
                target["linked_id"] = c["id"]

    is_prize = puzzle_type in ("prize", "prize-cryptic", "prize-toughie", "sunday")
    # Guardian Saturday cryptic is a prize puzzle
    if not is_prize and source == "guardian" and pub_date:
        try:
            from datetime import datetime
            dow = datetime.strptime(pub_date, "%Y-%m-%d").weekday()
            if dow == 5:  # Saturday
                is_prize = True
        except (ValueError, TypeError):
            pass
    # After 6 days, show answers normally (competition period over)
    if is_prize and pub_date:
        try:
            from datetime import datetime, timedelta
            pub = datetime.strptime(pub_date, "%Y-%m-%d")
            if datetime.now() - pub > timedelta(days=6):
                is_prize = False
        except (ValueError, TypeError):
            pass

    from web.models import get_source_puzzle_url
    source_puzzle_url = get_source_puzzle_url(source, puzzle_number)

    # Check for grid crossing conflicts (admin only — avoid cost for regular users)
    grid_conflicts = []
    if g.get("is_admin"):
        clue_data = get_puzzle_grid_data(source, puzzle_number)
        grid = build_grid_from_json(source, puzzle_number, clue_data)
        if grid and grid.get("conflicts"):
            grid_conflicts = grid["conflicts"]

    # Tutorial mode: pre-fill solved clues
    tutorial_prefill = "{}"
    if request.args.get("tutorial") == "1":
        import json as _json
        unsolved = {("6", "across"), ("9", "across"), ("10", "across"), ("14", "across"),
                    ("15", "across"), ("19", "across"), ("21", "across"),
                    ("4", "down"), ("8", "down"), ("22", "down")}
        prefill = {}
        for c in all_clues_list:
            key = (str(c["clue_number"]), c["direction"])
            if key not in unsolved and c.get("answer"):
                prefill[str(c["id"])] = {"value": _letters(c["answer"]), "correct": True}
        tutorial_prefill = _json.dumps(prefill)

    # Check if a grid is available for this puzzle (stored solution or JSON)
    has_grid = get_puzzle_grid_solution(source, puzzle_number) is not None
    if not has_grid:
        from scraper.danword.danword_lookup import find_puzzle_json
        has_grid = find_puzzle_json(source, puzzle_number) is not None

    # A ONE-CLUE puzzle: solve mode works on it with no grid, because the only
    # things solve mode needs a grid FOR are crossings and the grid display, and
    # a single clue has neither and wants neither (user, 2026-09-10, of the
    # custom Reddit clues: "all the solving tools at my disposal, but just for a
    # single clue, there is no grid"). Without this the Solve button refused with
    # "No grid available for this puzzle" and the answer box never appeared.
    # Keyed on the CLUE COUNT, not the source: no newspaper puzzle has one clue,
    # so no existing puzzle's behaviour can change.
    solo_clue = len(all_clues_list) == 1

    # Structured data + SEO title/heading/description. The title targets the
    # search forms people actually type ("times cryptic crossword 29596",
    # "DT 31205"); the heading is the keyword-rich H1.
    from web.routes.clue_seo import (
        generate_puzzle_breadcrumb_schema, generate_puzzle_faq_schema,
        generate_puzzle_title, generate_puzzle_heading,
        generate_puzzle_meta_description,
    )
    breadcrumb_schema = generate_puzzle_breadcrumb_schema(source, puzzle_type, type_label, puzzle_number)
    faq_schema = generate_puzzle_faq_schema(source, type_label, puzzle_number,
                                            len(all_clues_list), pub_date,
                                            puzzle_type=puzzle_type)
    seo_title = generate_puzzle_title(source, puzzle_type, type_label, puzzle_number)
    seo_heading = generate_puzzle_heading(source, puzzle_type, type_label, puzzle_number)
    meta_description = generate_puzzle_meta_description(
        source, puzzle_type, type_label, puzzle_number, len(all_clues_list), pub_date)

    # The WFW clue-page CLUTCH: every clue id of this puzzle, page order. The admin
    # HS/WFW links must carry it (as `from` / the id list) so "back to clue page"
    # inside the solver returns to the WHOLE puzzle — losing it collapses the back
    # link to a single clue (fault fixed twice before; see wfw_web.py hs_route).
    wfw_clutch = ",".join(str(c["id"]) for c in all_clues_list)

    # Which clue (if any) is already marked for today's reel, so the button
    # renders in the right state rather than always looking unpicked.
    from core.reel_pick import get_pick

    response = make_response(render_template(
        "puzzle.html",
        reel_pick=get_pick(),
        wfw_clutch=wfw_clutch,
        source=source,
        puzzle_type=puzzle_type,
        type_label=type_label,
        puzzle_number=puzzle_number,
        publication_date=pub_date,
        across=across,
        down=down,
        is_prize=is_prize,
        has_grid=has_grid,
        solo_clue=solo_clue,
        source_puzzle_url=source_puzzle_url,
        grid_conflicts=grid_conflicts,
        tutorial_prefill=tutorial_prefill,
        breadcrumb_schema=breadcrumb_schema,
        faq_schema=faq_schema,
        seo_title=seo_title,
        seo_heading=seo_heading,
        meta_description=meta_description,
    ))
    return issue_session_cookie(response)


@bp.route("/<source>/<puzzle_type>/<int:puzzle_number>/grid")
def puzzle_grid(source, puzzle_type, puzzle_number):
    """Return the completed crossword grid as an HTMX fragment."""
    if not _is_valid_type(source, puzzle_type):
        abort(404)

    actual_slug, _ = classify_puzzle(source, puzzle_number)
    if actual_slug != puzzle_type:
        abort(404)

    # Path 1: JSON structure — authoritative for black vs white cells.
    # The stored solution string can mismark unchecked cells as black.
    all_clue_data = get_puzzle_grid_data(source, puzzle_number)
    grid = build_grid_from_json(source, puzzle_number, all_clue_data)
    if grid is not None:
        return render_template("partials/grid.html", grid=grid)

    # Path 2: Stored solution — fallback when no JSON available
    stored = get_puzzle_grid_solution(source, puzzle_number)
    if stored:
        solution, grid_rows, grid_cols = stored
        grid = parse_grid_solution(solution, grid_rows, grid_cols)
        if grid is not None:
            return render_template("partials/grid.html", grid=grid)

    # Path 3: algorithmic reconstruction (last resort — slow, may be inaccurate)
    if all_clue_data:
        grid = reconstruct_grid(all_clue_data)
        if grid is not None:
            return render_template("partials/grid.html", grid=grid)

    return render_template("partials/grid_error.html")


@bp.route("/<source>/<puzzle_type>/<int:puzzle_number>/grid-progress")
def puzzle_grid_progress(source, puzzle_type, puzzle_number):
    """Return the crossword grid showing only solved clues.

    Query param: solved — comma-separated clue IDs that the user has correctly solved.
    Unsolved cells are shown as empty white squares.
    """
    if not _is_valid_type(source, puzzle_type):
        abort(404)

    actual_slug, _ = classify_puzzle(source, puzzle_number)
    if actual_slug != puzzle_type:
        abort(404)

    # Parse solved clue IDs
    solved_param = request.args.get("solved", "")
    solved_ids = set()
    if solved_param:
        for s in solved_param.split(","):
            try:
                solved_ids.add(int(s.strip()))
            except ValueError:
                pass

    # Parse user-provided answers (for prize puzzles where DB has no answer)
    answers_param = request.args.get("answers", "")
    user_answers = {}
    if answers_param:
        try:
            user_answers = json.loads(answers_param)  # {clue_id: "ANSWER"}
        except (json.JSONDecodeError, TypeError):
            pass

    # Get all clue data, then filter to only solved clues
    all_clue_data = get_puzzle_grid_data(source, puzzle_number)

    # Detect linked clue pairs (spanning answers)
    from web.db import get_db
    db = get_db()
    all_puzzle_clues = db.execute(
        "SELECT id, clue_number, direction, answer, clue_text FROM clues WHERE source = ? AND puzzle_number = ?",
        (source, str(puzzle_number)),
    ).fetchall()

    # Build link map: "See X" clue -> main clue
    linked_pairs = {}  # {see_clue_id: main_clue_id}
    clue_by_key = {}
    for c in all_puzzle_clues:
        clue_by_key[(str(c["clue_number"]), c["direction"])] = c
    for c in all_puzzle_clues:
        text = (c["clue_text"] or "").strip()
        m = re.match(r"^See (\d+)\s*(Across|Down|across|down)?$", text)
        if m:
            ref_num = m.group(1)
            ref_dir = (m.group(2) or "").lower()
            if not ref_dir:
                ref_dir = "across" if (ref_num, "across") in clue_by_key else "down"
            target = clue_by_key.get((ref_num, ref_dir))
            if target:
                linked_pairs[c["id"]] = target["id"]

    # Get solved clue_number+direction pairs, and merge user answers for missing DB answers
    solved_clues = set()
    if solved_ids:
        placeholders = ",".join("?" * len(solved_ids))
        rows = db.execute(
            f"SELECT id, clue_number, direction, answer FROM clues WHERE id IN ({placeholders})",
            list(solved_ids),
        ).fetchall()
        for r in rows:
            solved_clues.add((str(r["clue_number"]), r["direction"]))
            if (not r["answer"] or r["answer"].strip() == "") and str(r["id"]) in user_answers:
                user_ans = user_answers[str(r["id"])]
                # Check if this is a linked clue — need to split the answer
                # Find the paired clue
                see_id = None
                main_id = None
                for see, main in linked_pairs.items():
                    if main == r["id"]:
                        see_id = see
                        main_id = r["id"]
                        break
                    if see == r["id"]:
                        see_id = r["id"]
                        main_id = main
                        break

                if see_id and main_id:
                    # This is a spanning clue — we'll split after building the grid
                    # For now, store the full answer; splitting happens below
                    all_clue_data.append({
                        "clue_number": r["clue_number"],
                        "direction": r["direction"],
                        "answer": user_ans,
                        "_spanning": True,
                        "_see_id": see_id,
                        "_main_id": main_id,
                    })
                else:
                    all_clue_data.append({
                        "clue_number": r["clue_number"],
                        "direction": r["direction"],
                        "answer": user_ans,
                    })

    # For spanning clues, split the full answer between grid positions
    # First build the full grid to count cells per clue
    _split_spanning_answers(all_clue_data, source, puzzle_number, linked_pairs, clue_by_key, solved_clues)

    # Build grid with only solved answers
    solved_clue_data = [
        c for c in all_clue_data
        if (str(c["clue_number"]), c["direction"]) in solved_clues
    ] + _own_letters(all_puzzle_clues, solved_ids, user_answers)

    # Path 1: JSON — works with partial data
    # Build full solution grid (for reveal-letter feature in solve mode)
    full_grid = build_grid_from_json(source, puzzle_number, all_clue_data)
    grid = build_grid_from_json(source, puzzle_number, solved_clue_data)
    if grid is not None:
        # Embed solution letters on empty cells for click-to-reveal
        if full_grid:
            for r_idx, row in enumerate(grid["cells"]):
                for c_idx, cell in enumerate(row):
                    if cell is not None and cell.get("letter") == "":
                        full_cell = full_grid["cells"][r_idx][c_idx]
                        if full_cell and full_cell.get("letter"):
                            cell["solution"] = full_cell["letter"]
        return render_template("partials/grid.html", grid=grid)

    # Path 2: stored solution — blank unsolved cells
    stored = get_puzzle_grid_solution(source, puzzle_number)
    if stored:
        solution, grid_rows, grid_cols = stored
        full_grid_2 = parse_grid_solution(solution, grid_rows, grid_cols)
        if full_grid_2 is not None:
            # Save full solution before blanking
            full_letters = {}
            for r_idx, row in enumerate(full_grid_2["cells"]):
                for c_idx, cell in enumerate(row):
                    if cell and cell.get("letter"):
                        full_letters[(r_idx, c_idx)] = cell["letter"]
            _blank_unsolved(full_grid_2, solved_clue_data, all_clue_data)
            # Embed solution on empty cells
            for r_idx, row in enumerate(full_grid_2["cells"]):
                for c_idx, cell in enumerate(row):
                    if cell is not None and cell.get("letter") == "" and (r_idx, c_idx) in full_letters:
                        cell["solution"] = full_letters[(r_idx, c_idx)]
            return render_template("partials/grid.html", grid=full_grid_2)

    # Path 3: reconstruct from FULL data, then blank unsolved
    if all_clue_data:
        full_grid_3 = reconstruct_grid(all_clue_data)
        if full_grid_3 is not None:
            full_letters = {}
            for r_idx, row in enumerate(full_grid_3["cells"]):
                for c_idx, cell in enumerate(row):
                    if cell and cell.get("letter"):
                        full_letters[(r_idx, c_idx)] = cell["letter"]
            _blank_unsolved(full_grid_3, solved_clue_data, all_clue_data)
            for r_idx, row in enumerate(full_grid_3["cells"]):
                for c_idx, cell in enumerate(row):
                    if cell is not None and cell.get("letter") == "" and (r_idx, c_idx) in full_letters:
                        cell["solution"] = full_letters[(r_idx, c_idx)]
            return render_template("partials/grid.html", grid=full_grid_3)

    return render_template("partials/grid_error.html")


def _letters(text):
    """An answer as its grid letters: A-Z only, upper case. Hyphens, spaces and
    apostrophes never occupy a tile (user 2026-12-07, CO-ORDINATE 2-8); web/grid.py
    already places letters this way, so every comparison here must match it."""
    return re.sub(r"[^A-Za-z]", "", text or "").upper()


def _own_letters(puzzle_clues, solved_ids, user_answers):
    """The solver's OWN answers for added clues, as grid entries that override the DB.

    User, 2026-12-02: "If I type the wrong answer, the right answer is put in the
    puzzle!!" Add to grid places whatever was TYPED (it is not a correctness check —
    Check is), but grid-progress and crossings used to draw the DB answer for every
    added clue and the typed letters only when the DB had none. A wrong answer showed
    up as the right one, and its letters leaked as crossings into other clues.

    Only a typed answer the same length as the DB answer is taken. A spanning answer
    (BATTLE OF HASTINGS across two grid slots) is typed whole and is longer than either
    slot's DB answer; those keep the existing split path. Appended AFTER the DB entries,
    so it wins in build_grid_from_json (later entries overwrite) and in solved_lookup."""
    out = []
    for c in puzzle_clues:
        if c["id"] not in solved_ids:
            continue
        db_ans = _letters(c["answer"])
        typed = _letters(user_answers.get(str(c["id"])))
        if db_ans and typed and len(typed) == len(db_ans):
            out.append({"clue_number": c["clue_number"], "direction": c["direction"],
                        "answer": typed})
    return out


def _split_spanning_answers(all_clue_data, source, puzzle_number, linked_pairs, clue_by_key, solved_clues):
    """Split spanning answers (e.g. BATTLE OF HASTINGS) between two grid positions.

    Builds a temporary full grid to count cells per clue, then replaces
    the full answer with the correct portion for each grid position.
    """
    spanning = [c for c in all_clue_data if c.get("_spanning")]
    if not spanning:
        return

    # Build full grid from ALL clue data (to get cell counts)
    full_data = get_puzzle_grid_data(source, puzzle_number)
    temp_grid = build_grid_from_json(source, puzzle_number, full_data)
    if temp_grid is None:
        temp_grid = reconstruct_grid(full_data) if full_data else None
    if temp_grid is None:
        return

    # Count cells per clue position
    cells = temp_grid["cells"]
    rows = len(cells)
    cols = len(cells[0]) if rows > 0 else 0
    clue_cell_counts = {}  # (clue_number, direction) -> cell count

    for r in range(rows):
        for c_idx in range(cols):
            cell = cells[r][c_idx]
            if cell is None or "number" not in cell:
                continue
            num = str(cell["number"])
            is_across = (c_idx + 1 < cols and cells[r][c_idx + 1] is not None and
                         (c_idx == 0 or cells[r][c_idx - 1] is None))
            is_down = (r + 1 < rows and cells[r + 1][c_idx] is not None and
                       (r == 0 or cells[r - 1][c_idx] is None))
            if is_across:
                count = 0
                ci = c_idx
                while ci < cols and cells[r][ci] is not None:
                    count += 1
                    ci += 1
                clue_cell_counts[(num, "across")] = count
            if is_down:
                count = 0
                ri = r
                while ri < rows and cells[ri][c_idx] is not None:
                    count += 1
                    ri += 1
                clue_cell_counts[(num, "down")] = count

    # Now split each spanning answer
    for c in spanning:
        full_answer = _letters(c["answer"])
        see_id = c["_see_id"]
        main_id = c["_main_id"]

        # Find the see clue's position
        see_clue = None
        for pc in clue_by_key.values():
            if pc["id"] == see_id:
                see_clue = pc
                break

        main_key = (str(c["clue_number"]), c["direction"])
        see_key = (str(see_clue["clue_number"]), see_clue["direction"]) if see_clue else None

        main_cells = clue_cell_counts.get(main_key, 0)
        see_cells = clue_cell_counts.get(see_key, 0) if see_key else 0

        if main_cells + see_cells == len(full_answer):
            # Split correctly
            c["answer"] = full_answer[:main_cells]
            # Add the see clue's portion
            if see_clue and see_key:
                solved_clues.add(see_key)
                all_clue_data.append({
                    "clue_number": see_clue["clue_number"],
                    "direction": see_clue["direction"],
                    "answer": full_answer[main_cells:],
                })
        # Clean up internal keys
        c.pop("_spanning", None)
        c.pop("_see_id", None)
        c.pop("_main_id", None)


def _blank_unsolved(grid, solved_clue_data, all_clue_data):
    """Keep only solved clue letters in the grid, blank the rest.

    Walks the grid to find clue start positions, traces each word across/down,
    and keeps letters only for solved clues.
    """
    cells = grid["cells"]
    rows = len(cells)
    cols = len(cells[0]) if rows > 0 else 0

    # Build solved answer lookup: {(clue_number, direction): "ANSWER"}
    solved_lookup = {}
    for c in solved_clue_data:
        ans = _letters(c.get("answer"))
        if ans:
            solved_lookup[(str(c["clue_number"]), c["direction"])] = ans

    # Find all clue starts and trace their cells
    solved_cells = set()  # (row, col) positions to keep

    for r in range(rows):
        for c in range(cols):
            cell = cells[r][c]
            if cell is None or "number" not in cell:
                continue
            num = str(cell["number"])

            # Check across: is there a cell to the right and no cell to the left?
            is_across = (c + 1 < cols and cells[r][c + 1] is not None and
                         (c == 0 or cells[r][c - 1] is None))
            # Check down: is there a cell below and no cell above?
            is_down = (r + 1 < rows and cells[r + 1][c] is not None and
                       (r == 0 or cells[r - 1][c] is None))

            # The letter written is the solved answer's own (the solver's typed one
            # where it overrides the DB — see _own_letters), not the stored solution.
            if is_across and (num, "across") in solved_lookup:
                ans = solved_lookup[(num, "across")]
                for i, ch in enumerate(ans):
                    if c + i < cols and cells[r][c + i] is not None:
                        solved_cells.add((r, c + i))
                        cells[r][c + i]["letter"] = ch

            if is_down and (num, "down") in solved_lookup:
                ans = solved_lookup[(num, "down")]
                for i, ch in enumerate(ans):
                    if r + i < rows and cells[r + i][c] is not None:
                        solved_cells.add((r + i, c))
                        cells[r + i][c]["letter"] = ch

    # Blank all cells NOT in solved_cells
    for r in range(rows):
        for c in range(cols):
            if cells[r][c] is not None and (r, c) not in solved_cells:
                cells[r][c]["letter"] = ""


@bp.route("/<source>/<puzzle_type>/<int:puzzle_number>/crossings")
def puzzle_crossings(source, puzzle_type, puzzle_number):
    """Return crossing letter patterns for unsolved clues as JSON.

    Query param: solved — comma-separated clue IDs the user has solved.
    Returns: {clue_id: "B_L_P__K", ...} for each unsolved clue with crossings.
    """
    if not _is_valid_type(source, puzzle_type):
        abort(404)

    actual_slug, _ = classify_puzzle(source, puzzle_number)
    if actual_slug != puzzle_type:
        abort(404)

    # Parse solved clue IDs
    solved_param = request.args.get("solved", "")
    solved_ids = set()
    if solved_param:
        for s in solved_param.split(","):
            try:
                solved_ids.add(int(s.strip()))
            except ValueError:
                pass

    # Parse revealed cells {"row,col": "LETTER"}
    revealed_param = request.args.get("revealed", "")
    revealed_cells = {}
    if revealed_param:
        try:
            raw = json.loads(revealed_param)
            for key, letter in raw.items():
                parts = key.split(",")
                if len(parts) == 2:
                    revealed_cells[(int(parts[0]), int(parts[1]))] = letter
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    if not solved_ids and not revealed_cells:
        return Response("{}", mimetype="application/json")

    # Parse user-provided answers
    answers_param = request.args.get("answers", "")
    user_answers = {}
    if answers_param:
        try:
            user_answers = json.loads(answers_param)
        except (json.JSONDecodeError, TypeError):
            pass

    from web.db import get_db
    db = get_db()

    # Get ALL clues for this puzzle (need id, clue_number, direction, answer, clue_text)
    all_clues = db.execute(
        """SELECT id, clue_number, direction, answer, enumeration, clue_text
           FROM clues WHERE source = ? AND puzzle_number = ?""",
        (source, str(puzzle_number)),
    ).fetchall()

    # Build solved answer lookup (DB answer, or user answer as fallback)
    solved_lookup = {}
    for c in all_clues:
        if c["id"] in solved_ids:
            ans = c["answer"]
            if not ans or ans.strip() == "":
                ans = user_answers.get(str(c["id"]), "")
            if ans:
                solved_lookup[(str(c["clue_number"]), c["direction"])] = _letters(ans)
    # The solver's own letters win over the DB's (see _own_letters): a wrong answer
    # added to the grid must give its WRONG letters as crossings, not the right ones.
    own = {(str(o["clue_number"]), o["direction"]): o["answer"]
           for o in _own_letters(all_clues, solved_ids, user_answers)}
    solved_lookup.update(own)

    # Build the full grid — merge user answers for clues missing DB answers
    all_clue_data = get_puzzle_grid_data(source, puzzle_number)
    existing_keys = {(str(c["clue_number"]), c["direction"]) for c in all_clue_data}
    for c in all_clues:
        key = (str(c["clue_number"]), c["direction"])
        if key not in existing_keys and str(c["id"]) in user_answers:
            all_clue_data.append({
                "clue_number": c["clue_number"],
                "direction": c["direction"],
                "answer": user_answers[str(c["id"])],
            })

    full_grid = build_grid_from_json(source, puzzle_number, all_clue_data)
    if full_grid is None:
        stored = get_puzzle_grid_solution(source, puzzle_number)
        if stored:
            solution, grid_rows, grid_cols = stored
            full_grid = parse_grid_solution(solution, grid_rows, grid_cols)
        elif all_clue_data:
            full_grid = reconstruct_grid(all_clue_data)

    if full_grid is None:
        return Response("{}", mimetype="application/json")

    cells = full_grid["cells"]
    rows = len(cells)
    cols = len(cells[0]) if rows > 0 else 0

    # Map each cell to its letter from the full grid
    full_letters = {}
    for r in range(rows):
        for c in range(cols):
            if cells[r][c] is not None and cells[r][c].get("letter"):
                full_letters[(r, c)] = cells[r][c]["letter"]

    # Find which cells are filled by solved clues
    solved_cells = set()
    for r in range(rows):
        for c in range(cols):
            cell = cells[r][c]
            if cell is None or "number" not in cell:
                continue
            num = str(cell["number"])
            is_across = (c + 1 < cols and cells[r][c + 1] is not None and
                         (c == 0 or cells[r][c - 1] is None))
            is_down = (r + 1 < rows and cells[r + 1][c] is not None and
                       (r == 0 or cells[r - 1][c] is None))
            if is_across and (num, "across") in solved_lookup:
                ans = solved_lookup[(num, "across")]
                for i in range(len(ans)):
                    if c + i < cols and cells[r][c + i] is not None:
                        solved_cells.add((r, c + i))
                        if (num, "across") in own:
                            full_letters[(r, c + i)] = ans[i]
            if is_down and (num, "down") in solved_lookup:
                ans = solved_lookup[(num, "down")]
                for i in range(len(ans)):
                    if r + i < rows and cells[r + i][c] is not None:
                        solved_cells.add((r + i, c))
                        if (num, "down") in own:
                            full_letters[(r + i, c)] = ans[i]

    # Add revealed cells (from click-to-reveal in grid)
    for (rv_r, rv_c), rv_letter in revealed_cells.items():
        if 0 <= rv_r < rows and 0 <= rv_c < cols:
            solved_cells.add((rv_r, rv_c))
            # Also inject the letter into full_letters so it appears in patterns
            full_letters[(rv_r, rv_c)] = rv_letter

    # Build enumeration lookup and detect linked clues
    enum_lookup = {}
    linked_clues = set()  # clue keys that are part of a spanning pair
    for c in all_clues:
        enum_lookup[(str(c["clue_number"]), c["direction"])] = c["enumeration"] or ""
        text = (c["clue_text"] or "").strip()
        m = re.match(r"^See (\d+)\s*(Across|Down|across|down)?$", text)
        if m:
            ref_num = m.group(1)
            ref_dir = (m.group(2) or "").lower() or ("across" if ref_num in [str(x["clue_number"]) for x in all_clues if x["direction"] == "across"] else "down")
            linked_clues.add((str(c["clue_number"]), c["direction"]))
            linked_clues.add((ref_num, ref_dir))

    def _insert_breaks(pat, enum_str):
        """Insert dashes at word break positions based on enumeration.

        e.g. pattern "R______E" + enum "(3,5)" -> "R__-____E"
             pattern "F______________" + enum "(7,8)" -> "F______-________"
        """
        if not enum_str:
            return pat
        import re as _re
        nums = _re.findall(r"\d+", enum_str)
        if not nums or sum(int(n) for n in nums) != len(pat):
            return pat
        if len(nums) <= 1:
            return pat
        # Determine separator: hyphen in enum = hyphen, comma = space-like dash
        sep = "-"
        result = []
        pos = 0
        for i, n in enumerate(nums):
            result.append(pat[pos:pos + int(n)])
            pos += int(n)
            if i < len(nums) - 1:
                result.append(sep)
        return "".join(result)

    # For each UNSOLVED clue, trace its cells and build crossing pattern
    crossings = {}
    for r in range(rows):
        for c in range(cols):
            cell = cells[r][c]
            if cell is None or "number" not in cell:
                continue
            num = str(cell["number"])
            is_across = (c + 1 < cols and cells[r][c + 1] is not None and
                         (c == 0 or cells[r][c - 1] is None))
            is_down = (r + 1 < rows and cells[r + 1][c] is not None and
                       (r == 0 or cells[r - 1][c] is None))

            # Across
            if is_across and (num, "across") not in solved_lookup:
                pattern = []
                ci = c
                while ci < cols and cells[r][ci] is not None:
                    if (r, ci) in solved_cells:
                        pattern.append(full_letters.get((r, ci), "_"))
                    else:
                        pattern.append("_")
                    ci += 1
                pat = "".join(pattern)
                if any(ch != "_" for ch in pat):
                    # Don't insert word breaks for linked/spanning clues — JS combines them
                    if (num, "across") not in linked_clues:
                        pat = _insert_breaks(pat, enum_lookup.get((num, "across"), ""))
                    for clue in all_clues:
                        if str(clue["clue_number"]) == num and clue["direction"] == "across":
                            crossings[str(clue["id"])] = pat
                            break

            # Down
            if is_down and (num, "down") not in solved_lookup:
                pattern = []
                ri = r
                while ri < rows and cells[ri][c] is not None:
                    if (ri, c) in solved_cells:
                        pattern.append(full_letters.get((ri, c), "_"))
                    else:
                        pattern.append("_")
                    ri += 1
                pat = "".join(pattern)
                if any(ch != "_" for ch in pat):
                    if (num, "down") not in linked_clues:
                        pat = _insert_breaks(pat, enum_lookup.get((num, "down"), ""))
                    for clue in all_clues:
                        if str(clue["clue_number"]) == num and clue["direction"] == "down":
                            crossings[str(clue["id"])] = pat
                            break

    return Response(json.dumps(crossings), mimetype="application/json")
