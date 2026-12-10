"""WFW read path for the live site (phase 1 of the live-site plumbing, 2026-07-10).

Reads a clue's word-for-word solve DIRECTLY from the wfw_* tables with raw SQL —
deliberately NO core/ imports (the site must not depend on the solver runtime).
Serves ONLY status='pass' parses; anything else returns None and the caller falls
back to the old-system hint data, untouched.

Feeds the 4-step hint ladder (web/models.py hooks):
  step 1 Definition     <- the definition piece(s)
  step 2 Wordplay type  <- wfw_solve.operation; a frozen MANUAL solve stores the
                           useless operation 'manual', so its label is derived from
                           the indicator notes the human assigned in the hand-solver
  step 3 Explanation    <- a ONE-LINE mechanical summary assembled from the pieces
                           ("RAG reversed + LAND -> GARLAND"); the full breakdown
                           overlay is phase 2
  step 4 Answer         <- unchanged (clues.answer)

Per-request memoised in flask.g — the puzzle page probes every clue.
"""

import json
import re
import sqlite3

from flask import g

from web.db import get_db

# Display vocabulary for wfw operations (data copied from the admin renderer's
# _TYPE_LABEL in core/wfw_render.py — keep in sync by hand; no core import).
# Verdicts filed as a CLUE TYPE rather than solved on the grid: no piece places a
# letter, so the author's comment IS the explanation. Keep in step with
# _TYPE_VERDICTS in core/wfw_web.py, which is where one is added.
CLUE_TYPE_OPS = ("reverse_anagram", "double_homophone")


_OP_LABEL = {
    "hidden": "Hidden word",
    "hidden_reversed": "Hidden word (reversed)",
    "dd": "Double definition",
    "double_definition": "Double definition",
    "cd": "Cryptic definition",
    "andlit": "All-in-one (&lit)",
    "charade": "Charade",
    "container": "Container",
    "anagram": "Anagram",
    "reversal": "Reversal",
    "deletion": "Deletion",
    "homophone": "Homophone",
    "acrostic": "Acrostic",
    "alternation": "Alternation",
    "palindrome": "Palindrome",
    "spoonerism": "Spoonerism",
    "reverse_anagram": "Reverse anagram",
    "double_homophone": "Double homophone",
}

# Clue types whose comment IS the explanation. Mirrors core/wfw_render._COMMENT_LED_OPS
# and core/wfw_web._TYPE_VERDICTS — kept by hand, no core import (see the module note).
_COMMENT_LED_OPS = frozenset(("reverse_anagram", "double_homophone"))

# Mechanism words recognised inside compound engine operation names
# (anagram_charade, container_inner_deletion, ...) and inside the indicator notes
# of manual solves ("container indicator", "deletion/tail indicator", ...).
_MECH_WORDS = ("anagram", "hidden", "container", "reversal", "deletion",
               "charade", "homophone", "alternation", "selection",
               "palindrome", "spoonerism", "acrostic", "replacement",
               "cycling", "substitution", "repetition")

# Canonical reading order for a composite clue type — outer operation first,
# inner transforms last. We name EVERY mechanism a clue uses (the full clue-type
# is a differentiator), so the order has to be deterministic. Mirrors
# core/wfw_render._MECH_ORDER — keep in sync by hand.
_MECH_ORDER = ("container", "charade", "anagram", "reversal", "deletion",
               "selection", "hidden", "acrostic", "alternation", "homophone",
               "spoonerism", "palindrome", "cycling", "letter_shift",
               "substitution", "replacement", "repetition")

_UNPLACED = 10 ** 9   # clue position for a piece with no locatable atoms — sorts last


def _clue_pos(atom_ids_json):
    """The piece's position in the clue's READING order: the smallest clue
    character-index across its atom_ids. atom_ids look like 'clue_char_0015',
    so the numeric suffix is the character offset. Every explanation is ordered
    by this so it reads left-to-right like the clue; the colour coding (clue
    words + answer tiles) carries which piece lands where in the answer."""
    try:
        ids = json.loads(atom_ids_json or "[]")
    except (ValueError, TypeError):
        return _UNPLACED
    nums = [int(m.group(1)) for a in ids
            for m in [re.search(r"(\d+)", a or "")] if m]
    return min(nums) if nums else _UNPLACED


def _piece_columns(db):
    """The columns wfw_piece actually has here, memoised per request.

    The site must keep serving against a database deployed BEFORE a column was
    added: naming `transform` in the SELECT would raise OperationalError, which
    _load turns into "no wfw parse" — silently dropping the word-for-word solve
    off every clue page until the DB caught up. So ask first, and simply do
    without the record on an older copy (the piece then reads as it did before)."""
    cols = getattr(g, "_wfw_piece_cols", None)
    if cols is None:
        try:
            cols = {r[1] for r in db.execute("PRAGMA table_info(wfw_piece)")}
        except sqlite3.OperationalError:
            cols = set()
        g._wfw_piece_cols = cols
    return cols


def _load(clue_id, allow_pending=False):
    """The clue's wfw parse as a plain dict, or None (no row / not a pass /
    tables absent). Memoised per request.

    `allow_pending` ALSO returns a prefill reading awaiting the user's review. It
    defaults to False and every serving caller leaves it that way, because a
    pending reading must never reach a page. The one caller that passes True is
    the overnight prose drafter: the user accepts the vast majority of prefills
    unchanged, so drafting from the pending reading means the prose is already
    waiting beside it at 05:00 instead of a day late. Measured 2026-09-24 on
    telegraph 31353 — prefill filed 15 readings and all 15 are the clues the user
    then committed, the identical set.

    The cache is keyed on the flag as well as the clue, so a pending read can
    never be served out of the cache to a caller that asked for a pass.
    """
    cache = getattr(g, "_wfw_cache", None)
    if cache is None:
        cache = g._wfw_cache = {}
    ckey = (clue_id, allow_pending)
    if ckey in cache:
        return cache[ckey]
    parse = None
    try:
        db = get_db()
        row = db.execute(
            "SELECT operation, solved_by, status, answer_text "
            "FROM wfw_solve WHERE clue_id = ?", (clue_id,)).fetchone()
        _ok = ("pass", "pending") if allow_pending else ("pass",)
        if row is not None and row["status"] in _ok:
            _xf = ", transform" if "transform" in _piece_columns(db) else ""
            pieces = db.execute(
                "SELECT role, ord, text, value, mechanism, note, atom_ids" + _xf +
                " FROM wfw_piece WHERE clue_id = ? ORDER BY ord",
                (clue_id,)).fetchall()
            # clue_atom_id = WHICH clue character produced this answer letter (the §5.5
            # per-letter provenance). Needed so a letter-selection piece can light the
            # letter the solve RECORDED instead of one re-guessed here. Unlike
            # wfw_piece.transform it needs no column guard: wfw_link has carried it since
            # the table was created (core/store.py SCHEMA), so every deployed DB has it.
            links = db.execute(
                "SELECT answer_pos, source_index, clue_atom_id, transform FROM wfw_link "
                "WHERE clue_id = ? ORDER BY answer_pos", (clue_id,)).fetchall()
            # The reviewer's comment. A REVERSE ANAGRAM has no chain of pieces to
            # summarise — the answer read as wordplay produces a phrase in the clue —
            # so the comment IS its explanation and the overlay must have it. Read for
            # every parse (one small keyed lookup) so the summary can use it directly.
            try:
                _note = db.execute("SELECT note FROM wfw_notes WHERE clue_id = ?",
                                   (clue_id,)).fetchone()
            except sqlite3.OperationalError:
                _note = None          # no notes table here: a parse must still load
            parse = {
                "operation": row["operation"] or "",
                "solved_by": row["solved_by"] or "",
                "answer_text": row["answer_text"] or "",
                "comment": ((_note["note"] or "").strip() if _note else ""),
                "definitions": [p for p in map(dict, pieces)
                                if p["role"] == "definition"],
                "sources": sorted(
                    ({**p, "clue_pos": _clue_pos(p.get("atom_ids"))}
                     for p in map(dict, pieces) if p["role"] == "source"),
                    key=lambda p: p["ord"]),
                "indicators": [p for p in map(dict, pieces)
                               if p["role"] == "indicator"],
                # A word that NAMES a letter which moves ("tense" -> T, traded by
                # "exchanges"). It places no tiles, so it is not a source — but it IS
                # part of the explanation and must not vanish from the reader's page.
                "shifted": [p for p in map(dict, pieces)
                            if p["role"] == "shifted"],
                # Letters TAKEN OUT on the way to the answer ("without AI" ->
                # deleted letters: AI). They place no tiles, so they are not
                # sources, and nothing here read them until the prose drafter
                # needed them: shown FALSE + an anagram of MALARIA for a 10-letter
                # answer, a reader can only conclude the arithmetic is wrong and
                # refuse to explain it, which is exactly what happened on
                # 2026-09-24. Additive — every existing consumer ignores this key.
                "deletions": [p for p in map(dict, pieces)
                              if p["role"] == "deletion"],
                "links": [dict(l) for l in links],
            }
    except sqlite3.OperationalError:
        parse = None            # wfw tables absent in this DB — old behaviour
    cache[ckey] = parse
    return parse


def has_wfw_pass(clue_id):
    """True when this clue has a human-checked / engine-verified WFW pass to serve."""
    return _load(clue_id) is not None


def wfw_hint(clue_id, step_type):
    """Hint content for 'definition' | 'wordplay_type' | 'explanation', or None."""
    parse = _load(clue_id)
    if parse is None:
        return None
    if step_type == "definition":
        return _definition(parse)
    if step_type == "wordplay_type":
        return _wordplay_label(parse)
    if step_type == "explanation":
        return _summary(parse)
    return None


# ---------------------------------------------------------------------------
# step 1 — definition
# ---------------------------------------------------------------------------

def _n_def_halves(parse):
    """How many definition halves a DD record carries: 2, or 3 for a triple definition."""
    d = _definition(parse)
    return len(d.split(" / ")) if d else 0


def _definition(parse):
    texts = [d["text"] for d in parse["definitions"] if (d["text"] or "").strip()]
    # A double definition may store the second definition as a source piece.
    texts += [s["text"] for s in parse["sources"]
              if s["mechanism"] == "definition" and (s["text"] or "").strip()
              and s["text"] not in texts]
    return " / ".join(texts) or None


# ---------------------------------------------------------------------------
# step 2 — wordplay-type label
# ---------------------------------------------------------------------------

# Ops whose curated label is authoritative and must NOT be enriched from
# notes/pieces: they either have no enumerable wordplay (double def / cryptic
# def / continuation) or the enrichment would drop a defining designation
# (&lit; a hidden word is never a charade). Mirrors core/wfw_render._ATOMIC_OPS.
_ATOMIC_OPS = frozenset((
    "dd", "double_definition", "cd", "andlit", "continuation",
    "hidden", "hidden_reversed", "reverse_anagram", "double_homophone"))


def _note_mech(note):
    """The single mechanism an indicator note denotes, or None to skip. Handles the
    note-vocabulary variants that don't spell the mechanism verbatim: insertion is
    container from the other end; 'first-letter indicator' / 'last-letter indicator'
    are selections; 'deleted letters' is deletion. 'positional' / 'definition by
    example' / 'surface' notes are glue or markers, not clue-type mechanisms.
    Mirrors core/wfw_render._note_mech."""
    n = (note or "").lower()
    if (not n or "definition by example" in n or "positional" in n
            or "surface" in n or n == "wordplay indicator"):
        return None
    if "insertion" in n or "container" in n:
        return "container"
    if ("selection" in n or "first-letter" in n or "last-letter" in n
            or "middle-letter" in n or "outer-letter" in n):
        return "selection"
    if "acrostic" in n:
        return "acrostic"
    if "letter_shift" in n:
        return "letter_shift"
    if "deletion" in n or "deleted" in n:
        return "deletion"
    for w in _MECH_WORDS:
        if w in n:
            return w
    return None


def _note_mechs(indicators):
    """The mechanism set named by a solve's indicator notes, plus the count of
    container/insertion joins. Charade is NOT included here — it carries no
    indicator; the caller adds it from the join count."""
    found = set()
    container_joins = 0
    for ind in indicators:
        m = _note_mech(ind["note"])
        if m is None:
            continue
        found.add(m)
        if m == "container":
            container_joins += 1
    return found, container_joins


# Ops whose extra sources are NOT charade pieces, so a charade must NOT be inferred
# when one is present (a false mechanism is worse than an incomplete one):
#  - gather ops assemble several source WORDS into one gestalt (anagram of a phrase,
#    acrostic of consecutive words, alternate letters of a run, a spoonerism of a
#    two-word phrase);
#  - substitution / replacement swap one source's letters into another, they don't
#    sit side by side.
# HOMOPHONE is NOT here (user-reported 2026-08-20, EYEBALLING guardian 30090 11a =
# EYE ["vote in favour", sounds like AYE] + BALLING ["outcry", sounds like BAWLING]).
# A homophone piece is a WHOLE PIECE that sounds like something else, so two of them —
# or one beside a synonym — sit side by side exactly as charade parts do; suppressing
# the charade labelled the clue "Homophone" and a reader taking the clue-type hint was
# misled about how the answer is built. Each sound belongs to ONE source (its own
# 'sounds like' transform), so the join count cannot invent a charade out of one sound:
# measured over all 6,590 stored solves, 37 labels gain the charade and every one has
# genuinely separate pieces. Mirrors core/wfw_render._CHARADE_SUPPRESS.
# ANAGRAM IS NOT HERE EITHER (user-reported 2026-08-25, POTATO BLIGHT telegraph 31323
# 14a = TOPBOAT anagrammed by "at sea" + dawn=LIGHT, which read "Anagram"). Same fault as
# the homophone one above and the same reasoning: a multi-word anagram's fodder is stored
# as ONE source ("top boat" -> TOPBOAT), so it contributes ONE placed piece and cannot
# inflate the join count. The gestalt argument above is about several clue WORDS, not
# several PIECES, and the two were conflated. Measured over all 5,298 stored passes: 577
# labels gain the charade and EVERY ONE has 2+ placed sources — zero false charades.
# SPOONERISM IS NOT HERE EITHER (user rule 2026-09-12: a spoonerism may be ONE piece of a
# charade, FIFTY PERCENT = Spooner's TIFF FEE -> FIFTY + PER + CENT). One source, one
# placed piece, like a homophone. Measured 2026-09-12 over all 24 stored spoonerism
# passes: every one has exactly 1 placed source — zero labels change.
# Still suppressed and NOT measured: acrostic, alternation, hidden,
# palindrome, cycling, substitution, replacement. Measure before removing any of them.
_CHARADE_SUPPRESS = frozenset((
    "acrostic", "alternation",
    "hidden", "palindrome", "cycling", "substitution", "replacement"))


def _has_charade(placed_pieces, container_joins, mechs):
    """Charade (side-by-side concatenation) carries no indicator, so we infer it by
    counting joins: PLACED pieces (sources that actually contribute answer letters —
    a deleted/removed source places nothing) need placed-1 binary joins, and each
    container nesting is one join, so any leftover join is a charade. Suppressed when
    a _CHARADE_SUPPRESS op is present (that op accounts for the extra sources)."""
    if mechs & _CHARADE_SUPPRESS:
        return False
    return placed_pieces - 1 > container_joins


def _order_mechs(found):
    """Canonical outer→inner ordering of a mechanism set into 'Container + charade
    + selection'. Mirrors core/wfw_render._order_mechs."""
    ordered = [m for m in _MECH_ORDER if m in found]
    ordered += [m for m in found if m not in _MECH_ORDER]  # any stray note word
    return (" + ".join(ordered)).replace("_", " ").capitalize()


def _homophone_sound(parse, source):
    """The word actually PRONOUNCED as the answer — "EARN" for net -> ERNE — or None.

    `core/homophone_engine._build` writes it onto every link of the piece as
    'sounds like "EARN"', so the middle of the chain has always been recorded.
    None means there is no middle to name: a DIRECT homophone, where the clue word
    itself is what is pronounced, or a legacy row with nothing stored.
    Mirrors core/wfw_render._homophone_sound.
    """
    tr = next((l["transform"] for l in parse["links"]
               if l["source_index"] == source["ord"]
               and l["transform"] and '"' in l["transform"]), None)
    snd = tr.split('"')[1] if tr else None
    return snd if snd and snd.lower() != (source["text"] or "").lower() else None


def _wordplay_label(parse):
    op = parse["operation"]
    if op == "manual":
        return _manual_label(parse)
    if op in ("dd", "double_definition") and _n_def_halves(parse) == 3:
        return "Triple definition"   # mirrors core/wfw_render._engine_type_label
    if op in _ATOMIC_OPS:
        return _OP_LABEL.get(op) or op.replace("_", " ").capitalize()
    # Engine solves carry the same rich indicator notes as manual solves, and the
    # notes are richer than the op name (op='container' can hide an inner acrostic
    # + a charade). Read the mechanisms from notes+pieces and, if that reveals MORE
    # than the op name already names, build the full clue-type; otherwise keep the
    # curated op-name label (nicer phrasing for single-mechanism clues).
    op_mechs = set(w for w in op.split("_") if w in _MECH_WORDS)
    if "insertion" in op_mechs:
        op_mechs.discard("insertion"); op_mechs.add("container")
    placed = len({l["source_index"] for l in parse["links"]})
    found, container_joins = _note_mechs(parse["indicators"])
    if "container" in op_mechs:
        container_joins = max(container_joins, 1)   # op name declares the nesting
    allm = op_mechs | found
    if _has_charade(placed, container_joins, allm):
        allm.add("charade")
    # A composite (2+ mechanisms) always renders in canonical order; a single
    # mechanism that discovered something new does too. Only a single-mechanism op
    # with nothing new keeps its curated (nicer) label. This keeps the badge and
    # hint identical regardless of which curated compound entries each map happens
    # to carry.
    if allm and (len(allm) >= 2 or allm != op_mechs):
        return _order_mechs(allm)
    if op in _OP_LABEL:
        return _OP_LABEL[op]
    # Compound engine name with no curated label: keep the mechanism words.
    if op_mechs:
        return _order_mechs(op_mechs)
    return op.replace("_", " ").capitalize() if op else None


def _is_word_division(value, answer_text):
    """Word division: ONE clue word supplies a SPACED value that closes up into the
    answer (installed -> PUT IN -> PUTIN). NOT a charade — a charade clues each half
    separately (LEG "joint of lamb" + IT "just the thing") — and NOT a multiword answer
    stored solid (TRIPLESEC, FAMILYTREE): the enumeration is what separates it from the
    latter, so the answer must be a single word. Mirrors core/wfw_render._is_word_division."""
    return len((value or "").split()) > 1 and len((answer_text or "").split()) == 1


def _manual_label(parse):
    """Derive the clue type of a frozen manual solve, naming EVERY mechanism it
    uses — the same information the solver's badge would carry had an engine
    solved it. Mirrors core/wfw_render._manual_type_label."""
    srcs = [s for s in parse["sources"] if s["mechanism"] != "definition"]
    n = len(srcs)
    placed = len({l["source_index"] for l in parse["links"]})
    found, container_joins = _note_mechs(parse["indicators"])
    if _has_charade(placed, container_joins, found):
        found.add("charade")
    if found:
        return _order_mechs(found)
    if n >= 2:
        return "Charade"
    if n == 1:
        if _is_word_division(srcs[0].get("value"), parse["answer_text"]):
            return "Word division"
        m = parse["sources"][0]["mechanism"]
        return {"synonym": "Synonym", "abbreviation": "Abbreviation",
                "hidden": "Hidden word"}.get(m, "Word building")
    return "Word building"


# ---------------------------------------------------------------------------
# step 3 — one-line mechanical summary
# ---------------------------------------------------------------------------

# A letter-shift re-orders letters WITHIN a piece rather than contributing its own
# letters, so it never surfaces as a segment in the assembly line — its direction has to
# be named separately or the one-liner reads as a plain charade. Label-only (no solving
# duty); mirrors core/wfw_render's letter-shift detail.
_LETTER_SHIFT_DETAIL = {
    "last_front": "move last letter to front",
    "first_end": "move first letter to end",
    "move_left": "move letter left",
    "move_right": "move letter right",
    "named": "the named letters change places",
    "cycle": "cycle a block of letters end to end",
}


def _letter_shift_note(indicators):
    """The readable direction of a letter-shift indicator, or None if the clue has none."""
    for ind in indicators:
        n = (ind["note"] or "").lower()
        if (n.startswith("letter_shift") or n.startswith("letter-shift")
                or n.startswith("letter shift")):
            sub = n.split("/", 1)[1].replace("indicator", "").strip() if "/" in n else ""
            return _LETTER_SHIFT_DETAIL.get(sub, sub or "letter shift")
    return None


def _summary(parse):
    op = parse["operation"]
    answer = parse["answer_text"].upper()
    if op in _COMMENT_LED_OPS:
        # A CLUE TYPE with no piece assembly to print — a reverse anagram (the answer,
        # read as wordplay, produces a phrase in the clue) or a double homophone (two
        # sound-alike routes to the same answer, so each claims every letter and the grid
        # cannot hold both). The reviewer's comment IS the explanation, shown as written,
        # with no banner: the clue is sound and the clue-type label already names it.
        # User decision 2026-08-20.
        return parse.get("comment") or None
    if op == "cd":
        return "Cryptic definition — the whole clue is a playful definition of %s." % answer
    if op in ("dd", "double_definition"):
        d = _definition(parse)
        kind = "Triple" if _n_def_halves(parse) == 3 else "Double"
        if d:
            q = ['"%s"' % t for t in d.split(" / ")]
            joined = (", ".join(q[:-1]) + " and " + q[-1]) if len(q) > 1 else q[0]
            return "%s definition — %s each define %s." % (kind, joined, answer)
        return "%s definition — %s meanings of %s." % (
            kind, "three" if kind == "Triple" else "two", answer)

    if op == "homophone" and parse["sources"]:
        # Mirror the WFW page's own homophone line, word for word
        # (`core/wfw_render._render_homophone`).
        # The generic segment path cannot express this one: a homophone piece's
        # VALUE IS the answer, so joining pieces and then arrowing to the answer
        # said the same thing twice — "tracks→ROOTS → ROOTS" (clue 10086246,
        # reported 2026-08-20).
        # NAME THE MIDDLE. This line used to print only the ends — '"net" sounds
        # like → ERNE' — which is false: net does not sound like erne, EARN does.
        # The middle has always been recorded (every link of the piece carries
        # 'sounds like "EARN"') and the piece's ROW has always shown it; only this
        # one-liner dropped it. That matters more than it looks, because this
        # string is what the hint overlay shows and what the prose drafter is
        # handed as fact — fed the short form, a model writes "'net', said aloud,
        # gives the answer" and means it.
        snd = _homophone_sound(parse, parse["sources"][0])
        if snd:
            return '"%s" means %s, which sounds like → %s' % (
                parse["sources"][0]["text"], snd.upper(), answer)
        return '"%s" sounds like → %s' % (parse["sources"][0]["text"], answer)

    named = _named_shift_summary(parse)   # exchange ACROSS the join, not within a piece
    if named:
        return named
    segments = _segments(parse)
    if not segments:
        return None
    # order pieces by clue reading position (not answer-assembly order)
    segments = sorted(segments, key=lambda ps: ps[0])
    line = " + ".join(seg for _, seg in segments) + " → " + answer
    ls = _letter_shift_note(parse["indicators"])
    if ls:
        line += " (%s)" % ls
    if op == "andlit":
        line += " (and the whole clue defines it — &lit)"
    return line


def _named_shift_proof(parse):
    """(values-in-clue-order, joined, answer, letterA, letterB) when a NAMED letter
    shift accounts for the whole assembly, else None. Mirrors
    core/wfw_render._named_shift_proof — house rule: no core import, keep in step.

    The shift crosses the pieces (the T from "met", the R from "Curio"), so it is
    proved on the JOIN, not on any one piece: join the values in clue order,
    exchange the two named letters, and the result must be the answer exactly."""
    if not any("/named" in (i["note"] or "").lower()
               and (i["note"] or "").lower().startswith(
                   ("letter_shift", "letter-shift", "letter shift"))
               for i in parse["indicators"]):
        return None
    named = sorted(parse.get("shifted") or [], key=lambda p: _clue_pos(p["atom_ids"]))
    letters = []
    for p in named:
        note = p["note"] or ""
        v = note.split(":", 1)[1].strip().upper() if ":" in note else ""
        if len(v) == 1:
            letters.append(v)
    if len(letters) != 2:
        return None
    vals = [(s["value"] or "").upper()
            for s in sorted(parse["sources"], key=lambda s: s.get("clue_pos", _UNPLACED))]
    if not all(vals):
        return None
    joined = "".join(c for v in vals for c in v if c.isalpha())
    answer = "".join(c for c in parse["answer_text"].upper() if c.isalpha())
    if sorted(joined) != sorted(answer):
        return None
    a, b = letters
    i, j = joined.find(a), joined.find(b)
    if i < 0 or j < 0:
        return None
    sw = list(joined)
    sw[i], sw[j] = sw[j], sw[i]
    if "".join(sw) != answer:
        return None
    return vals, joined, answer, a, b


def _named_shift_summary(parse):
    """The one-line summary for a proven named shift, or None."""
    proof = _named_shift_proof(parse)
    if proof is None:
        return None
    vals, joined, answer, a, b = proof
    return "%s → %s with %s and %s exchanged → %s" % (
        " + ".join(vals), joined, a, b, answer)


def _segments(parse):
    """(clue_pos, descriptor) per contiguous letters-run of the answer, merged so
    a simple linear assembly reads piece by piece and a single split source reads
    'OUTER around INNER'. The caller orders by clue_pos so the line reads in the
    clue's own word order; colour coding (clue words + answer tiles) shows where
    each piece lands in the answer."""
    letters = "".join(c for c in parse["answer_text"].upper() if c.isalpha())
    srcs = {s["ord"]: s for s in parse["sources"]}
    _found, _ = _note_mechs(parse["indicators"])
    has_ana, has_rev = "anagram" in _found, "reversal" in _found

    def cpos(si):
        s = srcs.get(si)
        return s.get("clue_pos", _UNPLACED) if s else _UNPLACED

    # contiguous runs of answer positions by source_index, in answer order
    runs = []           # [si, placed_letters, transforms]
    for l in parse["links"]:
        si, pos, tr = l["source_index"], l["answer_pos"], l["transform"]
        ch = letters[pos - 1] if 0 < pos <= len(letters) else ""
        if runs and runs[-1][0] == si:
            runs[-1][1] += ch
            if tr and tr not in runs[-1][2]:
                runs[-1][2].append(tr)
        else:
            runs.append([si, ch, [tr] if tr else []])

    # group consecutive anagram-fodder runs into one "anagram of ..." segment
    merged, i = [], 0
    while i < len(runs):
        si, placed, trs = runs[i]
        s = srcs.get(si)
        is_ana = (s is not None and (s["mechanism"] == "anagram_fodder"
                                     or "anagram_of" in trs))
        if is_ana:
            group_sis, all_placed = set(), ""
            while i < len(runs):
                s2 = srcs.get(runs[i][0])
                if s2 is None or not (s2["mechanism"] == "anagram_fodder"
                                      or "anagram_of" in runs[i][2]):
                    break
                group_sis.add(runs[i][0])
                all_placed += runs[i][1]
                i += 1
            # fodder texts in CLUE order (source ord), not answer-letter order,
            # each naming the letters its word lost before the anagram (_fodder_text)
            # sorted by clue position: an /hs grid files pieces in the order they were
            # assigned, so source ord alone read GESTALT THERAPY's fodder as "A ... T"
            texts = [_fodder_text(srcs[si])
                     for si in sorted(group_sis, key=lambda k: (cpos(k), k))
                     if srcs[si]["text"]]
            gpos = min((cpos(si) for si in group_sis), default=_UNPLACED)
            merged.append(("ana", texts, all_placed, gpos))
        else:
            merged.append(("src", si, placed, trs))
            i += 1

    # ALL letters each source places across the answer (a split container source
    # places two runs) — the honest basis for the deletion/reversal comparison,
    # so a split source is never misread as a deletion.
    placed_all = {}
    for si, placed, _ in runs:
        placed_all[si] = placed_all.get(si, "") + placed

    # A source split into two runs with exactly ONE segment between them reads as a
    # container: OUTER around INNER.
    #
    # ANYWHERE IN THE ASSEMBLY (2026-09-10). This used to require the container to be
    # the WHOLE clue (len(merged) == 3). With any other piece present — BENJAMIN SPOCK
    # is BEN + SOCK-around-P — the merge was skipped, and the outer's second run fell
    # through to the "split source seen again" branch below, which prints its bare
    # letters. The line then read "...→JAM IN SOCK + OCK", listing a fragment as though
    # it were a piece of its own. 1,014 stored clues rendered that way.
    i = 0
    while i + 2 < len(merged):
        a, mid, b = merged[i], merged[i + 1], merged[i + 2]
        if not (a[0] == "src" and b[0] == "src" and a[1] == b[1]):
            i += 1
            continue
        outer = _describe(srcs.get(a[1]), placed_all[a[1]], a[3], has_ana, has_rev)
        if mid[0] == "ana":
            inner = "anagram of " + " ".join(mid[1])
            inner_pos = mid[3]
        else:
            inner = _describe(srcs.get(mid[1]), placed_all.get(mid[1], mid[2]),
                              mid[3], has_ana, has_rev)
            inner_pos = cpos(mid[1])
        if not (outer and inner):
            return None
        merged[i:i + 3] = [("cont", outer + " around " + inner,
                            min(cpos(a[1]), inner_pos))]
        i += 1

    out, described, ana_done = [], set(), set()
    for m in merged:
        if m[0] == "cont":          # already read as "OUTER around INNER" above
            out.append((m[2], m[1]))
            continue
        if m[0] == "ana":
            sis = frozenset(t for t in m[1])
            if sis and sis <= ana_done:   # split anagram group seen again: letters
                out.append((m[3], m[2]))
                continue
            ana_done |= sis
            out.append((m[3], "anagram of " + " ".join(m[1])))
            continue
        si, placed, trs = m[1], m[2], m[3]
        s = srcs.get(si)
        if si in described:     # a split source seen again: just its letters
            out.append((cpos(si), placed))
            continue
        described.add(si)
        d = _describe(s, placed_all.get(si, placed), trs, has_ana, has_rev)
        if d is None:
            return None
        out.append((cpos(si), d))
    return out


# Letter-selection mechanisms that can sit inside an anagram's fodder: the /hs selection
# piece, and the engines' (anagram_insert_letter_engine records first_letter /
# last_letter / alternation).
_SEL_IN_ANAGRAM = {"selection", "first_letter", "last_letter", "alternation"}


def _fodder_text(s):
    """One fodder word for the summary line: '"rule" less E' when its VALUE is the word
    MINUS letters (the cut a curtailing indicator makes BEFORE the anagram), otherwise
    just '"rule"'.

    Without it the line printed the CLUE WORDS and claimed they anagram to the answer:
    Times 29654 17d read 'anagram of "case" "rule" → SECULAR', which is eight letters
    making seven, and nothing on either surface mentioned the dropped E (user,
    2026-09-22). Letters the value has and the word has not are a substitution, not a
    cut, and are not named here. Mirrors core/wfw_render._fodder_cut_note — house rule:
    no core import, keep the two in step."""
    import unicodedata
    from collections import Counter

    def fold(t):
        return "".join(c for c in unicodedata.normalize("NFD", (t or "").upper())
                       if "A" <= c <= "Z")
    text = s["text"]
    w, v = fold(text), fold(s.get("value"))
    # A SELECTED letter inside the anagram is not the word cut down — it is the letter(s)
    # a selection took: "nose" gives N, it does not lose EOS. Read as a cut, the line said
    # 'anagram of "peer" "I" "sent" "nose" less EOS → SERPENTINE' (16 served passes,
    # 2026-10-09), and the /hs "shuffled into the anagram" selection (Times 29669 5d
    # GESTALT THERAPY) would have read '"this" less HIS'. Name the letter and its word.
    if v and s.get("mechanism") in _SEL_IN_ANAGRAM:
        return '%s (from "%s")' % (v, text)
    # Fodder valued as ONE letter of a longer word is not the word cut down: "this" = T
    # (GESTALT THERAPY, a first letter), "Son" = S (an abbreviation). It read "less HIS" /
    # "less NO". Name the letter and its word, claim nothing about how. Mirrors
    # core/wfw_render._fodder_cut_note.
    if len(v) == 1 < len(w):
        return '%s (from "%s")' % (v, text)
    if w and v:
        lost = Counter(w) - Counter(v)
        if lost and not (Counter(v) - Counter(w)):
            return '"%s" less %s' % (text, "".join(sorted(lost.elements())))
    return '"%s"' % text


def _anagram_desc(value, placed, has_ana, has_rev):
    """'anagram [less X]' when the clue names an anagram indicator and `placed` (the piece's
    answer letters, in answer order) is a RE-ORDERING of `value` — a sub-multiset of it whose
    order is not preserved. Lets a source roled selection/synonym still read as anagram fodder
    so the hint line agrees with the card. Mirrors core/wfw_render._anagram_note. An in-order
    survivor is a plain deletion (shown as 'less X' below); a real reversal keeps priority."""
    if not has_ana or not value or not placed or placed == value:
        return None
    from collections import Counter
    if Counter(placed) - Counter(value):                 # placed uses letters value lacks
        return None
    it = iter(value)
    if all(ch in it for ch in placed):                   # in-order survivor => a deletion
        return None
    if has_rev and len(value) > 1 and placed == value[::-1]:
        return None                                      # a real reversal keeps priority
    removed = "".join(sorted((Counter(value) - Counter(placed)).elements()))
    return "anagram less %s" % removed if removed else "anagram"


# Mechanisms that ACCOUNT FOR THEIR OWN LETTERS, so a difference between the value and
# the letters placed is the mechanism doing its job, not something unexplained: an
# anagram re-orders, a spoonerism and a homophone are sound (no per-letter provenance),
# a hidden run can sit reversed inside its host, a selection takes what its rule takes.
_SELF_EXPLAINING = frozenset((
    "anagram_fodder", "spoonerism", "homophone", "hidden", "hidden_reversed",
    "selection", "first_letter", "last_letter", "outer", "alternate", "acrostic"))


def _describe(s, placed, transforms, has_ana=False, has_rev=False):
    """One piece as 'text→VALUE [anagram|reversed] [less X]' — mechanical, no prose."""
    if s is None:
        return None
    text = (s["text"] or "").strip()
    value = (s["value"] or "").strip().upper()
    mech = s["mechanism"] or ""
    reversed_ = "reversed" in (transforms or [])

    if mech == "hidden":
        return "hidden in \"%s\"" % text
    if mech == "repetition":
        # A REPEAT places a COPY of letters another piece already put on the board. The
        # generic "text→VALUE" shape would print 'Twice→DO', asserting that "Twice" MEANS
        # DO. It does not — it says do it again. Say what actually happened instead.
        # Mirrors core/wfw_render._source_row's repetition row.
        return ('"%s" repeats %s' % (text, value or placed)) if text \
            else "%s repeated" % (value or placed)
    if mech == "replacement_letter":
        # The words that ASK for the new letter, when there are any: "with new
        # leader" -> T. Printing the bare letter dropped them from the
        # explanation and then called them unclued, which is the opposite of
        # true — the card has always shown text → value here
        # (`core/wfw_render._source_row`). "Unclued" is kept for the real case:
        # a letter the puzzle supplies with no words of its own.
        # (clue 10077940 TIGER, found by the overlay contract test 2026-08-20.)
        if text:
            return "%s→%s" % (text, value or placed)
        return "%s (new letter, unclued)" % (value or placed)
    if mech == "definition":
        return "\"%s\"" % text

    if not value:
        value = placed
    # LETTERS FOR COMPARING, THE VALUE AS WRITTEN FOR SHOWING (2026-09-10).
    # A multi-word value carries spaces — 'JAM IN SOCK', 'NO VAT', 'CAREERS OFF' —
    # and only its LETTERS land on the board. Comparing the raw string against the
    # placed letters made every space look like a deleted character, so 64 live clue
    # pages read "without tax→NO VAT less  ", claiming a deletion that never happened.
    # The spaces are punctuation, not letters; they belong in the display and nowhere
    # else. `value` stays as written for `base`; `vcmp` is what the letter tests see.
    vcmp = "".join(c for c in value if c.isalpha())
    # THE RECORD FIRST (2026-08-17): when the piece stores what happened to its value,
    # say that — no letter-guessing at all. Checked against the letters it claims to
    # place, so a record that disagrees with the tiles is ignored rather than shown.
    xf = _xf_load(s.get("transform"))
    if xf and _xf_apply(value, xf) == _xf_letters(placed):
        base = ("%s→%s" % (text, value)) if text and value != text.upper() \
            else (value or text)
        return "%s %s" % (base, _xf_words(value, xf))
    # an anagram indicator governs a re-ordered piece: show 'anagram' (not the reversal/
    # deletion the letters would otherwise be read as), matching the card.
    ana = _anagram_desc(vcmp, placed, has_ana, has_rev)
    if ana:
        base = ("%s→%s" % (text, value)) if text and value != text.upper() else (value or text)
        return "%s %s" % (base, ana)
    # A manual solve stores no transform — but a piece whose placed letters are
    # exactly its value reversed IS a reversal, knowable from the letters alone.
    if (not reversed_ and len(vcmp) > 1 and placed
            and placed == vcmp[::-1] and placed != vcmp):
        reversed_ = True
    # Reversal COMBINED with a deletion: the placed letters are NOT a forward
    # sub-selection of the value, but the REVERSED placed letters ARE (value
    # reversed then trimmed — e.g. LEMON reversed, less N -> OMEL). Without this
    # the summary detects neither the reversal nor the deletion and silently maps
    # the 5-letter value onto 4 tiles, dropping the removed letter. (clue 10081158
    # OMELETTE: fruit=LEMON reversed less N.)
    if (not reversed_ and len(vcmp) > 1 and placed and placed != vcmp
            and _removed(vcmp, placed) is None
            and _removed(vcmp, placed[::-1]) is not None):
        reversed_ = True
    base = ("%s→%s" % (text, value)) if text and value != text.upper() \
        else (value or text)
    if reversed_:
        base += " reversed"
    # deletion shown honestly: the placed letters are the value minus something
    cmp_placed = placed[::-1] if reversed_ else placed
    if vcmp and cmp_placed and cmp_placed != vcmp:
        missing = _removed(vcmp, cmp_placed)
        if missing:
            base += " less %s" % missing
        elif mech not in _SELF_EXPLAINING:
            # Nothing recorded, and no single change explains the letters. Say so:
            # printing the bare value asserts it landed as written, which is how the
            # card came to spell LEMONETTE. (Mirrors the card's "not accounted for".)
            # NOT for a piece whose MECHANISM already says what happened to its
            # letters — an anagram's letters are re-ordered BY DEFINITION, a
            # spoonerism and a homophone are sound, a hidden run may be reversed, a
            # selection takes what its rule takes. Labelling those called 1,100
            # perfectly good rows unaccounted for (user-reported 2026-08-18).
            base += " (not accounted for)"
    return base


def _xf_letters(text):
    return "".join(c for c in (text or "").upper() if c.isalpha())


def _xf_load(stored):
    """A piece's RECORDED transform (core/piece_transform JSON) as a dict, or {}.
    Mirrors core/piece_transform.loads — house rule: no core import here, keep in
    sync by hand."""
    if not stored:
        return {}
    try:
        t = json.loads(stored)
    except (ValueError, TypeError):
        return {}
    if not isinstance(t, dict):
        return {}
    cuts = []
    for c in (t.get("cuts") or ()):
        if not isinstance(c, dict):
            continue
        run = _xf_letters(c.get("letters"))
        try:
            at = int(c.get("at"))
        except (TypeError, ValueError):
            continue
        if run:
            cuts.append({"letters": run, "at": at})
    shift = t.get("shift") if t.get("shift") in ("last_front", "first_end") else None
    sw = t.get("swap")                        # two letters exchanged, by position
    if isinstance(sw, dict):
        try:
            _i, _j = int(sw.get("i")), int(sw.get("j"))
        except (TypeError, ValueError):
            sw = None
        else:
            sw = None if (_i < 0 or _j < 0 or _i == _j) else {"i": min(_i, _j),
                                                              "j": max(_i, _j)}
    else:
        sw = None
    mv = t.get("move")                        # ONE letter lifted out and re-inserted
    if isinstance(mv, dict):
        try:
            _f, _t = int(mv.get("from")), int(mv.get("to"))
        except (TypeError, ValueError):
            mv = None
        else:
            mv = None if (_f < 0 or _t < 0 or _f == _t) else {"from": _f, "to": _t}
    else:
        mv = None
    rot = t.get("rot")                        # a BLOCK of leading letters cycled to the end
    try:
        rot = None if isinstance(rot, bool) or rot is None or int(rot) < 1 else int(rot)
    except (TypeError, ValueError):
        rot = None
    if not cuts and not t.get("rev") and not shift and not sw and not mv and not rot:
        return {}
    out = {"cuts": cuts, "rev": bool(t.get("rev")), "shift": shift, "swap": sw,
           "move": mv}
    if rot:
        out["rot"] = rot
    return out


def _xf_apply(value, t):
    """The letters `value` places after its recorded transform, or None. Mirrors
    core/piece_transform.apply — a cut is lifted from exactly where the record says."""
    v = _xf_letters(value)
    if not v:
        return None
    if not t:
        return v
    for c in t.get("cuts") or ():
        run, at = c.get("letters") or "", c.get("at")
        if not isinstance(at, int) or at < 0 or v[at:at + len(run)] != run:
            return None
        v = v[:at] + v[at + len(run):]
    if not v:
        return None
    sw = t.get("swap")
    if sw:
        i, j = sw.get("i"), sw.get("j")
        if not isinstance(i, int) or not isinstance(j, int):
            return None
        if i >= len(v) or j >= len(v):
            return None
        b = list(v)
        b[i], b[j] = b[j], b[i]
        v = "".join(b)
    mv = t.get("move")
    if mv:
        f, to = mv.get("from"), mv.get("to")
        if not isinstance(f, int) or not isinstance(to, int) or f >= len(v):
            return None
        b = list(v)
        ch = b.pop(f)
        if to > len(b):
            return None
        b.insert(to, ch)
        v = "".join(b)
    if t.get("shift") == "last_front":
        v = v[-1] + v[:-1]
    elif t.get("shift") == "first_end":
        v = v[1:] + v[0]
    rot = t.get("rot")
    if rot:
        if not isinstance(rot, int) or not 2 <= rot <= len(v) - 2:
            return None
        v = v[rot:] + v[:rot]
    if t.get("rev"):
        v = v[::-1]
    return v


_XF_SHIFT_WORDS = {"last_front": "last letter to the front",
                   "first_end": "first letter to the end"}


def _xf_words(value, t):
    """The recorded transform in the hint line's own vocabulary ('less R reversed').
    Mirrors core/piece_transform.short, worded to match the rest of _describe."""
    bits = []
    v = _xf_letters(value)
    for c in t.get("cuts") or ():
        bits.append("less %s" % c["letters"])
        at, run = c["at"], c["letters"]       # walk the cuts so a swap after them can name
        if 0 <= at <= len(v):                 #   the letters it exchanged, not the positions
            v = v[:at] + v[at + len(run):]
    sw = t.get("swap")
    if sw:
        i, j = sw.get("i"), sw.get("j")
        if 0 <= i < len(v) and 0 <= j < len(v):
            bits.append("with %s and %s exchanged" % (v[i], v[j]))
            b = list(v); b[i], b[j] = b[j], b[i]; v = "".join(b)
        else:
            bits.append("with two letters exchanged")
    mv = t.get("move")
    if mv:
        f, to = mv.get("from"), mv.get("to")
        if 0 <= f < len(v):
            bits.append("with %s moved %s" % (
                v[f], "to the front" if to == 0 else
                      "to the end" if to >= len(v) - 1 else
                      ("left" if to < f else "right")))
            v = _xf_apply(v, {"move": mv}) or v
        else:
            bits.append("with one letter moved")
    if t.get("shift"):
        bits.append(_XF_SHIFT_WORDS[t["shift"]])
        v = _xf_apply(v, {"shift": t["shift"]}) or v
    rot = t.get("rot")
    if rot:
        bits.append("with %s cycled to the end" % v[:rot] if 0 < rot < len(v)
                    else "with %d letters cycled to the end" % rot)
    if t.get("rev"):
        bits.append("reversed")
    return " ".join(bits)


def _removed(value, placed):
    """Letters of `value` not used by `placed` (in value order), when placed is an
    in-order sub-selection of value; else None (no claim made)."""
    out, j = [], 0
    for ch in value:
        if j < len(placed) and placed[j] == ch:
            j += 1
        else:
            out.append(ch)
    if j != len(placed) or not out:
        return None
    return "".join(out)


# ---- letter-selection highlighting (mirrors core/wfw_render; house rule: NO core
# import — kept in sync by hand). For a piece whose letters are SELECTED from the
# fodder, mark WHICH letters were taken instead of a bare "address -> DRS". Every
# candidate pattern is verified to spell the value, so we never highlight letters that
# don't reproduce it — else the caller shows the plain fodder (no regression). This
# overlay uses Tailwind, not the card CSS, so the highlight styles are inlined. ------
_SELECTION_MECHS = {"selection", "first_letter", "last_letter",
                    "outer", "middle", "alternate", "acrostic"}
_SEL_ON = ('background:#fde68a;box-shadow:inset 0 -2px 0 #f59e0b;border-radius:3px;'
           'padding:0 .05em;font-weight:800;color:#7a4f00')
_SEL_OFF = 'color:#cbd5e1'


def _alpha_idx(t):
    return [i for i, ch in enumerate(t) if ch.isalpha()]


# "named" mirrors core/wfw_render._SELECTION_RULE_SUBS (house rule: NO core import). Without
# it a named selection resolves to no rule and falls into the guess-everything order in
# _sel_cands, where `finals` lights the LAST matching letter — injectio[N] instead of
# i[N]jection on clue 10092261 (user, 2026-09-17).
# remove_* FIRST — the match is a substring test, so "selection/remove_last" must not be read
# as "last" (mirrors core/wfw_render._SELECTION_RULE_SUBS, 2026-12-10).
_SEL_RULE_SUBS = ("remove_first", "remove_last", "remove_outer", "remove_middle",
                  "first", "last", "outer", "middle", "alternate", "named")


def _sel_rule(indicators, source=None):
    """The selection sub-rule (first/last/...) licensing `source`, or None.

    The generic 'selection' mechanism doesn't carry the rule on the source piece — it is
    stored on the INDICATOR note ('selection/last indicator') — so read it there rather
    than re-guessing which of a repeated letter to take.

    PER PIECE, not per clue (mirrors core/wfw_render._selection_rule; house rule: NO core
    import). A clue may carry two selection indicators naming DIFFERENT rules, and the one
    governing a piece is the one standing next to it in the clue:

        "Blue Ivy Carter initially supports Beyonce's latest nonsense" = EROTIC
         Ivy/Carter -> 'initially' (first)      Beyonce's -> 'latest' (last)

    One rule for the whole clue lit B[e]yonce's instead of Beyonc[e]'s (10089267). With a
    single indicator, or no position to compare, behaviour is unchanged.
    """
    cands = []
    for ind in (indicators or []):
        note = (ind.get("note") or "").lower()
        if "selection" not in note:
            continue
        for sub in _SEL_RULE_SUBS:
            if sub in note:
                cands.append((_clue_pos(ind.get("atom_ids")), sub))
                break
    if not cands:
        return None
    if len(cands) == 1 or source is None:
        return cands[0][1]
    sp = _clue_pos(source.get("atom_ids"))
    scored = [c for c in cands if c[0] is not None]
    if sp is None or not scored:
        return cands[0][1]
    return min(scored, key=lambda c: abs(c[0] - sp))[1]


def _greedy_sub(text, want, from_right):
    """Leftmost (from_right=False) or rightmost subsequence of `want` in `text`, or None."""
    if from_right:
        picks, wi = [], len(want) - 1
        for i in range(len(text) - 1, -1, -1):
            if wi >= 0 and text[i].isalpha() and text[i].upper() == want[wi]:
                picks.append(i)
                wi -= 1
        return sorted(picks) if wi < 0 else None
    picks, wi = [], 0
    for i, ch in enumerate(text):
        if wi < len(want) and ch.isalpha() and ch.upper() == want[wi]:
            picks.append(i)
            wi += 1
    return picks if wi == len(want) else None


def _sel_apos_parts(text):
    """Alpha-index runs a span rule may be applied to: the WHOLE word first, then each
    apostrophe-separated part when there is more than one.

    An apostrophe divides a word for selection (COLLEAGUE'S -> COLLEAGUE | S) and the
    setter selects from the BASE word. Mirrors core/wfw_render._apostrophe_parts, which
    mirrors core.selection._letter_sets on the derivation side (house rule: NO core
    import). Returns [] when there is nothing to split, so the caller does no extra work.
    """
    parts, cur = [], []
    for i, ch in enumerate(text):
        if ch in "'’ʼ":
            if cur:
                parts.append(cur)
                cur = []
        elif ch.isalpha():
            cur.append(i)
    if cur:
        parts.append(cur)
    return parts if len(parts) > 1 else []


def _sel_mask(text, keep):
    """`text` with every character outside `keep` blanked — indices stay aligned, so a
    candidate generator run over it returns positions in the ORIGINAL text.
    Mirrors core/wfw_render._mask_to."""
    keep = set(keep)
    return "".join(ch if i in keep else " " for i, ch in enumerate(text))


def _sel_cands(text, mech, n, rule=None):
    """Candidate index-lists to try, in priority order for the effective selection rule.
    `rule` (from the indicator) wins for the generic 'selection' mechanism; the named
    mechanisms carry their own rule. 'last' is matched from the RIGHT so a repeated letter
    is taken from the correct end (athlete's -> last E)."""
    a = _alpha_idx(text)
    initials = [i for i, ch in enumerate(text)
                if ch.isalpha() and (i == 0 or not text[i - 1].isalpha())]
    finals = [i for i, ch in enumerate(text)
              if ch.isalpha() and (i == len(text) - 1 or not text[i + 1].isalpha())]
    outer = sorted(set([a[0], a[-1]])) if a else []
    alt0, alt1 = a[0::2], a[1::2]
    off = (len(a) - n) // 2
    middle = a[off:off + n] if 0 < n <= len(a) else []
    eff = rule or {
        "first_letter": "first", "acrostic": "first", "last_letter": "last",
        "outer": "outer", "middle": "middle", "alternate": "alternate",
    }.get(mech)
    by_rule = {
        "first": [initials], "last": [finals], "outer": [outer],
        "alternate": [alt0, alt1], "middle": [middle],
        # NAMED: no derivable pattern — the human typed the letters, and the gate requires
        # them to be an order-preserving subsequence of the word. Offer nothing here so
        # _sel_fodder_html falls to _greedy_sub left-to-right, which IS that rule. Mirrors
        # core/wfw_render._selection_picks.
        "named": [],
        # KEEP-ALL-BUT (mirrors core/wfw_render._cand_all_but / core.selection remove_*).
        "remove_first": [a[1:]] if len(a) >= 2 else [],
        "remove_last": [a[:-1]] if len(a) >= 2 else [],
        "remove_outer": [a[1:-1]] if len(a) >= 3 else [],
        "remove_middle": ([a[:len(a) // 2] + a[len(a) // 2 + 1:]] if len(a) % 2 else
                          [a[:len(a) // 2 - 1] + a[len(a) // 2 + 1:]]) if len(a) >= 3 else [],
    }
    return by_rule.get(eff, [initials, finals, alt0, alt1, outer, middle])


def _sel_offsets(text, atom_ids_json):
    """{atom_id: character offset in `text`} for a piece's own atoms, or {}.

    A word unit's atom ids line up 1:1 with its characters, and a multi-word piece joins
    those words with a space that owns no atom — so the atoms run in order across every
    NON-SPACE character of the piece's text. Counts disagreeing means the piece was not
    built that way: return nothing rather than a mapping that could be off by one.
    Mirrors core/wfw_render._atom_offsets (house rule: NO core import).
    """
    try:
        ids = json.loads(atom_ids_json or "[]")
    except (ValueError, TypeError):
        return {}
    spots = [i for i, ch in enumerate(text) if not ch.isspace()]
    if not ids or len(spots) != len(ids):
        return {}
    return dict(zip(ids, spots))


def _sel_recorded(links, ord_, text, value, atom_ids_json):
    """The fodder offsets this solve RECORDED for a selection piece, or None.

    Every answer letter says which clue character produced it (wfw_link.clue_atom_id).
    A NAMED selection has no rule to re-derive — "Sister taking seconds to insert
    subcutaneous injection" = NUN names the second letter, and nothing in the stored
    rule separates i[N]jection from injectio[N] — so the record is the only honest
    source. VERIFIED before use, exactly as the derived candidates are: the offsets must
    spell the value, or the record is ignored and the derivation stands.
    Mirrors core/wfw_render._recorded_picks (house rule: NO core import).
    """
    ids = {l.get("clue_atom_id") for l in (links or [])
           if l.get("source_index") == ord_ and l.get("clue_atom_id")}
    if not ids:
        return None
    off = _sel_offsets(text, atom_ids_json)
    if not off:
        return None
    picks = sorted(off[a] for a in ids if a in off)
    if len(picks) != len(ids):
        return None                         # a letter recorded outside this piece's span
    want = [c.upper() for c in (value or "") if c.isalpha()]
    if [text[i].upper() for i in picks] != want:
        return None
    return picks


def _sel_fodder_html(text, value, mech, rule=None, picks=None):
    """The fodder with selected letters highlighted (inline styles), or None when the
    selection can't be reproduced (caller then shows the plain fodder text).

    `picks` is the RECORDED answer (see _sel_recorded) and wins outright when present;
    deriving is the fallback for rows written before anything recorded it."""
    from html import escape
    want = [c.upper() for c in (value or "") if c.isalpha()]
    if not text or not want:
        return None
    if not picks:
        for cand in _sel_cands(text, mech, len(want), rule):
            if [text[i].upper() for i in cand] == want:
                picks = cand
                break
    if not picks:
        # THE RULE, RE-RUN ON THE BASE WORD. "colleague's tips" = CE: over the whole token
        # the outer letters are C and the possessive S, which cannot match CE, so it fell
        # through to the greedy scan below and lit the FIRST e — coll[e]ague's instead of
        # colleagu[e]'s (clue 10090845, user 2026-09-11). The CARD gained this fix on
        # 09-11; this hand-mirrored copy did not, so the two surfaces disagreed on exactly
        # that piece (measured 2026-09-17: 1 disagreement in 1,470 stored selection
        # pieces, this one). Exact-match only, so it can offer more candidates to discard
        # and never fabricate. Mirrors core/wfw_render._selection_picks.
        for part in _sel_apos_parts(text):
            masked = _sel_mask(text, part)
            for cand in _sel_cands(masked, mech, len(want), rule):
                if cand and [text[i].upper() for i in cand] == want:
                    picks = cand
                    break
            if picks:
                break
    if not picks:                           # subsequence from the end the rule prefers
        eff = rule or ("last" if mech == "last_letter" else None)
        picks = (_greedy_sub(text, want, eff == "last")
                 or _greedy_sub(text, want, eff != "last"))
    if not picks:
        return None
    pick = set(picks)
    out = []
    for i, ch in enumerate(text):
        e = escape(ch)
        if not ch.isalpha():
            out.append(e)
        else:
            out.append('<span style="%s">%s</span>'
                       % (_SEL_ON if i in pick else _SEL_OFF, e))
    return "".join(out)


# ---------------------------------------------------------------------------
# Full breakdown (phase 2) — everything the overlay renders
# ---------------------------------------------------------------------------

# One stable (text, fill) colour per source index — copied from the admin
# renderer's palette (core/wfw_render.py) so both surfaces read alike.
PALETTE = [
    ("#1d6fb8", "#e3f0fb"), ("#2e8b57", "#e4f4ea"), ("#d2691e", "#fbeadf"),
    ("#c2185b", "#fbe4ee"), ("#0097a7", "#e0f5f7"), ("#b8860b", "#f8efd6"),
    ("#c62828", "#fbe4e4"), ("#6a1b9a", "#f0e4f7"),
]
# Definition / indicator / link render PLAIN (neutral grey pill). Only the
# source pieces carry colour, so colour maps directly to the answer tiles —
# nothing that doesn't build answer letters is colour-coded.
_PLAIN_ROLE = ("#475569", "#f1f5f9")
ROLE_COLOURS = {
    "definition": _PLAIN_ROLE,
    "indicator": _PLAIN_ROLE,
    "shifted": _PLAIN_ROLE,
    "link": _PLAIN_ROLE,
    "deletion": _PLAIN_ROLE,
}

# Friendly pill label per piece mechanism (data copied from the admin renderer's
# _MECH_LABEL — keep in sync by hand; no core import).
_MECH_LABEL = {
    "hidden": "Hidden in", "hidden_reversed": "Hidden in (rev.)",
    "synonym": "Synonym", "abbreviation": "Substitution", "raw": "Literal",
    "letters": "Letters", "replacement_letter": "New letter",
    "first_letter": "Initial", "last_letter": "Last letter",
    "outer": "Outer letters", "homophone": "Sounds like",
    "anagram_fodder": "Anagram of", "alternate": "Alternate letters",
    "selection": "Letters from", "deletion": "Deletion",
    "definition": "Definition",
}


def source_colour(i):
    return PALETTE[i % len(PALETTE)]


def load_breakdown(clue_id):
    """Everything the full-explanation overlay renders, as one plain dict —
    or None when the clue has no pass parse (or no stored atoms).

    {operation_label, summary, clue_tokens: [{text, role, source_index}],
     answer_tiles: [{char, source_index}|{sep}], rows: [{pill, fg, fill, detail}]}
    """
    import json

    parse = _load(clue_id)
    if parse is None:
        return None
    try:
        db = get_db()
        row = db.execute("SELECT atoms FROM wfw_solve WHERE clue_id = ?",
                         (clue_id,)).fetchone()
        _xf = ", transform" if "transform" in _piece_columns(db) else ""
        pieces = db.execute(
            "SELECT role, ord, text, value, mechanism, note, atom_ids" + _xf +
            " FROM wfw_piece WHERE clue_id = ? ORDER BY ord", (clue_id,)).fetchall()
    except sqlite3.OperationalError:
        return None
    if row is None or not row["atoms"]:
        return None
    try:
        atoms = json.loads(row["atoms"])
    except ValueError:
        return None

    # atom -> (role, source_index); precedence source > definition > indicator >
    # link (an &lit uses the same words twice — the wordplay colour wins).
    atom_role = {}
    for want in ("source", "definition", "indicator", "shifted", "link"):
        for p in pieces:
            if p["role"] != want:
                continue
            try:
                aids = json.loads(p["atom_ids"] or "[]")
            except ValueError:
                aids = []
            for aid in aids:
                atom_role.setdefault(aid, (p["role"], p["ord"]))

    # One entry per RUN of characters sharing a role, not one per word: a clue word
    # written solid can do two jobs ("fightback" = fight, the synonym WAR + back, the
    # reversal indicator — split in the hand-solver, 2026-08-17), and taking the whole
    # word's role from its first roled atom would colour "back" as the synonym and never
    # show the reversal at all. A word with one role still yields exactly one entry, as
    # before. Falls back to the whole token when the atoms don't line up 1:1 with the
    # characters (nothing to split it on).
    clue_tokens = []
    for t in atoms.get("clue_tokens", []):
        text, aids = t.get("text", ""), t.get("atom_ids", []) or []
        kind = t.get("kind", "word")
        if len(aids) != len(text) or not text:
            role, si = None, None
            for aid in aids:
                if aid in atom_role:
                    role, si = atom_role[aid]
                    break
            clue_tokens.append({"text": text, "kind": kind, "role": role,
                                "source_index": si, "cont": False})
            continue
        start, cur = 0, atom_role.get(aids[0], (None, None))
        for i in range(1, len(text) + 1):
            nxt = atom_role.get(aids[i], (None, None)) if i < len(text) else None
            if i == len(text) or nxt != cur:
                # `cont` = this part CONTINUES the previous one inside the same clue
                # word, so a renderer spacing the list out must not put a gap here:
                # "fight" + "back" is one word on the page, two roles underneath.
                clue_tokens.append({"text": text[start:i], "kind": kind,
                                    "role": cur[0], "source_index": cur[1],
                                    "cont": start > 0})
                start, cur = i, nxt

    # answer tiles: letters coloured by the source that placed them
    letters = "".join(c for c in parse["answer_text"].upper() if c.isalpha())
    pos_src = {l["answer_pos"]: l["source_index"] for l in parse["links"]}
    answer_tiles, pos = [], 0
    for ch in parse["answer_text"].upper():
        if ch.isalpha():
            pos += 1
            answer_tiles.append({"char": ch, "source_index": pos_src.get(pos)})
        else:
            answer_tiles.append({"sep": ch})

    # per-source placed letters + transforms (for the honest detail line)
    placed_all, trans = {}, {}
    for l in parse["links"]:
        si, p, tr = l["source_index"], l["answer_pos"], l["transform"]
        if 0 < p <= len(letters):
            placed_all[si] = placed_all.get(si, "") + letters[p - 1]
        if tr:
            trans.setdefault(si, []).append(tr)

    # EVERY row (definition / source / indicator / link) carries its clue
    # position and the whole list is sorted by it, so the breakdown reads
    # top-to-bottom in the clue's own word order — not grouped by role (which
    # buried the definition at the top and the first-word indicator at the
    # bottom). Matches the inline card renderer (core/wfw_render).
    ans_up = parse["answer_text"].upper()
    _found, _ = _note_mechs(parse["indicators"])
    _has_ana, _has_rev = "anagram" in _found, "reversal" in _found
    _named_proof = _named_shift_proof(parse)
    scored = []   # (clue_pos, row)
    for d in parse["definitions"]:
        fg, fill = ROLE_COLOURS["definition"]
        scored.append((_clue_pos(d.get("atom_ids")),
                       {"pill": "Definition", "fg": fg, "fill": fill,
                        "detail": '"%s" → %s' % (d["text"], ans_up),
                        "words": d["text"], "kind": "definition"}))
    for s in parse["sources"]:
        pos = s.get("clue_pos", _UNPLACED)
        if s["mechanism"] == "definition":     # second definition of a DD
            fg, fill = ROLE_COLOURS["definition"]
            scored.append((pos, {"pill": "Definition", "fg": fg, "fill": fill,
                                 "detail": '"%s" → %s' % (s["text"], ans_up),
                                 "words": s["text"], "kind": "definition"}))
            continue
        fg, fill = source_colour(s["ord"])
        # The SAME anagram/reversal context the one-line summary passes (_segments):
        # without it an anagram piece read as a plain value whose letters "don't match",
        # which after 2026-08-17 printed "(not accounted for)" on every anagram row.
        detail = _describe(s, placed_all.get(s["ord"], ""), trans.get(s["ord"], []),
                           _has_ana, _has_rev)
        # A PROVEN named shift accounts for this piece at ASSEMBLY level — its own
        # letters are right, they land displaced because two letters traded places
        # across the join. Mirrors the card (core/wfw_render._source_row).
        if _named_proof is not None:
            _got = _xf_letters(placed_all.get(s["ord"], ""))
            if sorted(_got) == sorted(_xf_letters(s["value"])) and _got != _xf_letters(s["value"]):
                detail = "%s→%s moved by the exchange" % (s["text"], (s["value"] or "").upper())
        row = {"pill": _MECH_LABEL.get(s["mechanism"],
                                       (s["mechanism"] or "Piece").title()),
               "fg": fg, "fill": fill, "detail": detail or "",
               "words": s["text"], "kind": "source"}
        # For a letter-selection piece whose detail reads "fodder→VALUE", highlight
        # WHICH fodder letters were taken. Only the leading fodder is replaced; the
        # rest of the honest detail ("→DRS", " reversed", " less X") is escaped as-is.
        if s["mechanism"] in _SELECTION_MECHS and detail:
            from html import escape
            txt = (s["text"] or "").strip()
            rule = _sel_rule(parse["indicators"], s) if s["mechanism"] == "selection" else None
            # The RECORD first — which clue character each letter came from, if the solve
            # said — and only then the rule-derived guess. Offsets are read against `txt`,
            # the same string the highlight is built over.
            _rec = _sel_recorded(parse["links"], s["ord"], txt, s.get("value"),
                                 s.get("atom_ids"))
            fod = _sel_fodder_html(txt, (s["value"] or "").strip(), s["mechanism"], rule,
                                   _rec)
            if fod and txt and detail.startswith(txt + "→"):
                row["detail_html"] = fod + escape(detail[len(txt):])
        # A homophone piece sounds like something else, and that something is
        # usually a SYNONYM of the clue word rather than the word itself:
        # "tracks" does not sound like ROOTS — ROUTES does. The partner is
        # recorded on the piece's links as 'sounds like "ROUTES"'. Without it
        # the row reads "tracks→ROOTS", the sound step disappears, and the
        # explanation asserts a homophone it never shows (clue 10086246,
        # reported 2026-08-20). Mirrors the admin card, which has carried this
        # aside all along (`core/wfw_render.py:661`).
        if s["mechanism"] == "homophone":
            _snd = _homophone_sound(parse, s)
            if _snd:
                _via = ' — via "%s" (synonym)' % _snd
                row["detail"] = (row["detail"] or "") + _via
                if row.get("detail_html"):
                    from html import escape as _esc
                    row["detail_html"] += _esc(_via)
        scored.append((pos, row))
    for ind in parse["indicators"]:
        fg, fill = ROLE_COLOURS["indicator"]
        _note = ind["note"] or ""
        # A NAMED indicator is stored "named/French indicator" — the same
        # type/subtype shape as every other note. "named/" is internal
        # bookkeeping and must not reach a reader, who should simply see
        # "French indicator".
        # MIRROR: core/wfw_render._indicator_label has the matching branch.
        if _note.lower().startswith("named/"):
            _note = _note.split("/", 1)[1].strip()
        scored.append((_clue_pos(ind.get("atom_ids")),
                       {"pill": "Indicator", "fg": fg, "fill": fill,
                        "detail": '"%s"%s' % (ind["text"],
                                              (" — " + _note) if _note else ""),
                        "words": ind["text"], "kind": "indicator", "note": _note}))
    for p in pieces:
        if p["role"] == "shifted":
            # "tense" → T moves. Letterless: the letter is already on the board inside
            # the piece that was shifted; this row says WHICH letter moved. Mirrors the
            # admin card's "Letter moved" row (core/wfw_render._annotation_row).
            fg, fill = ROLE_COLOURS["shifted"]
            _moved = (p["note"] or "").split(":", 1)[-1].strip()
            scored.append((_clue_pos(p["atom_ids"]),
                           {"pill": "Letter moved", "fg": fg, "fill": fill,
                            "detail": '"%s"%s' % (p["text"],
                                                  (" → " + _moved) if _moved else ""),
                            "words": p["text"], "kind": "shifted", "note": _moved}))
    for p in pieces:
        if p["role"] in ("deletion", "deleted"):
            # The word that SUPPLIES removed letters ("good" → G). Letterless: the
            # letters are gone from the answer, and this row is the only thing that
            # says which clue word asked for their removal. Without it the summary
            # reads "…STREETING less ING" with ING arriving from nowhere and the
            # words "in" and "good" appearing in the clue with no role at all
            # (clue 10086254, reported 2026-08-20).
            #
            # Mirrors the admin card, which has had this row all along
            # (`core/wfw_render.py`, role == "deletion") — the same note formats,
            # "x→Y" or "deleted letters: Y".
            fg, fill = ROLE_COLOURS["deletion"]
            _note = p["note"] or ""
            if "→" in _note:
                _gone = _note.split("→")[-1].strip()
            elif _note.lower().startswith("deleted letters:"):
                _gone = _note.split(":", 1)[1].strip()
            else:
                _gone = ""
            scored.append((_clue_pos(p["atom_ids"]),
                           {"pill": "Deleted", "fg": fg, "fill": fill,
                            "detail": '"%s"%s' % (p["text"],
                                                  (" → " + _gone) if _gone else ""),
                            "words": p["text"], "kind": "deletion", "note": _gone}))
    for p in pieces:
        if p["role"] == "link":
            fg, fill = ROLE_COLOURS["link"]
            scored.append((_clue_pos(p["atom_ids"]),
                           {"pill": "Link", "fg": fg, "fill": fill,
                            "detail": '"%s"' % p["text"],
                            "words": p["text"], "kind": "link"}))
    rows = [r for _, r in sorted(scored, key=lambda x: x[0])]

    n_src = max([s["ord"] for s in parse["sources"]], default=-1) + 1
    return {
        "operation_label": _wordplay_label(parse),
        "summary": _summary(parse),
        "clue_tokens": clue_tokens,
        "answer_tiles": answer_tiles,
        "rows": rows,
        "src_fg": {i: source_colour(i)[0] for i in range(n_src)},
        "src_fill": {i: source_colour(i)[1] for i in range(n_src)},
    }


# What each kind of indicator asks the solver to DO — the learner's version
# (user 2026-11-30: "make the indicators more user friendly"). Keyed on the first
# word of the card's own label (core/wfw_render._indicator_label), so the hint
# names the indicator exactly as the card does and then says what to do.
_INDICATOR_DO = {
    "anagram": "mix up the letters of the part it points to",
    "container": "put one part inside another",
    "reversal": "write the part it points to backwards",
    "deletion": "take letters away",
    "hidden": "the answer is hidden in the letters of the clue",
    "homophone": "the answer sounds like a word the clue gives you",
    "acrostic": "take the first letters of a run of words",
    "palindrome": "the answer reads the same backwards",
    "spoonerism": "swap the opening sounds of two words",
    "selection": "use only some of a word's letters",
    "substitution": "swap one letter for another",
    "alternation": "take every other letter",
    "positional": "it tells you which order the parts go in",
    "letter-shift": "a letter moves to a new place",
    "charade": "put the parts side by side",
    "repetition": "use a part twice",
}


def _indicator_hint(note):
    """'Anagram indicator — mix up the letters of the part it points to'."""
    from core.wfw_render import _indicator_label
    label, detail = _indicator_label(note or "")
    kind = label.split()[0].lower() if label else ""
    if detail:
        if kind == "selection" and not detail.startswith("drop"):
            detail = ("take " + detail) if detail.startswith("the ") else ("take the " + detail)
        elif kind == "deletion" and detail.startswith("named"):
            detail = "remove the " + detail
        return "%s — %s" % (label, detail)
    do = _INDICATOR_DO.get(kind)
    if do:
        return "%s — %s" % (label, do)
    return label or "Tells you what to do with another part of the clue"


def element_hints(clue_id, enumeration=None):
    """The "Step by step" hint (user, 2026-11-30): one hint per element of the
    word-for-word breakdown, in clue order. Each element is revealed in two
    clicks on the puzzle page — first its JOB (role), then what it GIVES.

    Built from load_breakdown's rows, so it can never disagree with the
    breakdown. A definition's "gives" never names the answer — the Answer
    button stays the last step. Returns [] when the clue has no breakdown.

    [{words, role, fg, fill, gives, gives_html}]  (gives_html: already-escaped
    markup from the breakdown's letter-selection highlight, or None)
    """
    b = load_breakdown(clue_id)
    if b is None:
        return []
    out = []
    for r in b["rows"]:
        kind = r.get("kind")
        words = r.get("words") or ""
        gives, gives_html = r.get("detail") or "", None
        if kind == "definition":
            gives = ("Defines the answer (%s)" % enumeration) if enumeration \
                else "Defines the answer"
        elif kind == "indicator":
            gives = _indicator_hint(r.get("note"))
        elif kind == "link":
            gives = "A link word — it joins definition and wordplay and gives no letters"
        elif kind == "deletion":
            gives = ("Removes %s" % r["note"]) if r.get("note") else "Says which letters to remove"
        elif kind == "shifted":
            gives = ("%s moves" % r["note"]) if r.get("note") else "A letter moves"
        elif kind == "source":
            gives_html = r.get("detail_html")
        out.append({"words": words, "role": r["pill"], "fg": r["fg"],
                    "fill": r["fill"], "gives": gives, "gives_html": gives_html})
    return out
