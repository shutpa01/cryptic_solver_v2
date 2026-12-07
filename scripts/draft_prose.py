"""Draft the clue page's prose block — overnight, for review.

    python scripts/draft_prose.py                      # today's served puzzles
    python scripts/draft_prose.py --source telegraph --puzzle 31353
    python scripts/draft_prose.py --list               # what is waiting for approval
    python scripts/draft_prose.py --dry-run            # show the facts, call nothing

WHAT AND WHY
------------
A wordhint-style paragraph on each clue page: one sentence explaining the answer,
and a short gloss of the answer word. Today forward, no backfill — "we are not
interested in working on clues that nobody will ever look at again" (user).

It is NOT the narration. `scripts/narrate_clue.py` is a spoken script that walks
the mechanism step by step and MUST NOT be edited. This is compressed prose, and
the decision of 2026-09-24 is that Cordelia narrates this text as written — one
text for the page and the video. That is why the writing rules below ban
parentheses and mid-sentence dashes: "SENT (posted)" stumbles when read aloud.

THE FACTS ARE THE RECORD'S OWN WORDS
------------------------------------
The model is given `web.wfw_read`'s strings — the same summary, definition and
clue-type the card shows — plus every piece as text -> value. It is told those are
the only facts. It is not given the reference DB, the blogs, or its own guesses
about the mechanism.

WHY BATCHED PER PUZZLE. `draft_senses.py` calls the CLI once per clue, which is
the wrong shape at 60-130 clues a day. A puzzle's clues go in ONE call. Measured
2026-09-24 on telegraph 31353: 32/32 clues returned, 0 with an invented piece.

FILED UNAPPROVED. Nothing here reaches a page. Every draft is written with
`"approved": false` and the serving path must show only approved text, exactly as
the narrator speaks only approved senses. The nightly runs at 00:05, BEFORE the
user has approved the readings (`core/prefill_commit.py:57` — a prefill is
`pending`, never `pass`), so a draft is always written against a provisional
parse. The user's tick is the gate that makes that safe.

THE CHECK IS MECHANICAL, AND IT IS THE POINT
--------------------------------------------
A draft is REJECTED, not filed, when it invents. `verify()` holds two rules:

  * every value the record names must appear in the prose — nothing silently
    dropped;
  * every capitalised token in the prose must be a value the record names, the
    answer, or a word from the clue — nothing invented.

The second rule is what stops the failure this feature was nearly shipped with.
Fed the old one-line summary for a homophone ('"net" sounds like -> ERNE') a model
writes "net, said aloud, gives the answer" and means it. That line was false: the
middle, EARN, is recorded on every link of the piece and was simply not being
read. `_summary` now names it, so the facts handed over are true — but the check
stays, because the next lossy string will not announce itself either.

Model pinned for the same reason nightly_run pins it: with no flag the CLI
inherits whatever the user last chose interactively, and an unattended job must
not follow that.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
import re
from functools import lru_cache
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Clue text carries curly apostrophes and drafts carry dashes; under a redirect
# stdout takes the locale encoding (cp1252) and printing one raises. That is how
# every on-demand prefill between 2026-08-30 and 2026-09-10 died AFTER doing its
# work. Same guard as scripts/run_prefill.py.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from core import prose_store                                      # noqa: E402

CLAUDE = Path.home() / ".local" / "bin" / "claude.exe"
CLAUDE_MODEL = "claude-fable-5"

PROMPT_HEAD = """You are writing the explanation paragraph for a cryptic crossword \
answer page. Below are several clues from one puzzle. For EACH, write:

SENTENCE: how the wordplay produces the answer, AND why each equivalence \nholds. SHORT SENTENCES, all on ONE line.
GLOSS: a short plain definition of the answer word itself, dictionary-style, \
eight to fifteen words.

RULES — these are absolute:
* The FACTS block is the only source of the SOLUTION. Do not add a step, a synonym, an abbreviation, a letter or a mechanism that is not written there.
* SAY WHY, NOT JUST THAT. An equivalence a solver has to know is the very thing that needs explaining, so give its reason in a few words. For that, and for the GLOSS, use ordinary knowledge: it explains the solution, it does not add to it.
    BAD:  O is the abbreviation for duck, and X stands for by.
    GOOD: O stands for duck, which in cricket is a score of nought, and X means by because it is the multiplication sign.
    BAD:  RES is the abbreviation for sappers.
    GOOD: RES is short for the Royal Engineers, the army's sappers.
  If you do not know the reason, state the equivalence plainly and stop. NEVER invent one: a guessed derivation is worse than none.
* Never name a word in capitals unless it appears in the FACTS block or the clue.
* EXPLAIN THE MECHANISM. DO NOT REPEAT THE CLUE. Every signal line names an operation. Say what that operation DOES, in your own plain words, and then the letters it produces. Never borrow the clue's phrase for it.
    BAD:  N, the close of Arabian, gives ...
    GOOD: the last letter of Arabian is N ...
    BAD:  AUSTRIAN, describing Schwarzenegger, is fed A ...
    GOOD: AUSTRIAN, a word for Schwarzenegger, has A inside it ...
  A last indicator means the last letter. A first indicator means the first letter. A container indicator means one piece sits INSIDE another, so say which goes inside which. A reversal means a word written backwards. A deletion means letters taken away, so say which letters go and what is left.
  The reader can already see the clue. Its wording is the thing that needs explaining, so repeating it explains nothing.
* If the facts do not explain the answer, write SENTENCE: INSUFFICIENT and nothing \
else for that clue. That is a correct answer, not a failure.
* THIS TEXT IS READ ALOUD, AND THE SENTENCE LENGTH IS THE WHOLE POINT. Full stops are where she breathes. NO SENTENCE MAY EXCEED 20 WORDS - count them before you write the next one. ONE STEP PER SENTENCE: each piece, each operation, each reason gets its own. Four or five short sentences is right; one long one is a failure however correct it is.
  NEVER chain clauses with commas and finish on "giving X". End with a separate sentence: "That gives X."
    BAD:  WRAPS is what cocoons means, since to cocoon something is to wrap it up, and it is written backwards with OR, the word for gold in heraldry, also reversed and placed inside it, giving SPARROW.
    GOOD: Cocoons means WRAPS, since to cocoon something is to wrap it up. WRAPS is written backwards. OR is the heraldic word for gold, and it is reversed too. It sits inside. That gives SPARROW.
  No parentheses, no dashes in the middle of a sentence, no semicolons: none of them can be heard. Plain British English.
* Do not mention the grid, the setter, the puzzle or the solver.

Output format, exactly, and nothing else:

===<clue_id>
SENTENCE: <one sentence>
GLOSS: <short definition>

"""


def facts(parse, clue_text, answer):
    """The record's own words, and nothing else — what the model is allowed to know."""
    from web import wfw_read
    lines = ['CLUE: "%s"' % (clue_text or "").strip(),
             "ANSWER: %s" % (answer or "").upper()]
    label = wfw_read._wordplay_label(parse)
    if label:
        lines.append("CLUE TYPE: %s" % label)
    d = wfw_read._definition(parse)
    if d:
        lines.append("DEFINITION IN THE CLUE: %s" % d)
    s = wfw_read._summary(parse)
    if s:
        lines.append("HOW IT WORKS: %s" % s)
    for p in parse["sources"]:
        if p["mechanism"] == "definition":
            continue
        line = '  piece: "%s" -> %s  [%s]' % ((p["text"] or "").strip(),
                                              (p["value"] or "").upper(),
                                              p["mechanism"] or "?")
        if p["mechanism"] == "homophone":
            snd = wfw_read._homophone_sound(parse, p)
            if snd:
                line += '  (pronounced as "%s")' % snd.upper()
        gone = cut_letters(p)
        if gone:
            line += "  (loses %s)" % ", ".join(gone)
        lines.append(line)
    # Letters REMOVED. Without these the sum does not add up and an honest reader
    # declines: FALSEALARM was handed "FALSE + an anagram of MALARIA" for a
    # ten-letter answer and said INSUFFICIENT, correctly (2026-09-24). Three of that
    # night's four declines were this, all on sound records.
    for d in parse.get("deletions") or []:
        gone = (d["value"] or "").strip().upper()
        lines.append('  removed: "%s"%s' % ((d["text"] or "").strip(),
                                            (" -> %s" % gone) if gone else ""))
    for i in parse["indicators"]:
        lines.append('  signal: "%s" means %s' % ((i["text"] or "").strip(),
                                                  (i["note"] or "?").strip()))
    return "\n".join(lines)


def facts_hash(block):
    """Fingerprint of the record the prose is written from.

    Stored with the draft so a later commit can ask one question: is this the same
    reading? The user accepts most prefills unchanged, so usually it is, and the
    commit then skips the call entirely instead of spending 8-11 seconds
    re-deriving the same paragraph.
    """
    return hashlib.sha1(block.encode("utf-8", "replace")).hexdigest()


def cut_letters(piece):
    """The letters this piece LOSES, from its transform — [] when it loses none.

    The cut lives on the LINK's transform, not on the piece's value: "Tory" keeps
    the value TORY and carries {"cuts": [{"at": 2, "letters": "RY"}]}, which is what
    the card renders as `TORY -RY`. Reading the value alone shows a deletion with
    nothing deleted, and the drafter then either infers the letters from the clue
    (and is refused for inventing them) or cannot explain the answer at all.
    Measured 2026-09-25 on INTO, INFERENCE and KIPLING.
    """
    raw = (piece["transform"] if "transform" in piece.keys() else "") or ""
    if not raw:
        return []
    try:
        t = json.loads(raw)
    except Exception:
        return []
    return [str(c.get("letters") or "").strip().upper()
            for c in (t.get("cuts") or []) if (c.get("letters") or "").strip()]


def cut_residue(piece):
    """What is LEFT of a piece once its recorded cuts are taken out, or "".

    TORY with {"at": 2, "letters": "RY"} leaves TO — the letters this piece really
    contributes, and the ones honest prose names. The record stores the whole word
    and the cut separately, so the remainder exists nowhere and was refused as an
    invention until this (2026-09-25, INTO).
    """
    raw = (piece["transform"] if "transform" in piece.keys() else "") or ""
    val = (piece["value"] or "").strip().upper()
    if not raw or not val:
        return ""
    try:
        cuts = (json.loads(raw).get("cuts") or [])
    except Exception:
        return ""
    out = val
    for c in sorted(cuts, key=lambda c: -(c.get("at") or 0)):
        letters = str(c.get("letters") or "").strip().upper()
        at = c.get("at")
        if not letters:
            continue
        if isinstance(at, int) and out[at:at + len(letters)] == letters:
            out = out[:at] + out[at + len(letters):]
        else:                      # position missing or stale — fall back to text
            out = out.replace(letters, "", 1)
    return out if out != val else ""


def recorded_values(parse):
    """Every value the record names, uppercased — what the prose must account for."""
    out = set()
    for p in parse["sources"]:
        v = (p["value"] or "").strip().upper()
        if v and p["mechanism"] != "definition":
            out.add(v)
    return out


def _letters(s):
    return re.sub(r"[^A-Z]", "", fold(s or "").upper())


def fodder_spellings(parse):
    """value -> the clue word that accounts for it, for anagram fodder only.

    The anagram-container solvers record fodder in ANSWER order — `enemy -> ENYME`,
    `react -> RACTE`, `cur one -> CONUER` — a string that is no word and that no
    faithful sentence writes. "The letters of enemy are shuffled" accounts for it in
    full. Rule 1 refused ENZYME on that (2026-10-01) and CONUER before it; RACTE and
    LEUT only passed because they happen to sit unbroken inside CHARACTER and SLEUTH.

    The clue word stands in ONLY when it holds exactly the same letters. A fodder
    that loses or gains a letter still has to be named as recorded.
    """
    out = {}
    for p in parse["sources"]:
        if p["mechanism"] != "anagram_fodder":
            continue
        v, t = (p["value"] or "").strip().upper(), _letters(p["text"])
        if v and t and sorted(_letters(v)) == sorted(t):
            # The clue word(s) as whole words, any punctuation or space between, so
            # "ten" is never found inside "attention".
            words = re.findall(r"[A-Za-z]+", fold(p["text"]))
            out[v] = re.compile(r"\b" + r"[^A-Za-z]+".join(words) + r"\b", re.I)
    return out


# The NATO spelling alphabet. Prose that explains one of these as a letter names
# the alphabet — "Golf stands for G in the NATO alphabet" — and the capitals rule
# called NATO an invention: LILAC, PARNASSUS, SOLDERING, SEE YOU, BRAVO (09-27 to
# 10-01). NATO is allowed only when a code word is in the clue or the answer.
NATO_WORDS = {
    "ALFA", "ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "GOLF",
    "HOTEL", "INDIA", "JULIET", "JULIETT", "KILO", "LIMA", "MIKE", "NOVEMBER",
    "OSCAR", "PAPA", "QUEBEC", "ROMEO", "SIERRA", "TANGO", "UNIFORM", "VICTOR",
    "WHISKEY", "WHISKY", "XRAY", "YANKEE", "ZULU",
}


def fold(text):
    """Letters as the checker must read them: HTML entities resolved, accents
    flattened, case preserved.

    ACORUÑA and ADAM&#039;S APPLE are answers we hold with certainty, and neither
    was recognisable before (measured 2026-09-24: 96 answers in the corpus).
    """
    import html as _html
    import unicodedata
    t = unicodedata.normalize("NFKD", _html.unescape(text or ""))
    return "".join(c for c in t if not unicodedata.combining(c))


@lru_cache(maxsize=4096)
def _answer_pattern(letters):
    """The answer's letters, with only punctuation allowed between them.

    Cached: the standing test asks for one pattern per answer across 151,304 of
    them, and compiling each time turned seconds into minutes.
    """
    sep = "[ .'‘’ʼ-]*"
    return re.compile(r"\b" + sep.join(re.escape(c) for c in letters) + r"\b")


def answer_blanked(text, answer):
    """`text` with every rendering of the ANSWER removed, however it is spaced.

    THE ANSWER IS THE ONE FACT HELD WITHOUT DOUBT, so it is COMPARED, never
    inferred from a pattern. The old code left it to the capitals scan, which
    reads runs of two-letter-or-longer words — so "A BIT MUCH" was seen as
    "BIT MUCH", did not match the answer, and BIT was called an invention: a
    good sentence refused on the one thing that cannot be wrong (user,
    2026-09-24). 1,083 answers in the corpus contain a one-letter word.

    Only a SEPARATOR may sit between the letters — space, hyphen, dot, or either
    kind of apostrophe — so this accounts for the answer wherever it really
    appears and never swallows unrelated text on the way. The curly apostrophe
    and the dot are in the list because the corpus holds BLIND MAN'S BUFF with a
    typographic quote and papua.new.guinea with dots; both are answers, and an
    answer must always be recognisable.
    """
    letters = re.sub(r"[^A-Z]", "", fold(answer or "").upper())
    if not letters:
        return text
    return _answer_pattern(letters).sub(" ", text)


_CAPS = re.compile(r"\b[A-Z][A-Z'-]{1,}\b")
# One or more capitalised words in a row, e.g. "ALES MAN" or "PATERNITY LEAVE".
_CAPS_RUN = re.compile(r"\b[A-Z][A-Z'-]{1,}(?:\s+[A-Z][A-Z'-]{1,})*\b")


def verify(text, parse, clue_text, answer):
    """(ok, reason). A draft that invents or drops a piece is REFUSED, never filed."""
    text = fold(text)
    up = text.upper()
    ans = fold(answer or "").upper()
    values = {fold(v).upper() for v in recorded_values(parse)}
    # Spaces AND apostrophes are ignored on both sides. The record drops the
    # apostrophe from a piece's value (`"comrade’s" -> COMRADES`) while the prose
    # quotes the clue word as written, so "comrade’s" was called a missing piece
    # and a faithful draft refused (CREAM SODA, times 29658, 2026-09-26). An
    # apostrophe is never a letter, so ignoring it cannot let an invention through.
    _flat = lambda s: re.sub(r"[\s'‘’]", "", s)
    stand_in = fodder_spellings(parse)
    missing = [v for v in values if _flat(v) not in _flat(up)
               and not (v in stand_in and stand_in[v].search(text))]
    if missing:
        return False, "does not account for %s" % ", ".join(sorted(missing))
    # Anything shouted in capitals must be something we actually hold.
    allowed = {ans, ans.replace(" ", "")} | values
    for p in parse["sources"]:
        allowed.add((p["text"] or "").strip().upper())
        # A letter the record says is CUT is something the record holds. It is not
        # in `values` because it is what the piece loses, not what it contributes,
        # so it is allowed to be named but never required to be.
        allowed.update(cut_letters(p))
    from web import wfw_read
    for p in parse["sources"]:
        if p["mechanism"] == "homophone":
            snd = wfw_read._homophone_sound(parse, p)
            if snd:
                allowed.add(snd.upper())
    allowed |= {w.upper() for w in re.split(r"[^A-Za-z']+", clue_text or "") if w}
    allowed |= {"SENTENCE", "GLOSS", "INSUFFICIENT", "A", "I"}
    in_play = set(re.findall(r"[A-Z]+", fold(clue_text or "").upper().replace("-", ""))) \
        | set(re.findall(r"[A-Z]+", ans.replace("-", "")))
    if in_play & NATO_WORDS:
        allowed.add("NATO")
    flat = {a.replace(" ", "") for a in allowed if a}
    # THE SPACE IS NOT A CLAIM. The record and the prose disagree about spacing in
    # both directions, and neither disagreement is an invention:
    #   * a VALUE can be two words   — `pub landlord -> "ALES MAN"` (SALESMAN);
    #   * an ANSWER can be one word  — PATERNITYLEAVE, TESTTUBEBABY, CREDITCRUNCH,
    #     which the prose naturally writes as "PATERNITY LEAVE".
    # Tokenising either one refuses a faithful draft — measured 2026-09-24, that was
    # most of the night's 12 refusals. So a RUN of consecutive capitalised words is
    # tested joined first, and only if the run as a whole is unknown is each word
    # judged alone. An invention next to a real value therefore still fails: ROT TOR
    # joins to ROTTOR, which is nothing we hold, and TOR alone is nothing either.
    # The answer is accounted for FIRST and removed, so no quirk of spacing,
    # hyphenation, accent or article can make it look invented.
    # THE RECORD'S LETTERS, IN ANY ARRANGEMENT. Wordplay is made of intermediate
    # strings that the record never stores: CAVA with two letters exchanged is
    # VACA, "IM DA" backwards is ADMI, GUEST less U is GEST, AUSTRIAN with A and L
    # inside is AUSTRALIAN. Matching against a list of exact recorded values calls
    # every one of them an invention, and no amount of special cases fixes that —
    # it is the wrong test. What prose may NOT do is introduce letters from
    # nowhere: WI for the Women's Institute when no W is in play. So the test is
    # the letter POOL — everything the record holds, plus the answer — and a token
    # passes when it can be spelt from it. The user's tick remains the only thing
    # that puts prose on a page (2026-09-25).
    pool = Counter()
    for v in values | {ans}:
        pool += Counter(re.sub(r"[^A-Z]", "", v.upper()))
    for p in parse["sources"]:
        for cut in cut_letters(p):
            pool += Counter(re.sub(r"[^A-Z]", "", cut))

    for run in _CAPS_RUN.findall(answer_blanked(text, answer)):
        joined = re.sub(r"[^A-Z']", "", run.upper())
        if joined in flat:
            continue
        for tok in _CAPS.findall(run):
            if tok in allowed or tok.replace(" ", "") in flat:
                continue
            letters = Counter(re.sub(r"[^A-Z]", "", tok.upper()))
            if letters and not (letters - pool):
                continue
            return False, "invents %s" % tok
    return True, ""


def clues_in_scope(source=None, puzzle=None, day=None, clue=None, pending=False):
    """[(clue_id, answer, clue_text, parse)] for every served clue with a parse.

    A clue with NO parse is skipped, not drafted: `wfw_read._load` returns a parse
    only when the stored solve is a `pass`, so a pending prefill is invisible here.
    That is the point — there is nothing truthful to say about a reading that has
    not been settled.
    """
    from web import create_app, wfw_read
    app = create_app("development")
    found = []
    with app.app_context():
        from web.db import get_db
        from web.serving import SERVED_SOURCES
        if clue:
            rows = get_db().execute(
                "SELECT id, answer, clue_text FROM clues WHERE id = ?",
                (int(clue),)).fetchall()
        elif source and puzzle:
            rows = get_db().execute(
                "SELECT id, answer, clue_text FROM clues WHERE source = ? "
                "AND puzzle_number = ? ORDER BY id", (source, str(puzzle))).fetchall()
        else:
            ph = ",".join("?" for _ in SERVED_SOURCES)
            rows = get_db().execute(
                "SELECT id, answer, clue_text FROM clues WHERE source IN (%s) "
                "AND publication_date = COALESCE(?, date('now')) ORDER BY id" % ph,
                (*SERVED_SOURCES, day)).fetchall()
        for r in rows:
            parse = wfw_read._load(r["id"], allow_pending=pending)
            # A CLUE TYPE IS NOT DRAFTED. A reverse anagram or a double homophone is a
            # pass with no piece placing a letter, so there is nothing to write a
            # sentence from — the author's comment is the explanation, and both the card
            # and the narration read it as written. Drafting here would either decline
            # or invent, and would compete with what the author already wrote.
            if parse is not None and (parse.get("operation") or "") in wfw_read.CLUE_TYPE_OPS:
                continue
            # A "See N" stub is explained on its parent and has no page of its own
            # (core/span_join.sync_stubs_for, 2026-11-02): nothing to draft.
            if parse is not None and (parse.get("operation") or "") == "continuation":
                continue
            if parse is None:
                continue            # nothing settled enough to describe
            found.append((r["id"], r["answer"] or "", r["clue_text"] or "", parse))
    return found


def ask(block):
    """The model's raw reply for one puzzle's clues, or "" — never raises."""
    # Strip any inherited ANTHROPIC_API_KEY so claude bills the SUBSCRIPTION, never
    # prepaid API credits. This file loads the key without meaning to: create_app
    # imports web/config.py, which load_dotenv()s the project .env. claude.exe
    # prefers an API key over the Max login, and on 2026-09-21 that silently spent
    # the user's balance overnight. NEVER remove the key from .env; strip it here.
    env = os.environ.copy()
    env.pop("ANTHROPIC_API_KEY", None)
    try:
        r = subprocess.run([str(CLAUDE), "-p", block, "--model", CLAUDE_MODEL],
                           capture_output=True, text=True, timeout=600,
                           encoding="utf-8", errors="replace",
                           stdin=subprocess.DEVNULL, env=env)
    except Exception as e:
        print("   call failed: %r" % (e,))
        return ""
    if r.returncode != 0:
        print("   call returned %d: %s" % (r.returncode, (r.stderr or "").strip()[:200]))
        return ""
    return r.stdout or ""


def parse_reply(reply):
    """{clue_id: (sentence, gloss)} from the model's block output."""
    out, cid, sent, gloss = {}, None, None, None
    for line in (reply or "").splitlines():
        line = line.strip()
        if line.startswith("==="):
            if cid and sent:
                out[cid] = (sent, gloss or "")
            cid, sent, gloss = line[3:].strip(), None, None
        elif line.upper().startswith("SENTENCE:"):
            sent = line.split(":", 1)[1].strip()
        elif line.upper().startswith("GLOSS:"):
            gloss = line.split(":", 1)[1].strip()
    if cid and sent:
        out[cid] = (sent, gloss or "")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source")
    ap.add_argument("--puzzle")
    ap.add_argument("--day", help="publication date; default today")
    ap.add_argument("--clue", type=int,
                    help="one clue id — what the /hs Commit button fires")
    ap.add_argument("--list", action="store_true", help="show what awaits approval")
    ap.add_argument("--pending", action="store_true",
                    help="also draft PENDING prefill readings — what the nightly "
                         "uses, so the prose is waiting beside them at 05:00")
    ap.add_argument("--redraft", action="store_true",
                    help="rewrite prose that already exists, even though the "
                         "reading has not changed. For when the WORDING is what "
                         "is wrong, not the record. NEVER touches a clue you have "
                         "approved.")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the facts block and call nothing")
    args = ap.parse_args(argv)

    data = prose_store.load()
    if args.list:
        pending = {k: v for k, v in data.items()
                   if isinstance(v, dict) and not v.get("approved")
                   and not v.get("refused")}
        if not pending:
            print("Nothing awaiting approval.")
            return 0
        print("%d draft(s) awaiting approval:" % len(pending))
        for k, v in sorted(pending.items()):
            print("  %-10s %s" % (k, v.get("sentence", "")))
            if v.get("gloss"):
                print("  %-10s %s" % ("", v["gloss"]))
        return 0

    clues = clues_in_scope(args.source, args.puzzle, args.day, args.clue,
                           pending=args.pending)
    # A clue is drafted when it has NO draft, or when the reading has CHANGED since
    # the draft was written. An unchanged reading is skipped even though the user
    # has just committed it: the prose already in the box was written from exactly
    # these facts, so re-deriving it would spend a call to produce the same
    # paragraph. This is what makes drafting at the end of the nightly cheap — the
    # user accepts most prefill readings unchanged, and those cost nothing at 05:00.
    todo, blocks, hashes = [], [], {}
    for cid, ans, clue, parse in clues:
        block = facts(parse, clue, ans)
        h = facts_hash(block)
        if args.redraft:
            # The reading has not changed — the WORDING is what is being replaced,
            # so facts_unchanged is exactly the wrong test here. An approved clue
            # is left alone: save_draft would refuse it anyway, and asking for it
            # would spend a model call on an answer that gets thrown away.
            if prose_store.approved_text(cid, data):
                continue
        elif prose_store.facts_unchanged(cid, h, data):
            continue
        todo.append((cid, ans, clue, parse))
        blocks.append(block)
        hashes[cid] = h
    print("%d clue(s) with a parse in scope, %d to draft." % (len(clues), len(todo)))
    if not todo:
        print("Nothing changed — the prose already matches every reading.")
        return 0

    body = "\n\n".join("===%s\n%s" % (cid, b)
                       for (cid, _a, _c, _p), b in zip(todo, blocks))
    if args.dry_run:
        print(PROMPT_HEAD + body)
        return 0

    got = parse_reply(ask(PROMPT_HEAD + body))
    print("%d clue(s) came back." % len(got))

    # ONE RETRY for a draft verify() refused (user, 2026-12-07). Times 29719 10a EDITOR
    # was refused for an aside — "as in EU for European Union" — the record has no EU,
    # and with no prose the clue went SILENT in that morning's public video. Most
    # refusals are one stray flourish like that, so the refused clues are asked again,
    # once, each with the reason it was refused. verify() is unchanged and judges the
    # second draft exactly as it judged the first; a second refusal is filed as before.
    first_refused = {}
    for cid, ans, clue, parse in todo:
        pair = got.get(str(cid))
        if pair and not pair[0].strip().upper().startswith("INSUFFICIENT"):
            ok, why = verify(pair[0] + " " + pair[1], parse, clue, ans)
            if not ok:
                first_refused[cid] = why
    if first_refused:
        print("%d draft(s) refused — asking once more with the reason:" % len(first_refused))
        retry_body = "\n\n".join(
            "===%s\n%s\nYOUR PREVIOUS DRAFT WAS REFUSED: %s. Write it again using only "
            "what the facts above hold; add no examples, abbreviations or asides that "
            "are not in them." % (cid, b, first_refused[cid])
            for (cid, _a, _c, _p), b in zip(todo, blocks) if cid in first_refused)
        again = parse_reply(ask(PROMPT_HEAD + retry_body))
        for cid, why in first_refused.items():
            print("  %-10s first refused: %s — %s" % (cid, why,
                  "redrafted" if str(cid) in again else "no second draft returned"))
            if str(cid) in again:
                got[str(cid)] = again[str(cid)]

    filed, refusals = 0, []
    for cid, ans, clue, parse in todo:
        pair = got.get(str(cid))
        if not pair:
            print("  %-10s no draft returned" % cid)
            continue
        sentence, gloss = pair
        if sentence.strip().upper().startswith("INSUFFICIENT"):
            why = "the model declined — the facts do not explain the answer"
            refusals.append((cid, why, sentence))
            prose_store.save_refusal(cid, why, hashes.get(cid, ""))
            print("  %-10s model declined — facts do not explain the answer" % cid)
            continue
        ok, why = verify(sentence + " " + gloss, parse, clue, ans)
        if not ok:
            if cid in first_refused:
                why = "%s (and on retry: %s)" % (first_refused[cid], why) \
                    if why != first_refused[cid] else "%s (again on retry)" % why
            refusals.append((cid, why, sentence))
            # FILED, not just printed. Otherwise the clue page shows nothing and the
            # refusal — the most useful thing the drafter produces — is buried in a log.
            prose_store.save_refusal(cid, why, hashes.get(cid, ""))
            print("  %-10s REFUSED: %s" % (cid, why))
            continue
        # save_draft refuses to overwrite a record the user has already ticked, so a
        # re-run cannot undo an approval.
        if prose_store.save_draft(cid, sentence, gloss, ans, hashes.get(cid, "")):
            filed += 1
            print("  %-10s %s" % (cid, sentence))
        else:
            print("  %-10s already approved — left alone" % cid)
    # The refusals repeated at the END, because they are the only part worth a
    # human's attention and the nightly logs a TAIL of this output. Printed inline
    # above they scroll away behind the drafts and the log keeps the least useful
    # lines (measured 2026-09-24: 12 refusals, 11 lost from the night's log).
    print("\n%d filed unapproved, %d refused." % (filed, len(refusals)))
    if refusals:
        print("REFUSED — no prose filed for these:")
        for cid, why, sentence in refusals:
            print("  %-10s %s" % (cid, why))
            print("             %s" % sentence)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
