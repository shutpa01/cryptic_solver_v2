"""Nightly automated run — the PUBLISH-FIRST chain (rewired 2026-07-10, phase 6).

Runs at 00:30 UK time via Windows Task Scheduler (CrypticSolver_NightlyRun),
again at 02:30 (CrypticSolver_NightlyRun_Catchup) to pick up late puzzles.

Flow:
  1. Scrape ALL five papers (corpus). Danword answer-scraping is OFF
     (puzzle_scraper --danword is opt-in; prize answers are never scraped).
  2. WFW cascade on today's SERVING papers (telegraph/times/guardian):
     every new clue WITH an answer through the engines, zero AI calls.
  3-6. ONE CHAIN FOR THE DAY'S ANSWERED PUZZLES (user, 2026-11-17; was one per
     puzzle 11-13..11-16, ~4x the usage), via scripts/run_prefill.py --puzzles:
     PREFILL their FAIL/PENDING clues into the hand-solver grid
     (scripts/prompts/nightly_prefill.md), REVIEW their engine passes
     (scripts/prompts/nightly_pass_review.md) - one Claude session per step for
     all of them - then draft double-definition usage phrases and clue-page
     prose. A puzzle already READY tonight is not re-run by a catch-up.
  1c. Meanwhile fill answerless PRIZE grids with headless Claude, each grid
     checked against its published solution hash (scripts/fill_prize_grids.py);
     each filled grid is cascaded, then its chain starts alongside the others
     (user, 2026-10-11). Child processes die with this one (Windows job).
  7. AUTO-APPROVE (user, 2026-11-14): every pending prefill with drafted prose
     gets the user's Approve-all + prose tick (scripts/auto_approve.py); engine
     passes get their prose ticked. Fails etc. stay for the user.
  8. DEPLOY the databases (scripts/auto_deploy.py) + IndexNow, as the dashboard
     deploy does. --no-publish skips 7 and 8.

The post-publish DIAGNOSIS is deliberately NOT here — it is on demand from
the dashboard (scripts/run_diagnosis.py). It improves future puzzles, so
nothing in the morning waits on it, and overnight it was taking 37% of the
run's tokens (user, 2026-09-11).
Morning: the user walks each puzzle in /solver/hs (Commit/Uncommit only)
and publishes. Nothing waits for blogs; nothing is invoked by hand.

The old Sonnet pipeline / TFTT / mash-up steps are gone (2026-07-10) —
see git history for the pre-rewire version.

Usage:
    python scripts/nightly_run.py                 # full run
    python scripts/nightly_run.py --dry-run       # show plan, don't execute
    python scripts/nightly_run.py --skip-scraper  # skip scraper step
    python scripts/nightly_run.py --skip-claude   # mechanical steps only
"""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import ctypes
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
CLUES_DB = ROOT / "data" / "clues_master.db"
PYTHON_V2 = str(ROOT / ".venv" / "Scripts" / "python.exe")
PYTHON_SCRAPER = PYTHON_V2
SCRAPER_SCRIPT = str(ROOT / "scraper" / "orchestrator" / "puzzle_scraper.py")
CASCADE_SCRIPT = str(ROOT / "scripts" / "nightly_cascade.py")
CLAUDE_EXE = r"C:\Users\shute\.local\bin\claude.exe"
# Pin the headless model: the CLI otherwise inherits the user's saved default,
# which changes whenever they /model in an interactive session (2026-07-14).
CLAUDE_MODEL = "claude-fable-5"
PROMPT_DIR = ROOT / "scripts" / "prompts"
LOG_DIR = ROOT / "logs"

# Scrape every night: all five (the corpus). Cascade + prefill: SERVING papers
# only (the publish-first stock) — see scripts/nightly_cascade.py.
# Independent dropped 2026-11-30 (user): its digital edition has carried no
# crosswords since 2026-11-01, and it is not a served paper.
SCRAPE_SOURCES = ["telegraph", "dailymail", "times", "guardian"]


# The per-puzzle chains run in parallel threads; each writes its output as one
# block under this lock so two puzzles' lines never interleave in the log.
_LOG_LOCK = threading.RLock()


def log(msg):
    ts = time.strftime("%H:%M:%S")
    # Replace chars that Windows cp1252 can't encode
    safe_msg = str(msg).encode('cp1252', errors='replace').decode('cp1252')
    with _LOG_LOCK:
        print(f"[{ts}] {safe_msg}", flush=True)


_JOB = None   # kept open for the life of the process; see _children_die_with_me


def _children_die_with_me():
    """Put this process in a Windows job that kills every process in it when the
    job's last handle closes — i.e. when nightly_run.py exits or is killed.
    Children (run_prefill.py, claude.exe, cascades) inherit the job, so killing
    the nightly kills its chains. 2026-11-13: killing nightly_run.py by PID left
    an orphan run_prefill.py running a duplicate Guardian chain. Never fatal."""
    global _JOB
    if os.name != "nt":
        return
    try:
        from ctypes import wintypes

        class _BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                        ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class _IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class _EXT(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", _BASIC), ("IoInfo", _IO),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                                ctypes.c_void_p, wintypes.DWORD]
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

        job = k32.CreateJobObjectW(None, None)
        if not job:
            raise OSError(ctypes.get_last_error())
        info = _EXT()
        info.BasicLimitInformation.LimitFlags = 0x2000   # KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info),
                                           ctypes.sizeof(info)):
            raise OSError(ctypes.get_last_error())
        if not k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()):
            raise OSError(ctypes.get_last_error())
        _JOB = job
    except Exception as e:
        log(f"  (could not tie child processes to this run: {e} — continuing)")


def uk_now():
    """The time in the UK (GMT, or BST from 01:00 UTC on the last Sunday of March
    to 01:00 UTC on the last Sunday of October), whatever zone the laptop is in.

    The puzzles are dated in UK days, so "today" must be the UK day. On 2026-11-01
    the laptop was on a ship in Atlantic Standard Time (UTC-4): the run fired at
    20:05 local = 00:05 UK, took the LOCAL date, re-ran 11-01 and never cascaded
    11-02. Computed by hand because the venv has no tzdata for zoneinfo."""
    utc = datetime.now(timezone.utc)

    def last_sunday_0100(month):
        last_day = datetime(utc.year, month + 1, 1, 1, tzinfo=timezone.utc) - timedelta(days=1)
        return last_day - timedelta(days=(last_day.weekday() + 1) % 7)

    in_bst = last_sunday_0100(3) <= utc < last_sunday_0100(10)
    return utc + timedelta(hours=1 if in_bst else 0)


def preflight(target_date):
    """Check the conditions the run depends on and say plainly, at the top of the
    log, if any is wrong. Never stops the run: a warning that is read beats a run
    that did not happen. Problems are prefixed '!!' so they stand out."""
    log("PRE-FLIGHT")

    # 1. Clock. The run uses the UK date; say so when the laptop's own date differs.
    local_now = datetime.now().astimezone()
    zone = local_now.tzname() or "?"
    offset = local_now.strftime("%z")
    uk = uk_now()
    if local_now.date().isoformat() != uk.date().isoformat():
        log(f"  !! Clock: laptop is on {zone} (UTC{offset}), its date is "
            f"{local_now.date()} but the UK date is {uk.date()}. Using the UK date.")
    elif offset not in ("+0000", "+0100"):
        log(f"  !! Clock: laptop is on {zone} (UTC{offset}), not UK time. Dates agree "
            f"right now ({uk.date()}), and the run always uses the UK date.")
    else:
        log(f"  Clock: OK ({zone}, UTC{offset}); UK date {uk.date()}")
    if target_date != uk.date().isoformat():
        log(f"  Target date {target_date} was given by hand (UK date is {uk.date()}).")

    # 2. Power. A laptop on battery can die mid-run (2026-10-30 it slept and the
    # run never happened). This cannot catch a run that never started; it warns
    # when this one is at risk.
    class _SPS(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                    ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
    try:
        sps = _SPS()
        ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(sps))
        pct = "unknown" if sps.BatteryLifePercent == 255 else f"{sps.BatteryLifePercent}%"
        if sps.ACLineStatus == 1:
            log(f"  Power: OK (mains, battery {pct})")
        elif sps.ACLineStatus == 0:
            log(f"  !! Power: ON BATTERY ({pct}). Plug in, or the run may stop part-way.")
        else:
            log(f"  !! Power: mains status unknown (battery {pct})")
    except Exception as e:
        log(f"  !! Power: could not read ({e})")

    # 3. Network. Any HTTP answer, even an error page, means the site is reachable;
    # only a failure to connect counts as down.
    for name, url in [("telegraph", "https://www.telegraph.co.uk/"),
                      ("times", "https://www.thetimes.com/"),
                      ("guardian", "https://www.theguardian.com/")]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            urllib.request.urlopen(req, timeout=20).close()
            log(f"  Network: {name} reachable")
        except urllib.error.HTTPError as e:
            log(f"  Network: {name} reachable (HTTP {e.code})")
        except Exception as e:
            log(f"  !! Network: {name} UNREACHABLE ({e}). Its puzzle will not be scraped.")
    log("")


def run_scraper():
    """Scrape today's Telegraph and Daily Mail puzzles.

    puzzle_scraper.py's --only flag takes a single source, so we invoke
    it once per source. Failure of one source doesn't stop the other.
    """
    overall_ok = True
    for source in SCRAPE_SOURCES:
        log(f"Step 1: Scraping {source}...")
        try:
            # --no-email: the scraper's own per-paper email is replaced by the ONE
            # summary this script sends at the end (send_summary, user 2026-11-06).
            result = subprocess.run(
                [PYTHON_SCRAPER, SCRAPER_SCRIPT, "--only", source, "--no-email"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=1800,
            )
        except subprocess.TimeoutExpired:
            log(f"  {source} scraper TIMEOUT (30 min) — continuing")
            overall_ok = False
            continue
        except Exception as e:
            log(f"  {source} scraper ERROR: {e} — continuing")
            overall_ok = False
            continue

        if result.returncode != 0:
            log(f"  {source} scraper failed (exit {result.returncode})")
            if result.stderr:
                log(f"  stderr: {result.stderr[-500:]}")
            overall_ok = False
            continue

        # Show summary lines from output
        for line in (result.stdout or "").splitlines():
            if any(k in line.lower() for k in
                   ("clues", "saved", "skip", "indexing", "submitted", "err ")):
                log(f"  {line.strip()}")
        log(f"  {source} scraper completed")
    return overall_ok


def run_prize_toughie_ingest():
    """Ingest the newest scraped Telegraph Prize Toughie into the `clues` table.

    The main scraper downloads the Sunday Prize Toughie JSON, but its promote-to-`clues`
    step is broken for embargoed prizes (it demands an `explanation` that is never scraped),
    so the puzzle was silently left un-ingested until run by hand. This wires the standalone
    ingest (scripts/ingest_prize_toughie.py --commit) into the nightly. It is IDEMPOTENT —
    "ALREADY PRESENT, nothing to do" and exit 0 when the newest puzzle is already in the DB —
    so it is safe every night and only writes when a fresh Sunday puzzle has appeared.
    Never fails the nightly."""
    log("Step 1b: Ingest Telegraph Prize Toughie (newest JSON, --commit)...")
    try:
        result = subprocess.run(
            [PYTHON_V2, "-m", "scripts.ingest_prize_toughie", "--commit"],
            cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=120,
        )
    except Exception as e:
        log(f"  Prize Toughie ingest ERROR: {e} — continuing")
        return
    for line in (result.stdout or "").strip().splitlines():
        log(f"  {line}")
    if result.returncode != 0 and result.stderr:
        log(f"  stderr: {result.stderr[-300:]}")


def run_prize_fill(target_date):
    """Step 1c: fill the day's answerless prize grids (scripts/fill_prize_grids.py).
    Never fails the nightly — a grid it cannot fill is left for the morning, as before."""
    log("Step 1c: fill answerless prize grids (Claude, checked against the solution hash)...")
    try:
        result = subprocess.run(
            [PYTHON_V2, "-m", "scripts.fill_prize_grids", "--date", target_date],
            cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=7200,
        )
    except Exception as e:
        log(f"  Prize fill ERROR: {e} — continuing")
        return
    for line in (result.stdout or "").strip().splitlines():
        log(f"  {line}")
    if result.returncode != 0 and result.stderr:
        log(f"  stderr: {result.stderr[-300:]}")


def run_cascade(target_date):
    """Run the WFW cascade on today's serving-paper clues (nightly_cascade.py)."""
    log("Step 2: WFW cascade (serving papers, answerless clues skipped)...")
    try:
        result = subprocess.run(
            [PYTHON_V2, CASCADE_SCRIPT, "--date", target_date],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3600,
        )
    except subprocess.TimeoutExpired:
        log("  Cascade TIMEOUT (60 min)")
        return False
    except Exception as e:
        log(f"  Cascade ERROR: {e}")
        return False
    for line in (result.stdout or "").splitlines():
        log(f"  {line.strip()}")
    if result.returncode != 0:
        log(f"  Cascade failed (exit {result.returncode})")
        if result.stderr:
            log(f"  stderr: {result.stderr[-500:]}")
        return False
    return True


def todays_puzzles(target_date):
    """[(source, pnum, blank_answers, n_clues)] for the day's serving papers."""
    sys.path.insert(0, str(ROOT))
    from web.serving import SERVED_SOURCES
    try:
        conn = sqlite3.connect(str(CLUES_DB))
        ph = ",".join("?" for _ in SERVED_SOURCES)
        rows = conn.execute(
            "SELECT source, puzzle_number, SUM(answer IS NULL OR answer = ''), COUNT(*) "
            "FROM clues WHERE source IN (%s) AND publication_date = ? "
            "GROUP BY source, puzzle_number ORDER BY source, puzzle_number" % ph,
            (*SERVED_SOURCES, target_date)).fetchall()
        conn.close()
        return rows
    except Exception as e:
        log(f"  could not list {target_date}'s puzzles: {e}")
        return []


# USAGE (user, 2026-11-15 Sunday; 2026-11-17 every day). On 11-15 four parallel
# Claude chains used up the 5-hour subscription window by 01:13, and on 11-17 the
# 00:30 run alone used it all, so the 02:30 catch-up hit the limit at once. Hence:
#  - a puzzle whose chain reached READY tonight is NOT re-run by a catch-up (marker
#    below) - every day, not only Sundays;
#  - the day's answered puzzles share ONE chain (one Claude session per step for
#    all of them): one session per puzzle used ~4x the old usage (11-13..11-17);
#  - Sundays: the Prize Toughie runs after the other chains finish, and a 05:45
#    catch-up (CrypticSolver_NightlyRun_SundayLate) picks up whatever the limit
#    stopped, after the window resets.
CHAIN_DONE_DIR = ROOT / "logs" / "chain_done"


def is_sunday(target_date):
    return date.fromisoformat(target_date).weekday() == 6


def is_prize_toughie(source, pnum):
    # Sunday Telegraph puzzles: Prize Cryptic numbered in the thousands (3395),
    # Prize Toughie in the hundreds (251).
    return source == "telegraph" and str(pnum).isdigit() and int(pnum) < 1000


def _chain_marker(target_date, source, pnum):
    return CHAIN_DONE_DIR / f"{target_date}_{source}_{pnum}"


def run_puzzle_chain(puzzles, steps, dry_run, cascade):
    """The whole Claude chain for a GROUP of puzzles via scripts/run_prefill.py
    --puzzles: prefill, pass review (one Claude session each for the whole group),
    double-definition usage phrases, clue-page prose. Each Claude session strips
    ANTHROPIC_API_KEY (subscription billing) inside run_prefill.py. A puzzle already
    READY tonight (marker) is dropped from the group. A failure is recorded for the
    summary email and never stops another group."""
    target_date = _RUN.get("target_date")
    todo = []
    for source, pnum in puzzles:
        if target_date and not dry_run and _chain_marker(target_date, source, pnum).exists():
            log(f"--- {source} {pnum}: already READY earlier tonight - not re-run")
        else:
            todo.append((source, pnum))
    if not todo:
        return
    label = ", ".join(f"{s} {p}" for s, p in todo)
    name = f"Steps 3-6 {label}"
    log(f"--- {label}: STARTED prefill -> pass review -> usage phrases -> prose"
        + (" (one session per step for all of them)" if len(todo) > 1 else ""))
    cmd = [PYTHON_V2, str(ROOT / "scripts" / "run_prefill.py"),
           "--puzzles", ",".join(f"{s}:{p}" for s, p in todo)]
    if not cascade:
        cmd.append("--skip-cascade")         # Step 2 already cascaded it
    if dry_run:
        log(f"  [DRY RUN] Would run {' '.join(cmd[1:])}")
        return
    try:
        r = subprocess.run(cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=4 * 3600)
    except subprocess.TimeoutExpired:
        log(f"  {name} TIMEOUT (4h)")
        steps.append((name, False, "timeout"))
        return
    except Exception as e:
        log(f"  {name} ERROR: {e}")
        steps.append((name, False, str(e)[:120]))
        return
    out = (r.stdout or "").strip().splitlines()
    # run_prefill.py exits 0 when only a later step (review/phrases/prose) failed,
    # so read its own failure lines too — the email must not say OK over them.
    failed = [l for l in out if " failed (exit " in l or " ERROR: " in l]
    ok = r.returncode == 0 and not failed
    detail = "" if ok else (f"exit {r.returncode}" if r.returncode else failed[0].split("] ", 1)[-1][:120])
    steps.append((name, ok, detail))
    if ok and target_date:
        try:
            CHAIN_DONE_DIR.mkdir(parents=True, exist_ok=True)
            for source, pnum in todo:
                _chain_marker(target_date, source, pnum).touch()
        except Exception as e:
            log(f"  could not write chain marker: {e}")
    with _LOG_LOCK:      # one block per group; the chains finish in any order
        log("")
        log(f"--- {label}: output")
        for line in out:
            log(f"  {line}")
        if r.returncode != 0:
            for line in (r.stderr or "").strip().splitlines()[-15:]:
                log(f"  stderr: {line}")
        log(f"--- {label}: {'done - READY TO REVIEW' if ok else 'FINISHED WITH A FAILURE'}")


def _chain_thread(puzzles, steps, dry_run):
    """Thread body: one group's chain. Any unexpected error is recorded so the
    email cannot report OK for puzzles whose thread died."""
    try:
        run_puzzle_chain(puzzles, steps, dry_run, cascade=False)
    except Exception as e:
        label = ", ".join(f"{s} {p}" for s, p in puzzles)
        log(f"--- {label}: thread ERROR: {e}")
        steps.append((f"Steps 3-6 {label}", False, str(e)[:120]))


def _run_logged(label, cmd, timeout):
    """Run one publish sub-step, log its output, return (ok, last line)."""
    try:
        r = subprocess.run(cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        log(f"  {label} TIMEOUT ({timeout // 60} min)")
        return False, "timeout"
    except Exception as e:
        log(f"  {label} ERROR: {e}")
        return False, str(e)[:120]
    out = (r.stdout or "").strip().splitlines()
    for line in out:
        log(f"  {line}")
    if r.returncode != 0:
        for line in (r.stderr or "").strip().splitlines()[-10:]:
            log(f"  stderr: {line}")
    return r.returncode == 0, (out[-1] if out else (r.stderr or "").strip()[:120])


def run_publish(target_date, steps, dry_run):
    """Step 7: auto-approve the day's prefilled readings + prose (scripts/auto_approve.py,
    the user's own Approve-all and prose tick). Step 8: deploy the databases
    (scripts/auto_deploy.py, the dashboard's DB deploy, headless, with a once-a-night
    rollback snapshot), then IndexNow exactly as the dashboard deploy does — the puzzle
    walk announces only puzzles whose EVERY clue is served, so a puzzle still holding a
    fail waits for the user's own morning deploy."""
    log("")
    log("Step 7: auto-approve prefilled readings + prose (user, 2026-11-14)...")
    cmd = [PYTHON_V2, str(ROOT / "scripts" / "auto_approve.py"), "--date", target_date]
    if dry_run:
        cmd.append("--dry-run")
    ok, last = _run_logged("auto-approve", cmd, 1800)
    steps.append(("Step 7 auto-approve", ok, "" if ok else last))

    log("")
    log("Step 8: deploy databases + IndexNow...")
    if dry_run:
        log("  [DRY RUN] Would run scripts/auto_deploy.py, then indexnow_notify.py "
            "(--max-seconds 420, then --evergreen)")
        return
    ok, last = _run_logged("deploy", [PYTHON_V2, str(ROOT / "scripts" / "auto_deploy.py"),
                                      "--label", f"nightly {target_date}"], 2400)
    steps.append(("Step 8 deploy", ok, "" if ok else last))
    if not ok:
        log("  deploy failed — IndexNow skipped (nothing new is live).")
        return
    notify = str(ROOT / "scripts" / "indexnow_notify.py")
    ok, last = _run_logged("IndexNow", [PYTHON_V2, notify, "--max-seconds", "420"], 600)
    steps.append(("Step 8 IndexNow", ok, "" if ok else last))
    ok, last = _run_logged("IndexNow evergreen", [PYTHON_V2, notify, "--evergreen"], 180)
    steps.append(("Step 8 IndexNow evergreen", ok, "" if ok else last))
    run_youtube(target_date, steps)


def run_youtube(target_date, steps):
    """Step 9 (user, 2026-11-30): upload the day's main YouTube videos overnight — the
    dashboard's "Upload YouTube videos" job, public; never the Short or the reel (those
    are other scripts). youtube_upload.py's own sweep decides what is filmable: only
    FULLY served puzzles published today, never one already in the ledger, so the
    02:30 catch-up re-running this is a no-op for anything done.

    NO HOLD (user, 2026-12-02). The please-check hold (11-30) held every puzzle with a
    please-check clue, and nothing ever releases one, so on 12-02 all three videos sat
    waiting with nothing for the user to fix. User: "the whole idea was for it to go
    up overnight". Never reintroduce a hold that needs a click to release."""
    log("")
    log("Step 9: YouTube main videos (public)...")
    if target_date != date.today().isoformat():
        # youtube_upload films TODAY's puzzles only (its age guard). A catch-up for
        # another date must not film today's instead.
        log(f"  skipped: run is for {target_date}, not today ({date.today()}).")
        return
    cmd = [PYTHON_V2, "-u", str(ROOT / "scripts" / "youtube_upload.py"),
           "--privacy", "public", "--sources", "telegraph,times,guardian"]
    ok, last = _run_logged("YouTube", cmd, 5400)
    steps.append(("Step 9 YouTube", ok, "" if ok else last))


def run_cascade_puzzle(source, pnum):
    """Cascade ONE puzzle (a prize grid just filled by Step 1c). Run here, one
    puzzle at a time, rather than inside each parallel chain, so two cascades
    never write the databases at once."""
    log(f"  cascade {source} {pnum} (newly filled prize grid)...")
    try:
        r = subprocess.run([PYTHON_V2, CASCADE_SCRIPT, "--source", source,
                            "--pnum", str(pnum)], cwd=str(ROOT), stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=3600)
    except subprocess.TimeoutExpired:
        log(f"  cascade {source} {pnum} TIMEOUT (60 min)")
        return False
    except Exception as e:
        log(f"  cascade {source} {pnum} ERROR: {e}")
        return False
    with _LOG_LOCK:
        for line in (r.stdout or "").splitlines():
            log(f"    {line.strip()}")
        if r.returncode != 0:
            log(f"  cascade {source} {pnum} failed (exit {r.returncode}): "
                f"{(r.stderr or '')[-300:]}")
    return r.returncode == 0


# ---------------------------------------------------------------------------
# ONE EMAIL A NIGHT (user, 2026-11-06): "all I want is one email at the end of
# the process that tells me in the subject whether all puzzles worked". Until
# then the scraper emailed once per paper, and the 02:00 catch-up run repeated
# all five — about ten a night. The scraper is now called with --no-email and
# this sends the only one.
#
# The SUBJECT is the verdict. "Worked" = every puzzle the schedule expects today
# is in the DB, the serving papers' clues all have answers, and every step of
# the run succeeded. Clues left for the morning walk are normal work, not a
# failure: they are counted in the body, not the subject.
#
# The 02:00 catch-up runs this same script. It sends only when the 00:05 run
# sent nothing for the date (it crashed, or never ran) or the verdict CHANGED —
# so a normal night is one email. The record is logs/nightly_email_<date>.txt.
# ---------------------------------------------------------------------------

def _summary(target_date, steps):
    """(subject, body) for the night."""
    sys.path.insert(0, str(ROOT / "scraper" / "orchestrator"))
    sys.path.insert(0, str(ROOT))
    import puzzle_scraper as ps
    from web.serving import SERVED_SOURCES

    day = date.fromisoformat(target_date)
    problems = []

    recon, found, expected = ps.reconcile(day)
    for label, status, detail in recon:
        if status != "OK":
            problems.append(f"{label} missing")

    conn = sqlite3.connect(str(CLUES_DB))
    try:
        ph = ",".join("?" for _ in SERVED_SOURCES)
        rows = conn.execute(
            "SELECT c.source, c.puzzle_number, COUNT(*), "
            "  SUM(c.answer IS NULL OR c.answer = ''), "
            "  SUM(s.status = 'pass'), SUM(s.status = 'pending'), "
            "  SUM(s.status = 'invalid'), SUM(s.status = 'continuation'), "
            "  SUM(s.status IS NULL OR s.status = 'fail') "
            "FROM clues c LEFT JOIN wfw_solve s ON s.clue_id = c.id "
            "WHERE c.publication_date = ? AND c.source IN (%s) "
            "GROUP BY c.source, c.puzzle_number ORDER BY c.source" % ph,
            (target_date, *SERVED_SOURCES)).fetchall()
        # NOT SERVED (user, 2026-12-01: "I have to search for the missing clues but
        # that is the entire purpose of it"). Every clue holding a puzzle back, named.
        # SAME rule as web/serving.puzzle_is_served: a pass, or an INVALID with a
        # reviewer comment. Anything else keeps the puzzle page and its video waiting.
        unserved = conn.execute(
            "SELECT c.source, c.puzzle_number, c.clue_number, c.direction, c.answer, "
            "  COALESCE(s.status, 'not done') "
            "FROM clues c LEFT JOIN wfw_solve s ON s.clue_id = c.id "
            "LEFT JOIN wfw_notes n ON n.clue_id = c.id "
            "WHERE c.publication_date = ? AND c.source IN (%s) "
            "  AND NOT (s.status = 'pass' OR (s.status = 'invalid' AND n.note IS NOT NULL "
            "           AND TRIM(n.note) != '')) "
            "ORDER BY c.source, c.puzzle_number, c.direction, "
            "  CAST(c.clue_number AS INTEGER)" % ph,
            (target_date, *SERVED_SOURCES)).fetchall()
    finally:
        conn.close()
    held_back = {}
    for src, pnum, num, direction, ans, status in unserved:
        held_back.setdefault((src, pnum), []).append(
            (f"{num}{(direction or '')[:1]}", (ans or "").upper(), status))

    puzzle_lines = []
    for src, pnum, n, no_ans, p, pend, inv, cont, fail in rows:
        if no_ans:
            problems.append(f"{src.title()} {pnum}: {no_ans} answers missing")
        puzzle_lines.append(
            f"  {src.title():10} {pnum:>6}  {n:>2} clues | pass {p or 0}, pending "
            f"{pend or 0}, invalid {inv or 0}, continuation {cont or 0}, "
            f"not done {fail or 0}" + (f" | {no_ans} WITHOUT ANSWERS" if no_ans else ""))

    for name, ok, detail in steps:
        if not ok:
            problems.append(f"{name} failed")

    # PLEASE CHECK (user, 2026-11-30): published overnight, but the night's judgement
    # could be wrong — overnight cryptic definitions, readings the pass review
    # corrected, anything the prefill flagged. Written by core.please_check.
    from core import please_check
    check = please_check.for_date(target_date)
    kind_label = {"cryptic_definition": "cryptic definition",
                  "review_corrected": "corrected by review", "unsure": "prefill unsure"}

    # VIDEO WAITING (user, 2026-12-07): youtube_upload will not film a puzzle with a
    # clue that has no approved prose — it would be SILENT in the video, and Times
    # 29719 went up that way on 12-07. Each such puzzle is in logs/youtube_waiting.json
    # and uploads by itself on the next run once the prose is there. Named here, every
    # clue, so the morning fix is obvious (written by scripts/youtube_upload.py).
    try:
        waiting = json.loads((LOG_DIR / "youtube_waiting.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        waiting = {}

    label = day.strftime("%a %d %b")
    if problems:
        subject = f"Nightly {label}: PROBLEM - " + "; ".join(problems)
        if len(subject) > 180:
            subject = subject[:177] + "..."
    else:
        subject = f"Nightly {label}: ALL {expected} PUZZLES OK"
    if held_back:
        # in the subject: e.g. "NOT SERVED Telegraph 31411 (4d)"
        # (more than 4 open clues → a count; the body lists every one)
        subject += " - NOT SERVED " + ", ".join(
            f"{s.title()} {p} ("
            + (" ".join(c for c, _, _ in cl) if len(cl) <= 4 else f"{len(cl)} clues")
            + ")"
            for (s, p), cl in held_back.items())
    if waiting:
        subject += " - VIDEO WAITING " + ", ".join(
            f"{e.get('source', '').title()} {e.get('number')} ("
            + (" ".join((g.get('label') or '').replace(' Across', 'a').replace(' Down', 'd')
                        for g in e.get('gaps', []))
               if len(e.get('gaps', [])) <= 4 else f"{len(e.get('gaps', []))} clues")
            + ")"
            for e in waiting.values())
    if check:
        subject += f" - {len(check)} to check"

    body = [f"Nightly run for {target_date}, finished "
            f"{uk_now().strftime('%H:%M')} UK time.", ""]
    if problems:
        body += ["PROBLEMS", "-" * 40] + [f"  {p}" for p in problems] + [""]
    if held_back:
        body += ["NOT SERVED - fix these in /hs (the puzzle page and its video "
                 "wait for them)", "-" * 40]
        for (s, p), cl in held_back.items():
            body.append(f"  {s.title()} {p}:")
            body += [f"      {c:5} {a:16} {st}" for c, a, st in cl]
        body.append("")
    if waiting:
        body += ["VIDEO NOT POSTED - these clues have no approved prose and would be "
                 "silent. Write or approve the prose in /hs; the video then uploads by "
                 "itself on the next run (or the dashboard YouTube button).", "-" * 40]
        for e in waiting.values():
            body.append(f"  {e.get('source', '').title()} {e.get('number')} "
                        f"(waiting since {(e.get('first_seen') or '')[:16]}):")
            for g in e.get("gaps", []):
                body.append(f"      {g.get('label', ''):10} {g.get('clue_text', '')}")
                body.append(f"      {'':10} {g.get('reason', '')}")
        body.append("")
    if check:
        body += ["PLEASE CHECK (published - the night could be wrong)", "-" * 40]
        for cid, e in check:
            body.append(f"  {e['source'].title()} {e['puzzle_number']} {e['clue']} "
                        f"{e['answer']} - {kind_label.get(e['kind'], e['kind'])}")
            if e.get("note"):
                body.append(f"      {e['note']}")
        body.append("")
    body += ["EXPECTED PUZZLES", "-" * 40]
    body += [f"  [{'+' if s == 'OK' else 'X'}] {lab:28} {d}" for lab, s, d in recon]
    body += [f"  {found}/{expected} captured", "", "SERVING PUZZLES", "-" * 40]
    body += puzzle_lines or ["  none in the DB for this date"]
    body += ["", "STEPS", "-" * 40]
    body += [f"  {'OK    ' if ok else 'FAILED'} {name}" + (f" - {d}" if d else "")
             for name, ok, d in steps]
    body += ["", f"Full log: logs\\nightly_{date.today().isoformat()}.log"]
    return subject, "\n".join(body)


def send_summary(target_date, steps, dry_run=False):
    """Build and send the night's one email (see the block comment above)."""
    log("")
    log("Summary email...")
    sys.path.insert(0, str(ROOT / "scraper" / "orchestrator"))   # notify, puzzle_scraper
    try:
        subject, body = _summary(target_date, steps)
    except Exception as e:
        subject = f"Nightly {target_date}: PROBLEM - summary could not be built"
        body = f"The run finished but building the summary failed: {e}\nSee the nightly log."
    log(f"  subject: {subject}")
    if dry_run:
        log("  [DRY RUN] not sent. Body:")
        for line in body.splitlines():
            log(f"    {line}")
        return
    sent_file = LOG_DIR / f"nightly_email_{target_date}.txt"
    if sent_file.exists() and sent_file.read_text(encoding="utf-8").strip() == subject:
        log("  same verdict already emailed for this date - not sending again")
        return
    from notify import _send_email
    if _send_email(subject, body):
        sent_file.write_text(subject + "\n", encoding="utf-8")
        log("  sent")
    else:
        log("  !! NOT sent (see the [notify] line above)")


def main():
    parser = argparse.ArgumentParser(description="Nightly publish-first chain")
    parser.add_argument("--dry-run", action="store_true", help="Show plan without executing")
    parser.add_argument("--date", type=str, default=None, help="Target date (YYYY-MM-DD), default: today")
    parser.add_argument("--skip-scraper", action="store_true", help="Skip scraper step")
    parser.add_argument("--skip-cascade", action="store_true", help="Skip cascade step")
    parser.add_argument("--skip-claude", action="store_true", help="Skip the Claude steps")
    parser.add_argument("--no-publish", action="store_true",
                        help="Skip Step 7 (auto-approve) and Step 8 (deploy + IndexNow)")
    args = parser.parse_args()

    # The UK date, never the laptop's: see uk_now().
    target_date = args.date or uk_now().date().isoformat()
    target_day = date.fromisoformat(target_date).strftime('%A')

    # Ensure log directory exists
    LOG_DIR.mkdir(exist_ok=True)
    # (name, ok, detail) per step, for the one summary email (send_summary).
    steps = []
    _RUN["target_date"], _RUN["steps"], _RUN["dry_run"] = target_date, steps, args.dry_run

    log("=" * 60)
    log(f"NIGHTLY RUN — {target_date} ({target_day})")
    log("=" * 60)
    preflight(target_date)
    _children_die_with_me()

    # Step 1: Scrape all five papers (corpus). Danword is opt-in inside
    # puzzle_scraper and NOT passed here — answerless prizes wait for the user.
    if not args.skip_scraper:
        if args.dry_run:
            log("[DRY RUN] Would scrape: " + ", ".join(SCRAPE_SOURCES))
        else:
            steps.append(("Step 1 scrape", run_scraper(), ""))

    # Step 1b: ingest the Sunday Prize Toughie (idempotent; only writes on a fresh one).
    # Runs regardless of --skip-scraper so a scraped-but-un-ingested puzzle still lands;
    # gated only by --dry-run.
    if args.dry_run:
        log("[DRY RUN] Would ingest newest Prize Toughie (scripts.ingest_prize_toughie --commit)")
    else:
        run_prize_toughie_ingest()

    # Step 2: WFW cascade — today's serving-paper clues through the engines.
    # Fast (1-4 min) and mechanical, so it stays one pass over the whole day.
    if not args.skip_cascade:
        if args.dry_run:
            log(f"[DRY RUN] Would cascade {target_date} (serving papers)")
        else:
            steps.append(("Step 2 cascade", run_cascade(target_date), ""))

    # Steps 3-6, EVERY PUZZLE IN PARALLEL (user, 2026-11-13: "the objective is to
    # have the puzzles ready for review as quickly as possible"). Each puzzle gets
    # its own full chain — prefill, pass review, usage phrases, prose — in its own
    # thread, so each is ready as soon as its own chain ends (11-12 sequential:
    # each puzzle took 15-27 min, so the third waited for the other two).
    #
    # The chain is scripts/run_prefill.py, the same one the puzzle page's
    # "Prefill now" button runs, so the button and the nightly are one code path.
    # Its order keeps the rule that PASS REVIEW RUNS AFTER PREFILL: a demoted clue
    # keeps the parse the engine claimed, so the morning walk shows what was said
    # and why it was held. Run before prefill, a demotion would put the clue in
    # prefill's work list and its reading would replace the evidence.
    #
    # Puzzles that still have blank answers (prize grids) go LAST, after Step 1c
    # fills them: that fill took 50 minutes on 2026-11-08 and must not hold back
    # the puzzles that already have answers.
    #
    # POST-PUBLISH DIAGNOSIS IS NOT RUN HERE (user, 2026-09-11): it was 37% of the
    # night's tokens and only improves future puzzles. It is on demand from the
    # dashboard (Diagnosis page -> scripts/run_diagnosis.py).
    if args.skip_claude:
        log("Step 1c + Steps 3-6 (Claude): SKIPPED (--skip-claude)")
    else:
        puzzles = todays_puzzles(target_date)
        answered = [(s, p) for s, p, blank, n in puzzles if blank == 0]
        prize = [(s, p) for s, p, blank, n in puzzles if blank > 0]
        log("")
        log(f"Steps 3-6, ONE chain for the answered puzzles: "
            f"{', '.join(f'{s} {p}' for s, p in answered) or 'none'}"
            + (f"; the filled prize grids get their own chain alongside: "
               f"{', '.join(f'{s} {p}' for s, p in prize)}" if prize else "")
            + "; chains already READY tonight are not re-run"
            + ("; SUNDAY: Prize Toughie runs last" if is_sunday(target_date) else ""))
        threads = []
        held = []

        def start_chain(group):
            if not group:
                return
            t = threading.Thread(target=_chain_thread,
                                 name="_".join(f"{s}{p}" for s, p in group),
                                 args=(list(group), steps, args.dry_run))
            t.start()
            threads.append(t)

        group = []
        for source, pnum in answered:
            # (a catch-up finds the Toughie already filled, so it is held here too)
            if is_sunday(target_date) and is_prize_toughie(source, pnum):
                held.append((source, pnum))
                continue
            group.append((source, pnum))
        start_chain(group)

        # Step 1c: fill today's answerless PRIZE grids with Claude, checked against
        # the puzzle's published solution hash (scripts/fill_prize_grids.py), so they
        # get the same chain as any other puzzle and are ready to check at 05:00
        # (user, 2026-10-11). An answer that cannot be checked stays blank.
        if prize:
            if args.dry_run:
                log(f"[DRY RUN] Would fill answerless prize grids for {target_date} "
                    f"(scripts.fill_prize_grids)")
            else:
                run_prize_fill(target_date)
            now = {(s, p): (blank, n) for s, p, blank, n in todays_puzzles(target_date)}
            filled = []
            for source, pnum in prize:
                blank, n = now.get((source, pnum), (0, 0))
                if n and blank == n and not args.dry_run:
                    log(f"  --- {source} {pnum}: still has no answers — skipped")
                    continue
                # Its newly filled clues have never been cascaded: cascade it here
                # (one at a time), then start its chain alongside the others.
                if args.dry_run:
                    log(f"[DRY RUN] Would cascade {source} {pnum}")
                else:
                    steps.append((f"Cascade {source} {pnum}",
                                  run_cascade_puzzle(source, pnum), ""))
                if is_sunday(target_date) and is_prize_toughie(source, pnum):
                    held.append((source, pnum))
                    log(f"  --- {source} {pnum}: Sunday - held until the other chains finish")
                    continue
                filled.append((source, pnum))
            start_chain(filled)              # the filled prize grids, one chain

        for t in threads:
            t.join()
        if held:                             # Sunday Prize Toughie, last
            start_chain(held)
            threads[-1].join()
        log("")
        log("All puzzle chains finished.")

    # Steps 7-8: PUBLISH (user, 2026-11-14). The user's morning check of pendings was
    # "has prose -> approve reading and prose", so the nightly now does it and serves
    # those clues straight away; the user fixes only the genuine fails. The user chose
    # to let the AI's new reference entries in unseen (option A) and approved the
    # overnight deploy — reversing 2026-09-28 "serving waits for review" and the
    # 2026-10-15 stop of the auto-deploy.
    if args.no_publish:
        log("")
        log("Steps 7-8 (auto-approve, deploy): SKIPPED (--no-publish)")
    else:
        run_publish(target_date, steps, args.dry_run)

    send_summary(target_date, steps, args.dry_run)

    log("")
    log("=" * 60)
    log("NIGHTLY RUN COMPLETE")
    log("=" * 60)


# What main() has done so far, so a crash can still send the night's email.
_RUN = {}


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL ERROR: {e}")
        import traceback
        for line in traceback.format_exc().splitlines():
            log(f"  {line}")
        if _RUN.get("target_date"):
            _RUN["steps"].append(("Run CRASHED", False, str(e)[:150]))
            try:
                send_summary(_RUN["target_date"], _RUN["steps"], _RUN["dry_run"])
            except Exception as e2:
                log(f"  summary email also failed: {e2}")
        sys.exit(1)
