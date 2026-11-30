"""The nightly pass review's CORRECTION — file its own reading for a clue it just demoted.

User 2026-11-30: "the review picks up precisely what is wrong ... So if that review can
pick it up precisely, then why can't it just correct it?"

core.pass_review.demote_to_pending stays the review's only way to move a verdict
(pass -> pending). This module adds the second half: re-file the corrected reading,
PENDING, through the very gate the prefill uses — and nothing more. It exists as a
guard, not a convenience: core.prefill_commit.file_pending_prefill does not check the
current verdict, so called on a live PASS it would replace it with a pending reading
and take a served clue off the site (found in testing, 2026-11-30). Here it refuses
unless the clue is exactly what a successful demotion leaves behind:

    status 'pending', solved_by an ENGINE (not manual/prefill/cd), published today.

Every call — filed or refused — is put on the please-check list, so the user's email
names the clue either way and its puzzle's video is held.
"""

from datetime import date

from core import store

_NOT_ENGINE = ("manual", "prefill", "cd")


def _demoted_engine_reading(clue_id, today=None):
    """None when `clue_id` is a demoted engine reading from today, else the reason not."""
    conn = store.connect()
    try:
        row = conn.execute(
            "SELECT s.status, COALESCE(s.solved_by, ''), c.publication_date "
            "FROM wfw_solve s JOIN clues c ON c.id = s.clue_id WHERE s.clue_id = ?",
            (clue_id,)).fetchone()
    finally:
        conn.close()
    if row is None:
        return "no stored solve"
    status, by, pub = row
    if status != "pending" or by in _NOT_ENGINE:
        return "status %s/%s is not a demoted engine pass — demote it first" % (status, by)
    if (pub or "")[:10] != (today or date.today().isoformat()):
        return "published %s, not today" % pub
    return None


def refile_corrected(clue_id, assignments, claim, today=None):
    """File `assignments` (the /hs payload) as the corrected PENDING reading of a clue the
    review has just demoted. `claim` = the failed claim, one line (for the email).
    Returns {"ok": bool, "msg": str}."""
    from core import please_check
    clue_id = int(clue_id)
    why_not = _demoted_engine_reading(clue_id, today)
    if why_not:
        please_check.add(clue_id, "review_corrected",
                         "%s -> NOT re-filed: %s" % (claim, why_not))
        return {"ok": False, "msg": "REFUSED %d: %s" % (clue_id, why_not)}
    from core.prefill_commit import file_pending_prefill
    r = file_pending_prefill(clue_id, assignments)
    please_check.add(clue_id, "review_corrected",
                     "%s -> %s" % (claim, "re-filed as a corrected reading" if r["ok"]
                                   else "NOT re-filed: %s" % r["msg"]))
    return r


def refile_as_cd(clue_id, reason, claim, today=None):
    """As refile_corrected, when the correct reading is a whole-clue cryptic definition."""
    from core import please_check
    clue_id = int(clue_id)
    why_not = _demoted_engine_reading(clue_id, today)
    if why_not:
        please_check.add(clue_id, "review_corrected",
                         "%s -> NOT re-filed: %s" % (claim, why_not))
        return {"ok": False, "msg": "REFUSED %d: %s" % (clue_id, why_not)}
    from core.auto_cd import file_pending_cd
    r = file_pending_cd(clue_id, reason)
    # file_pending_cd lists it as a cryptic definition; record the review's part too.
    please_check.add(clue_id, "review_corrected",
                     "%s -> %s" % (claim, "re-filed as a cryptic definition (%s)" % reason
                                   if r["ok"] else "NOT re-filed: %s" % r["msg"]))
    return r
