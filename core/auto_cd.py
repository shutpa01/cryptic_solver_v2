"""File a whole-clue CRYPTIC DEFINITION overnight as a PENDING reading (never pass).

User decision 2026-11-30. Cryptic definitions were the commonest clue left blank by
the prefill (scripts/prompts/nightly_prefill.md said "not an /hs job: leave it blank"),
and the user's fix was always the same: click "Cryptic definition" on /hs, after which
the prose named the elements correctly at once. The user's words:

    "we're just going to wait a few hours for me to get up at 5 a.m. ... and then
    I'm going to just check or tick that thing anyway."

So the prefill files the CD itself. What it may NOT do is decide the verdict:

  * this module files status 'pending', solved_by 'cd' — the CD engine's own output
    (core/cryptic_definition_engine.py), exactly what /hscd computes before its
    click turns it into a pass;
  * scripts/auto_approve.py (nightly Step 7) promotes it ONLY when prose was drafted
    for it — the prose model must be able to explain the clue as a CD, the same
    evidence the user looked for — and then does what /hscd's click does
    (pass + freeze + the whole-clue definition into the reference DB);
  * every filing is written to core.please_check, so it is listed in the nightly
    email and its puzzle's video is held for the morning. The danger the user
    accepted with this: a CD has no letters to rebuild, so a clue with real wordplay
    mis-called a CD would not be caught mechanically. The list is the catch.

Differences from /hscd (core/wfw_web.py hscd_route), all deliberate:
  * no reference-DB write here (the prefill never writes it); the clue's own forced
    definition (wfw_forced_def) is enough for the CD engine to fire;
  * refuses user state instead of clearing it: an existing hand-solver assignment,
    any frozen solve, or a current PASS is left exactly as it is.
"""

from core import store


def file_pending_cd(clue_id, reason):
    """File clue `clue_id` as a pending cryptic definition. `reason` = one sentence on
    why the whole clue defines the answer (shown in the email). Returns
    {"ok": bool, "msg": str}."""
    reason = (reason or "").strip()
    if not reason:
        return {"ok": False, "msg": "clue %s: give a reason (why the whole clue "
                                    "defines the answer)" % clue_id}
    clue_id = int(clue_id)
    conn = store.connect()
    try:
        if store.get_hs_assignments(conn, clue_id):
            return {"ok": False, "msg": "clue %d already has hand-solver state "
                                        "— not touched" % clue_id}
        if store.is_frozen(conn, clue_id):
            return {"ok": False, "msg": "clue %d is frozen — not touched" % clue_id}
        row = conn.execute("SELECT status FROM wfw_solve WHERE clue_id = ?",
                           (clue_id,)).fetchone()
        if row is not None and row[0] == "pass":
            return {"ok": False, "msg": "clue %d is already a pass — not touched"
                                        % clue_id}
    finally:
        conn.close()

    from core import wfw_web, clue_overrides
    from core.cryptic_definition_engine import solve_cryptic_definition
    loaded = wfw_web._load_clue(clue_id)
    if loaded is None:
        return {"ok": False, "msg": "no clue %d" % clue_id}
    clue_text, answer, _src, _pnum, direction, enumeration, _cnum = loaded
    if not (answer or "").strip():
        return {"ok": False, "msg": "clue %d has no answer" % clue_id}
    answer = wfw_web.enum_space(answer, enumeration)
    ctx = wfw_web.build_wfw_atom_context(clue_text, answer, direction=direction)
    # Exactly the string /hscd pins: the CD engine tests defines(<space-joined word
    # tokens>, answer), so punctuation cannot make the match miss.
    whole = " ".join(t.text for t in ctx.clue_tokens if t.kind == "word")

    conn = store.connect()
    try:
        store.set_forced_definition(conn, clue_id, whole)
    finally:
        conn.close()
    w = clue_overrides.apply_forced_overrides(wfw_web.batch_wiring(), clue_id)
    cp = solve_cryptic_definition(ctx, w["defines"], comment=w.get("cd_comment"))
    if cp is None or cp.operation != "cd":
        return {"ok": False, "msg": "clue %d did not build as a CD" % clue_id}
    cp.solved_by = "cd"
    cp.status = "pending"                     # never pass: Step 7 decides, on prose
    cp.warnings = list(cp.warnings or []) + [
        "overnight cryptic definition — on the please-check list (%s)" % reason]
    conn = store.connect()
    try:
        store.save_parse(conn, clue_id, cp, ctx)
        conn.commit()
    finally:
        conn.close()

    from core import please_check
    please_check.add(clue_id, "cryptic_definition", reason)
    return {"ok": True, "msg": "filed PENDING cryptic definition for clue %d" % clue_id}


def promote_cd(clue_id):
    """Nightly Step 7, for a pending CD whose prose was drafted: what the user's /hscd
    click does — whole-clue definition into the reference DB, pass, freeze. Returns
    (ok, msg)."""
    clue_id = int(clue_id)
    from core import wfw_web, admin_db
    loaded = wfw_web._load_clue(clue_id)
    if loaded is None:
        return False, "no clue"
    clue_text, answer, _src, _pnum, direction, enumeration, _cnum = loaded
    answer = wfw_web.enum_space(answer, enumeration)
    conn = store.connect()
    try:
        row = conn.execute("SELECT status, solved_by FROM wfw_solve WHERE clue_id = ?",
                           (clue_id,)).fetchone()
        if row is None or row[0] != "pending" or row[1] != "cd":
            return False, "not a pending CD (%s)" % (tuple(row) if row else "no parse")
        forced = conn.execute("SELECT text FROM wfw_forced_def WHERE clue_id = ?",
                              (clue_id,)).fetchone()
    finally:
        conn.close()
    whole = forced[0] if forced else None
    addmsg = admin_db.add_definition(whole, answer) if whole else "no forced definition"
    conn = store.connect()
    try:
        store.set_status(conn, clue_id, "pass")
        store.set_frozen(conn, clue_id)
        conn.commit()
    finally:
        conn.close()
    wfw_web._capture_signature_review(clue_id, "pass")
    return True, "cryptic definition passed (%s)" % addmsg
