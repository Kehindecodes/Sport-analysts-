"""
World Cup -> SCOUT_AI agent JSON  (IMPLEMENTATION_PLAN §6, Appendix B)
=====================================================================

Builds the EXACT payload shape the agent consumes. Keeps every legacy field
(`model_probabilities`, `player_props`, `assumed_lineups`) so the agent parser
never branches between club and World Cup mode, and adds the WC-specific
`expected_goals`, `markets`, and `tournament_context` blocks.

Rules (Appendix B):
- `player_props` is ALWAYS `[]` (international props are HIGH RISK).
- `assumed_lineups` is ALWAYS present (empty lists are fine).
- `match` is "Home vs Away".
"""

from __future__ import annotations

import copy
from typing import Dict, Optional

try:  # normal package import
    from src.models.wc_lambda_engine import WorldCupLambdaEngine, MatchContext
    from src.models.wc_select import select_pick
    from src.models.wc_context import (
        build_match_context, check_input_completeness, apply_tactical_read,
        load_profiles,
    )
    from src.models.wc_orchestrator import (
        TacticalResolution, resolution_from_read, build_dampening_source,
        low_block_activated,
    )
except ImportError:  # fallback when run from within src/models
    from wc_lambda_engine import WorldCupLambdaEngine, MatchContext
    from wc_select import select_pick
    from wc_context import (
        build_match_context, check_input_completeness, apply_tactical_read,
        load_profiles,
    )
    from wc_orchestrator import (
        TacticalResolution, resolution_from_read, build_dampening_source,
        low_block_activated,
    )


def _r(x: float, n: int = 4) -> float:
    return round(float(x), n)


def _asian_handicap_block(p_h: float, p_d: float, p_a: float) -> Dict:
    """Standard half/whole AH cover probs derived from the 1X2 triplet.

    - home -0.5 cover  == P(home win)                       (push impossible)
    - home  0  cover   == P(home win) / (P(home)+P(away))   (draw is a push, refunded)
    - away +0.5 cover  == P(away win) + P(draw)             (== P(home does not win)
    These are internally consistent by construction (see plan §4 acceptance)."""
    no_push = p_h + p_a
    home_0 = (p_h / no_push) if no_push > 0 else 0.5
    return {
        "home_0": {"cover": _r(home_0)},
        "home_minus_0_5": {"cover": _r(p_h)},
        "away_plus_0_5": {"cover": _r(p_a + p_d)},
    }


def build_agent_payload(
    engine: WorldCupLambdaEngine,
    home: str,
    away: str,
    *,
    neutral: bool = True,
    host: Optional[str] = None,
    knockout: bool = False,
    ctx: Optional[MatchContext] = None,
    auto_context: bool = True,
    stage: str = "group_1",
    home_needs: Optional[str] = None,
    away_needs: Optional[str] = None,
    dead_rubber: bool = False,
    profiles: Optional[Dict] = None,
    tactical_read: Optional[Dict] = None,
    expect_tactical_read: bool = False,
    resolution: Optional["TacticalResolution"] = None,
    degraded: bool = False,
) -> Dict:
    """Produce the Appendix-B agent payload for one fixture. `team_a==home` is
    the home axis of the score matrix. When `ctx` is None and `auto_context` is
    True the Phase 2.3 factory derives context from the curated team profiles,
    so the agent contract gets the Phase 2.5 features without the caller having
    to supply flags.

    Pass `profiles` (from `wc_predict.build_data_profiles`) so the Task 8.3
    input-completeness guard can tell computed form from defaulted form; without
    it the file profiles are used and any defaulted-form side surfaces an
    `input_warnings` entry rather than silently shipping the base model.

    `tactical_read` is the agent's Pass-0 read (interface I.1): a confident read
    (confidence >= medium) DRIVES the MatchContext (and therefore every market); a
    low-confidence or absent read leaves the proxy-ladder context intact. The read is
    de-risked by confidence gating + `apply_tactical_read`'s clamps, so it feeds the
    model directly (the old advisory/shadow rollout mode has been removed).

    `resolution` (a `TacticalResolution` from `wc_orchestrator.resolve_tactical_read`)
    carries the real Pass-0 provenance — its three-way outcome, retry count and the
    degraded flag — so the `dampening_source` block (Task O.5) is exact. Absent it,
    provenance is synthesized from what drove the shipped ctx; pass `degraded=True`
    to tag a fallback whose Pass 0 hard-failed (Task O.4) as FAILED_fallback_proxy."""
    if ctx is None and auto_context:
        ctx = build_match_context(home, away, knockout=knockout, host=host, stage=stage)
    elif ctx is not None:
        ctx = copy.copy(ctx)  # never mutate a caller-supplied context

    # Agent->model overlay (I.2): a confident read overrides the proxy ladder; a
    # low-confidence/absent read leaves the proxy ctx intact (apply_tactical_read
    # decides, gating on confidence).
    tr_notes = []
    tr_applied = False
    if ctx is not None and tactical_read:
        ctx, tr_notes = apply_tactical_read(ctx, home, away, tactical_read)
        tr_applied = any("agent" in n for n in tr_notes)

    pred = engine.match_probabilities(home, away, neutral=neutral, host=host, ctx=ctx)
    p_h, p_d, p_a = pred["p_a_win"], pred["p_draw"], pred["p_b_win"]

    pick = select_pick(pred, knockout=knockout)

    gate = check_input_completeness(home, away, profiles)
    input_warnings = [f"ERROR: {e}" for e in gate["errors"]] + gate["warnings"]
    # Task I.5 no-silent-revert: when a read was EXPECTED (the agent integration is
    # active for this fixture) but arrived missing/empty, surface it loudly rather
    # than quietly falling through to the base numbers. The default no-agent path
    # (expect_tactical_read=False) stays clean — the tactical_read block's
    # `provided: false` is the structured signal there.
    if expect_tactical_read and not tactical_read:
        input_warnings = list(input_warnings) + [
            "ERROR: tactical_read expected but missing/empty (fell back to proxy ladder)"]

    tg = pred["total_goals_lines"]
    fh = pred["first_half"]
    btts_yes = pred.get("btts_overlay", pred["btts"])

    # Build the agent-interface audit block (I.2 provenance).
    tactical_block = _tactical_read_block(
        engine, home, away, neutral, host, knockout, ctx,
        tactical_read, tr_applied, tr_notes)

    # Task O.5: dampening_source provenance — REQUIRED on every prediction. Records
    # which tier set the low-block / form input so any dampened number is traceable
    # and the Task 7.5 tracker can stratify hit-rate by source. The `resolution`
    # (from the orchestrator's resolve_tactical_read) is preferred; absent it we
    # synthesize one from what actually drove the SHIPPED ctx.
    if resolution is None:
        if degraded:
            resolution = resolution_from_read(None, degraded=True)
        elif tr_applied:
            resolution = resolution_from_read(tactical_read)
        else:
            resolution = resolution_from_read(None)  # proxy ladder by design
    damp_source = _dampening_source(
        engine, home, away, neutral, host, ctx, pred, resolution, profiles)
    # Surface a degraded fallback LOUDLY in input_warnings too (Task O.4), not just
    # in the provenance block, so a reader scanning warnings can't miss it.
    if resolution.degraded:
        input_warnings = list(input_warnings) + [
            "ERROR: tactical_read hard-failed; degraded to proxy ladder "
            "(dampening_source.low_block=FAILED_fallback_proxy)"]

    return {
        "match": f"{home} vs {away}",
        "model_pick": pick["model_pick"],
        "model_confidence": pick["model_confidence"],
        "model_probabilities": {
            "home_win": _r(p_h),
            "draw": _r(p_d),
            "away_win": _r(p_a),
        },
        "player_props": [],
        "assumed_lineups": {"home": [], "away": []},

        "expected_goals": {
            "home": _r(pred["lambda_a"], 3),
            "away": _r(pred["lambda_b"], 3),
        },
        "markets": {
            "total_goals": {
                "line_2_5": {"over": _r(tg[2.5]["over"]), "under": _r(tg[2.5]["under"])},
                "line_3_5": {"over": _r(tg[3.5]["over"]), "under": _r(tg[3.5]["under"])},
            },
            "asian_handicap": _asian_handicap_block(p_h, p_d, p_a),
            "btts": {"yes": _r(btts_yes), "no": _r(1.0 - btts_yes)},
            "first_half": {
                "home": _r(fh["home"]),
                "draw": _r(fh["draw"]),
                "away": _r(fh["away"]),
            },
        },
        "tournament_context": {
            "stage": stage,
            "home_needs": home_needs,
            "away_needs": away_needs,
            "dead_rubber": bool(dead_rubber),
        },
        # Task 8.3: empty when every correction input resolved from real data; a
        # populated list (ERROR-prefixed for hard-gated seeded blocks) means the
        # fixture would otherwise have silently run as the base model.
        "input_warnings": input_warnings,
        # Agent->model interface audit (I.2 provenance).
        "tactical_read": tactical_block,
        # Task O.5: which tier produced each dampening input (REQUIRED on every
        # prediction). Surfaced here AND echoed in the SCOUT_AI audit line.
        "dampening_source": damp_source,
    }


def _dampening_source(
    engine: WorldCupLambdaEngine, home: str, away: str, neutral: bool,
    host: Optional[str], ctx: Optional[MatchContext], pred: Dict,
    resolution: "TacticalResolution", profiles: Optional[Dict],
) -> Dict:
    """Assemble the Task O.5 `dampening_source` block for the shipped prediction.

    Picks the underdog from the model's own win probabilities (the favourite has the
    higher win prob — the side whose λ the low-block dampener cuts), checks whether
    the Term-1 dampener actually fired, and reads each side's form provenance from
    the profiles dict (computed-from-results vs defaulted; seeded low block)."""
    if ctx is None:
        return {
            "low_block": "default_open", "form": "default_neutral",
            "low_block_likelihood": 0.0, "activated": False, "form_vetoed": False,
            "outcome": resolution.outcome.value, "pass0_attempts": resolution.attempts,
            "degraded": resolution.degraded,
        }
    profiles = profiles if profiles is not None else load_profiles()
    pmap = profiles.get("profiles", {})

    def _src(team: str) -> "tuple[str, bool]":
        p = pmap.get(team, {})
        form_source = p.get("form_source", "defaulted")
        seeded = bool(p.get("low_block_seeded", p.get("low_block", False)))
        return form_source, seeded

    fs_h, seed_h = _src(home)
    fs_a, seed_a = _src(away)
    underdog_is_home = pred["p_a_win"] < pred["p_b_win"]
    activated = low_block_activated(engine, home, away, ctx, neutral, host)
    return build_dampening_source(
        ctx, resolution, underdog_is_home=underdog_is_home, activated=activated,
        form_source_home=fs_h, form_source_away=fs_a,
        form_seeded_home=seed_h, form_seeded_away=seed_a)


def _tactical_read_block(
    engine: WorldCupLambdaEngine, home: str, away: str, neutral: bool,
    host: Optional[str], knockout: bool, ctx: Optional[MatchContext],
    tactical_read: Optional[Dict], applied: bool, notes,
) -> Dict:
    """Provenance block for the agent interface.

    `low_block_source` shows the owner of each side's flag ({computed,
    seed_coldstart, default_open, agent} — Task I.2); `applied` is whether a
    confident read actually drove the shipped context."""
    return {
        "provided": bool(tactical_read),
        "applied": bool(applied),
        "confidence": (str(tactical_read.get("confidence")).lower()
                       if tactical_read else None),
        "sources": (tactical_read.get("sources") if tactical_read else None),
        "notes": list(notes),
        "low_block_source": {
            "home": ctx.low_block_source_a if ctx else "default_open",
            "away": ctx.low_block_source_b if ctx else "default_open",
        },
    }
