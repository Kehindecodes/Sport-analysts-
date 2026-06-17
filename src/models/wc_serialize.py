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

from typing import Dict, Optional

try:  # normal package import
    from src.models.wc_lambda_engine import WorldCupLambdaEngine, MatchContext
    from src.models.wc_select import select_pick
    from src.models.wc_context import build_match_context, check_input_completeness
except ImportError:  # fallback when run from within src/models
    from wc_lambda_engine import WorldCupLambdaEngine, MatchContext
    from wc_select import select_pick
    from wc_context import build_match_context, check_input_completeness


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
) -> Dict:
    """Produce the Appendix-B agent payload for one fixture. `team_a==home` is
    the home axis of the score matrix. When `ctx` is None and `auto_context` is
    True the Phase 2.3 factory derives context from the curated team profiles,
    so the agent contract gets the Phase 2.5 features without the caller having
    to supply flags.

    Pass `profiles` (from `wc_predict.build_data_profiles`) so the Task 8.3
    input-completeness guard can tell computed form from defaulted form; without
    it the file profiles are used and any defaulted-form side surfaces an
    `input_warnings` entry rather than silently shipping the base model."""
    if ctx is None and auto_context:
        ctx = build_match_context(home, away, knockout=knockout, host=host, stage=stage)
    pred = engine.match_probabilities(home, away, neutral=neutral, host=host, ctx=ctx)
    p_h, p_d, p_a = pred["p_a_win"], pred["p_draw"], pred["p_b_win"]

    pick = select_pick(pred, knockout=knockout)

    gate = check_input_completeness(home, away, profiles)
    input_warnings = [f"ERROR: {e}" for e in gate["errors"]] + gate["warnings"]

    tg = pred["total_goals_lines"]
    fh = pred["first_half"]
    btts_yes = pred.get("btts_overlay", pred["btts"])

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
    }
