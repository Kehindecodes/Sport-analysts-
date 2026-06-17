"""
World Cup headline-pick selector  (IMPLEMENTATION_PLAN §5, Phase 5)
==================================================================

MODEL picks (not agent picks): given the full market set the engine derived for
a fixture, choose the single highest-confidence headline bet — or "NO BET" when
nothing clears the confidence floor.

Guardrails baked in (plan §5 + §7.5):
- Only the four sanctioned WC markets are eligible: Total Goals, Asian Handicap,
  First-Half result. Player props are NEVER emitted (the agent flags them HIGH RISK).
- **BTTS is deliberately NOT eligible as a headline** while its live calibration
  sits in the uninformative 48-55% band (plan §7.5). The probability is still
  surfaced for the agent; it just cannot be the model's pick yet. Flip
  `BTTS_HEADLINE_ENABLED` once the live tracker shows BTTS leaving that band.
- A minimum-confidence floor, raised in knockouts (sharper markets).

Confidence == calibrated model probability. When odds become available, switch
the criterion from raw confidence to edge = model_prob - implied_prob; the
`select_pick` signature already leaves room for that (see TODO).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

# ⚠ UNFITTED GUESSES — TODO(Phase 7): tune these floors against held-out results.
#   They are not derived from data; they only stop the selector emitting a
#   coin-flip as a "pick" before calibration exists.
MIN_CONFIDENCE_FLOOR = 0.58        # group stage
KNOCKOUT_CONFIDENCE_FLOOR = 0.62   # knockouts: sharper markets, raise the bar

# BTTS stays off the headline menu until the live tracker says it is informative.
BTTS_HEADLINE_ENABLED = False


def _candidates(pred: Dict) -> List[Tuple[str, float]]:
    """Build (pick_string, confidence) candidates from a match_probabilities dict.
    `pred` is the engine's output; `team_a` is the home axis."""
    home, away = pred["team_a"], pred["team_b"]
    p_h, p_d, p_a = pred["p_a_win"], pred["p_draw"], pred["p_b_win"]
    cands: List[Tuple[str, float]] = []

    # --- Total Goals (2.5 line) -------------------------------------------------
    ou = pred["total_goals_lines"][2.5]
    if ou["over"] >= ou["under"]:
        cands.append(("Over 2.5 Goals", ou["over"]))
    else:
        cands.append(("Under 2.5 Goals", ou["under"]))

    # --- Asian Handicap (half lines, no push) ----------------------------------
    # Favourite -0.5 cover == their straight win prob; underdog +0.5 == win+draw.
    if p_h >= p_a:
        cands.append((f"{home} -0.5 AH", p_h))
        cands.append((f"{away} +0.5 AH", p_a + p_d))
    else:
        cands.append((f"{away} -0.5 AH", p_a))
        cands.append((f"{home} +0.5 AH", p_h + p_d))

    # --- First-Half result ------------------------------------------------------
    fh = pred["first_half"]
    fh_options = [
        (f"First Half {home} Win", fh["home"]),
        ("First Half Draw", fh["draw"]),
        (f"First Half {away} Win", fh["away"]),
    ]
    cands.append(max(fh_options, key=lambda kv: kv[1]))

    # --- BTTS (surfaced but gated off the headline for now) ---------------------
    if BTTS_HEADLINE_ENABLED:
        btts_yes = pred.get("btts_overlay", pred["btts"])
        if btts_yes >= 0.5:
            cands.append(("BTTS Yes", btts_yes))
        else:
            cands.append(("BTTS No", 1.0 - btts_yes))

    return cands


def select_pick(
    pred: Dict,
    knockout: bool = False,
    implied_probs: Optional[Dict[str, float]] = None,  # TODO(odds): edge mode
) -> Dict:
    """
    Choose the headline model pick for a fixture.

    Returns {model_pick, model_confidence, candidates} where `model_pick` is a
    human string the agent expects (e.g. "Under 2.5 Goals", "Brazil -0.5 AH",
    "First Half Draw") or "NO BET" if nothing clears the floor. `candidates`
    lists every considered (pick, confidence) for transparency.
    """
    floor = KNOCKOUT_CONFIDENCE_FLOOR if knockout else MIN_CONFIDENCE_FLOOR
    cands = _candidates(pred)
    best_pick, best_conf = max(cands, key=lambda kv: kv[1])

    if best_conf < floor:
        return {
            "model_pick": "NO BET",
            "model_confidence": round(float(best_conf), 4),
            "candidates": [
                {"pick": p, "confidence": round(float(c), 4)} for p, c in cands
            ],
        }
    return {
        "model_pick": best_pick,
        "model_confidence": round(float(best_conf), 4),
        "candidates": [
            {"pick": p, "confidence": round(float(c), 4)} for p, c in cands
        ],
    }
