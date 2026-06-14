"""
Joint tune of the λ-correction coefficients on the real 10 group games
======================================================================

LAMBDA_CORRECTIONS_PLAN "Calibration" step (build-order #3). Fits the six
correction coefficients JOINTLY (never term-by-term — they interact) against the
group games played so far, then re-scores every market so the tuned coefficients
can be compared to the unfitted seeds and the no-correction baseline.

Tuned coefficients (Term 2 + Term 3 + Term 1):
    gap_boost_threshold, gap_boost_coef, gap_boost_convexity,   (Term 2)
    form_weight,                                                (Term 3)
    low_block_fav_lambda_mult, draw_proneness_supremacy_compression  (Term 1)

Objective = weighted negative log-likelihood of the ACTUAL exact scoreline under
the Dixon-Coles matrix built WITH context. One principled objective that balances
every market at once — a calibrated total (O/U), a calibrated both-score split
(BTTS), the right modal score (Top-score) and the right winner (1X2) all raise
the likelihood of the observed score. Red-card / xG-defying games are
down-weighted exactly as in the validation report.

⚠ ANTI-OVERFIT: with only ~8 effective games and 6 parameters this is heavily
under-determined, so the objective is REGULARISED toward each term's NEUTRAL
(off) value — gap_boost_coef→0, form_weight→0, low_block_mult→1.0,
draw_compression→0. A term only moves away from neutral if the games clearly pay
for it (the plan's "wide bounds; drive any term to ~neutral if the data doesn't
support it"). The fitted numbers are therefore DIRECTIONAL evidence on N=10, not
production coefficients — they need confirmation on held-out future matchdays.

    python -m src.models.wc_tune_group_games
    python -m src.models.wc_tune_group_games --reg 3.0   # stronger shrink to neutral
"""

from __future__ import annotations

import argparse
import math
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson

try:
    from src.models.wc_lambda_engine import WorldCupLambdaEngine
    from src.models.wc_context import build_match_context
    from src.models.wc_validate_group_games import (
        prepare_data, walk_forward, DOWNWEIGHT_PAIRS, DOWNWEIGHT_FACTOR, METRIC_KEYS,
    )
except ImportError:  # running from within src/
    from wc_lambda_engine import WorldCupLambdaEngine
    from wc_context import build_match_context
    from wc_validate_group_games import (
        prepare_data, walk_forward, DOWNWEIGHT_PAIRS, DOWNWEIGHT_FACTOR, METRIC_KEYS,
    )

# (name, neutral/off value, lower, upper, regularisation scale). Bounds are wide;
# the neutral is where the regulariser pulls each term absent evidence.
# Refinement A: gap_boost_coef is CAPPED (upper 0.5, not 1.0) and tightly
# regularised (scale 0.15) so a single rout (Germany 7-1) cannot set it — Term 2's
# honest target is the expected total (~4), not the realised 8-goal scoreline.
PARAM_SPECS = [
    ("gap_boost_threshold",                  1.0, 0.5, 2.0, 0.5),
    ("gap_boost_coef",                       0.0, 0.0, 0.5, 0.15),
    ("gap_boost_convexity",                  1.5, 1.0, 2.5, 0.5),
    ("form_weight",                          0.0, 0.0, 0.6, 0.2),
    ("low_block_fav_lambda_mult",            1.0, 0.6, 1.0, 0.15),
    ("draw_proneness_supremacy_compression", 0.0, 0.0, 0.6, 0.2),
]
NAMES = [s[0] for s in PARAM_SPECS]
NEUTRAL = np.array([s[1] for s in PARAM_SPECS])
BOUNDS = [(s[2], s[3]) for s in PARAM_SPECS]
SCALE = np.array([s[4] for s in PARAM_SPECS])

# Current engine defaults (the unfitted seeds) — the optimiser's start point.
SEED = {
    "gap_boost_threshold": 1.0, "gap_boost_coef": 0.35, "gap_boost_convexity": 1.5,
    "form_weight": 0.25, "low_block_fav_lambda_mult": 0.88,
    "draw_proneness_supremacy_compression": 0.35,
}


# Documented xG totals for completed games (Refinement A). Empty until an xG feed
# is ingested (StatsBomb / Opta); a couple are recorded in wc_opener_results.json
# notes. Keyed by (home, away). When present, Term 2 is fit toward these instead
# of the realised scoreline. Left empty by default — we do NOT hand-fabricate xG.
KNOWN_XG_TOTALS: Dict[tuple, float] = {}


def _precompute(games: List[Dict], profiles: Dict,
                xg_totals: Optional[Dict[tuple, float]] = None) -> List[Dict]:
    """Per-game inputs to `lambdas_from_elo`, frozen at PRE-MATCH state by walking
    a fresh engine forward. The Elo walk and the context are independent of the
    tuned coefficients, so they are computed once and reused across all objective
    evaluations."""
    eng = WorldCupLambdaEngine.from_ratings_file()
    xg_totals = xg_totals or KNOWN_XG_TOTALS
    out = []
    for g in games:
        home, away = g["home"], g["away"]
        host = g.get("host")
        neutral = host not in (home, away)
        elo_a, elo_b = eng.elo(home), eng.elo(away)
        atk_a, dfn_a = eng.style(home)
        atk_b, dfn_b = eng.style(away)
        hf = 0.0
        if not neutral:
            hf += eng.home_field_elo
        if host == home:
            hf += eng.host_elo_bonus
        elif host == away:
            hf -= eng.host_elo_bonus
        out.append({
            "elo_a": elo_a, "elo_b": elo_b, "hf": hf,
            "atk_a": atk_a, "dfn_a": dfn_a, "atk_b": atk_b, "dfn_b": dfn_b,
            "ctx": build_match_context(home, away, host=host, profiles=profiles),
            "hs": g["hs"], "as_": g["as_"],
            "weight": DOWNWEIGHT_FACTOR if (home, away) in DOWNWEIGHT_PAIRS else 1.0,
            "xg_total": xg_totals.get((home, away)),
        })
        eng.apply_results([{"home": home, "away": away,
                            "home_score": g["hs"], "away_score": g["as_"],
                            "neutral": neutral, "host": host}])
    return out


# Market-objective term weights. O/U is emphasised (the targeted leak); BTTS is
# DOWN-weighted because Refinement B decoupled it from the dampened λ (it no longer
# fights the O/U dampener, and it has been a coin-flip — do not let it steer the
# fit). `xg` pulls Term 2's total toward the expected (xG) total when available
# (Refinement A) — the honest Term-2 target, not the realised blowout scoreline.
MARKET_W = {"x2": 1.0, "ou": 2.0, "btts": 0.5, "xg": 3.0}


def _lams(eng, p):
    return eng.lambdas_from_elo(
        p["elo_a"], p["elo_b"], p["hf"],
        p["atk_a"], p["dfn_a"], p["atk_b"], p["dfn_b"], ctx=p["ctx"])


def _objective_score(x: np.ndarray, pc: List[Dict], reg: float) -> float:
    """NLL of the actual exact scoreline (balances every market via one likelihood)."""
    eng = WorldCupLambdaEngine(**dict(zip(NAMES, x)))
    nll = 0.0
    for p in pc:
        la, lb = _lams(eng, p)
        prob = (poisson.pmf(p["hs"], la) * poisson.pmf(p["as_"], lb)
                * eng._dc.dc_tau(p["hs"], p["as_"], la, lb, eng.rho))
        nll += p["weight"] * -math.log(max(prob, 1e-12))
    return nll + reg * float(np.sum(((x - NEUTRAL) / SCALE) ** 2))


def _objective_market(x: np.ndarray, pc: List[Dict], reg: float) -> float:
    """Weighted blend of the market losses we actually report: 1X2 log-loss +
    O/U Brier + (down-weighted) BTTS Brier + an xG-total pull. Directly targets
    O/U (smooth in λ) so the gap boost / dampener are rewarded for the markets
    they move, not for the near-impossible exact scoreline of a blowout. When a
    game carries an xG total (`p['xg_total']`), Term 2 is fit toward THAT, not the
    realised score (Refinement A) — so Germany 7-1 pulls λ toward ~4, not 8.

    BTTS is read from the UN-dampened λ here, matching the engine's Refinement-B
    decoupling, so it no longer fights the O/U dampener."""
    eng = WorldCupLambdaEngine(**dict(zip(NAMES, x)))
    loss = 0.0
    for p in pc:
        la, lb = _lams(eng, p)
        m = eng._dc.generate_score_matrix(la, lb, rho=eng.rho)
        o = eng._dc.derive_match_outcome_probabilities(m)
        hs, as_ = p["hs"], p["as_"]
        actual = "home_win" if hs > as_ else ("away_win" if as_ > hs else "draw")
        ll = -math.log(max(o[actual], 1e-12))
        over = eng.derive_total_goals_lines(m, lines=(2.5,))[2.5]["over"]
        ou_brier = (over - (1.0 if hs + as_ > 2.5 else 0.0)) ** 2
        # BTTS from un-dampened λ (Refinement B): mirrors the engine.
        ula, ulb = eng.lambdas_from_elo(
            p["elo_a"], p["elo_b"], p["hf"], p["atk_a"], p["dfn_a"],
            p["atk_b"], p["dfn_b"], ctx=p["ctx"], apply_low_block=False)
        um = (m if (ula, ulb) == (la, lb)
              else eng._dc.generate_score_matrix(ula, ulb, rho=eng.rho))
        btts = eng._apply_logit_bump(
            eng._dc.derive_btts_probability(um), eng._openness_logit_bump(p["ctx"]))
        bt_brier = (btts - (1.0 if (hs >= 1 and as_ >= 1) else 0.0)) ** 2
        term = (MARKET_W["x2"] * ll + MARKET_W["ou"] * ou_brier
                + MARKET_W["btts"] * bt_brier)
        xg = p.get("xg_total")
        if xg is not None:  # Refinement A: pull the total toward the xG total
            term += MARKET_W["xg"] * ((la + lb) - xg) ** 2
        loss += p["weight"] * term
    return loss + reg * float(np.sum(((x - NEUTRAL) / SCALE) ** 2))


def tune(reg: float = 1.5, objective: str = "market",
         xg_totals: Optional[Dict[tuple, float]] = None):
    games, profiles = prepare_data()
    pc = _precompute(games, profiles, xg_totals=xg_totals)
    fn = _objective_market if objective == "market" else _objective_score
    x0 = np.array([SEED[n] for n in NAMES])
    res = minimize(fn, x0=x0, args=(pc, reg), method="Powell", bounds=BOUNDS)
    return {n: float(v) for n, v in zip(NAMES, res.x)}, res


def _agg_line(label, key, seed_agg, tuned_agg, base_agg, w, pct=True, lower_better=False):
    b, s, t = base_agg[key] / w, seed_agg[key] / w, tuned_agg[key] / w
    fmt = (lambda x: f"{x:5.1%}") if pct else (lambda x: f"{x:5.3f}")
    d = t - s
    good = (d < 0) if lower_better else (d > 0)
    tag = "" if abs(d) < 1e-6 else ("  tuned↑better" if good else "  tuned↓worse")
    print(f"  {label:<22} base {fmt(b)}   seed {fmt(s)}   tuned {fmt(t)}{tag}")


def main(reg: float = 1.5, objective: str = "market") -> None:
    fitted, res = tune(reg=reg, objective=objective)
    games, profiles = prepare_data()

    base = walk_forward(games, profiles, use_ctx=False)
    seed = walk_forward(games, profiles, use_ctx=True)              # current defaults
    tuned = walk_forward(games, profiles, engine_params=fitted, use_ctx=True)
    w = seed["wsum"]

    print("=" * 78)
    print(f"JOINT TUNE on {seed['n']} real group games  (Powell, objective={objective}, "
          f"reg={reg}, loss={res.fun:.2f}, converged={res.success})")
    print("=" * 78)
    print("  Fitted coefficients (seed -> tuned;  neutral = term OFF):")
    for n in NAMES:
        print(f"    {n:<38} {SEED[n]:6.3f} -> {fitted[n]:6.3f}   "
              f"(neutral {dict(zip(NAMES, NEUTRAL))[n]:.2f})")

    print("\n  Market scores  base = no corrections | seed = unfitted | tuned:")
    print("  WORKING MARKETS (must not fall vs seed):")
    _agg_line("Result (1X2) acc", "result_hit", seed["agg"], tuned["agg"], base["agg"], w)
    _agg_line("Result log-loss", "result_ll", seed["agg"], tuned["agg"], base["agg"], w,
              pct=False, lower_better=True)
    _agg_line("Top-score hit", "topscore_hit", seed["agg"], tuned["agg"], base["agg"], w)
    print("  TARGET MARKETS:")
    _agg_line("Over/Under 2.5 acc", "ou_hit", seed["agg"], tuned["agg"], base["agg"], w)
    _agg_line("Over/Under 2.5 err", "ou_err", seed["agg"], tuned["agg"], base["agg"], w,
              pct=False, lower_better=True)
    _agg_line("BTTS acc", "btts_hit", seed["agg"], tuned["agg"], base["agg"], w)
    _agg_line("BTTS err", "btts_err", seed["agg"], tuned["agg"], base["agg"], w,
              pct=False, lower_better=True)

    print("\n  Control games (λ total seed -> tuned):")
    seed_rows = {r["match"]: r for r in seed["rows"]}
    for r in tuned["rows"]:
        if not r["control"]:
            continue
        print(f"    {r['match']:<34} [{r['control']}]  "
              f"{seed_rows[r['match']]['total']} -> {r['total']}")
    print("=" * 78)
    print("  ⚠ In-sample fit on N=10 (overfit risk). Directional only; confirm on "
          "held-out\n    future matchdays before promoting any value into the engine "
          "defaults.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reg", type=float, default=1.5,
                    help="regularisation strength toward each term's neutral/off value")
    ap.add_argument("--objective", choices=("score", "market"), default="market",
                    help="'score' = NLL of the exact scoreline; 'market' = blended "
                         "1X2 log-loss + O/U Brier + BTTS Brier (targets O/U & BTTS)")
    args = ap.parse_args()
    main(reg=args.reg, objective=args.objective)
