"""
LAMBDA_CORRECTIONS_PLAN validation on the REAL completed 2026 group games
========================================================================

Walk-forward, leakage-free check of the three λ corrections (Term 1 low-block
dampener, Term 2 gap boost, Term 3 short-window form) against the group games
actually played so far. Outcomes come from openfootball (the preferred 2026 live
source — carries Germany 7-1 Curacao, the Term-2 case); the pre-tournament form /
draw_proneness history comes from martj42 (recent internationals).

For each completed group game, in date order:
  * build the prediction-time context (low_block / draw_proneness / form) from
    history KNOWN BEFORE THE TOURNAMENT only (as_of the day before kickoff) — no
    in-tournament leakage; low_block from the curated seed,
  * predict the markets twice from the SAME pre-match Elo: WITH the corrections
    (auto-context) and WITHOUT (no context = the pre-plan engine),
  * score both against the real regulation result,
  * THEN advance Elo with the result (walk-forward; both variants share the path).

The plan's acceptance test: Result and Top-score hit rates must NOT fall (those
are the working markets), while O/U and BTTS error should shrink — especially on
the low-block games (Canada, Qatar) and the misfiring attacks (Haiti). The two
negative controls (USA-Paraguay open romp, Brazil-Morocco priced draw) must not
be wrecked. Red-card / xG-defying games (Mexico, Australia-Türkiye) are
down-weighted, mirroring the tuner objective.

    python -m src.models.wc_validate_group_games
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

try:
    from src.models.wc_lambda_engine import WorldCupLambdaEngine
    from src.models.wc_context import build_match_context, build_profiles
    from src.fetchers.fetch_openfootball import fetch_edition
    from src.fetchers.fetch_martj42 import recent_international_results
except ImportError:  # running from within src/
    from wc_lambda_engine import WorldCupLambdaEngine
    from wc_context import build_match_context, build_profiles
    import sys, os
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "fetchers"))
    from fetch_openfootball import fetch_edition
    from fetch_martj42 import recent_international_results

HOSTS_2026 = {"USA", "Canada", "Mexico"}

# Games the tuner objective must DOWN-WEIGHT (process-invalid / xG-defying), keyed
# by the (home, away) pair. Mirrors wc_opener_results.json `quality: downweight`.
DOWNWEIGHT_PAIRS = {("Mexico", "South Africa"), ("Australia", "Turkey")}
DOWNWEIGHT_FACTOR = 0.15

# Curated guard-rail / low-block cases to print per-game detail for.
CONTROL_PAIRS = {
    ("Canada", "Bosnia and Herzegovina"): "low_block_positive",
    ("Qatar", "Switzerland"): "low_block_positive",
    ("USA", "Paraguay"): "negative_open_underdog",
    ("Brazil", "Morocco"): "negative_open_draw",
    ("Haiti", "Scotland"): "term3_misfiring_attack",
    ("Germany", "Curacao"): "term2_gap_boost",
}


def completed_group_games(as_of: Optional[str] = None) -> List[Dict]:
    """Played 2026 World Cup GROUP games (openfootball), chronological, with
    host/neutral derived from the 2026 co-hosts (openfootball rows omit them)."""
    out = []
    for r in fetch_edition(2026):
        if not r.get("played") or r.get("knockout"):
            continue
        if as_of and r["date"] > as_of:
            continue
        host = (r["home"] if r["home"] in HOSTS_2026
                else r["away"] if r["away"] in HOSTS_2026 else None)
        out.append({
            "date": r["date"], "home": r["home"], "away": r["away"],
            "hs": r["hs"], "as_": r["as_"], "host": host,
        })
    out.sort(key=lambda r: r["date"])
    return out


def _market_scores(pr: Dict, hs: int, as_: int) -> Dict[str, float]:
    """Per-market correctness (1.0/0.0) and probabilistic error for one game."""
    tot = hs + as_
    actual = "home" if hs > as_ else ("away" if as_ > hs else "draw")
    p = {"home": pr["p_a_win"], "draw": pr["p_draw"], "away": pr["p_b_win"]}

    m = pr["score_matrix"]; n = m.shape[0]
    mi = int(m.argmax()); modal = (mi // n, mi % n)

    over = pr["total_goals_lines"][2.5]["over"]
    btts_p = pr.get("btts_overlay", pr["btts"])
    btts_actual = 1.0 if (hs >= 1 and as_ >= 1) else 0.0
    ou_actual = 1.0 if tot > 2.5 else 0.0

    return {
        "result_hit": 1.0 if max(p, key=p.get) == actual else 0.0,
        "result_ll": -math.log(max(p[actual], 1e-12)),
        "topscore_hit": 1.0 if modal == (hs, as_) else 0.0,
        "ou_hit": 1.0 if (over >= 0.5) == (tot > 2.5) else 0.0,
        "ou_err": abs(over - ou_actual),
        "btts_hit": 1.0 if (btts_p >= 0.5) == (btts_actual >= 0.5) else 0.0,
        "btts_err": abs(btts_p - btts_actual),
    }


METRIC_KEYS = ("result_hit", "result_ll", "topscore_hit",
               "ou_hit", "ou_err", "btts_hit", "btts_err")


def fetch_games_and_history(as_of: Optional[str] = None) -> Tuple[List[Dict], set, List[Dict]]:
    """The 10 group games, their teams, and the leakage-free pre-tournament
    history (martj42 internationals strictly BEFORE the first kickoff). Split out
    so the tuner can fetch ONCE and rebuild profiles per FORM_WINDOW candidate
    without re-hitting the network."""
    games = completed_group_games(as_of)
    teams = {t for g in games for t in (g["home"], g["away"])}
    first_kick = min((g["date"] for g in games), default="2026-06-11")
    history = recent_international_results(years_back=4, as_of=first_kick)
    history = [h for h in history if h["date"] < first_kick]
    return games, teams, history


def prepare_data(as_of: Optional[str] = None,
                 form_window: Optional[int] = None) -> Tuple[List[Dict], Dict]:
    """The 10 group games + leakage-free context profiles (form / draw_proneness
    from history strictly BEFORE the first kickoff; low_block from the seed).
    `form_window` overrides the Term-3 lookback (None -> the wc_context default)."""
    games, teams, history = fetch_games_and_history(as_of)

    # Engine for the form/draw_proneness expectations: pre-tournament ratings,
    # no results applied (so the context inputs cannot see the games we score).
    profile_engine = WorldCupLambdaEngine.from_ratings_file()
    kw = {} if form_window is None else {"form_window": form_window}
    profiles = build_profiles(history, engine=profile_engine,
                              current_results=None, teams=teams, **kw)
    return games, profiles


def walk_forward(games: List[Dict], profiles: Dict,
                 engine_params: Optional[Dict] = None,
                 use_ctx: bool = True) -> Dict:
    """Walk-forward scoring of `games`: predict each from pre-match Elo (WITH the
    auto-context when `use_ctx`), score every market, THEN advance Elo. The Elo
    path is independent of the goal coefficients, so `engine_params` only changes
    the markets, never the ratings walk. Returns weighted aggregates + per-game."""
    eng = WorldCupLambdaEngine.from_ratings_file(**(engine_params or {}))
    agg = {k: 0.0 for k in METRIC_KEYS}
    wsum = 0.0
    rows = []
    for g in games:
        home, away = g["home"], g["away"]
        hs, as_ = g["hs"], g["as_"]
        host = g.get("host")
        neutral = host not in (home, away)
        weight = DOWNWEIGHT_FACTOR if (home, away) in DOWNWEIGHT_PAIRS else 1.0
        wsum += weight

        ctx = build_match_context(home, away, host=host, profiles=profiles) if use_ctx else None
        pr = eng.match_probabilities(home, away, neutral=neutral, host=host, ctx=ctx)
        s = _market_scores(pr, hs, as_)
        for k in METRIC_KEYS:
            agg[k] += weight * s[k]

        rows.append({
            "match": f"{home} {hs}-{as_} {away}",
            "control": CONTROL_PAIRS.get((home, away)),
            "weight": weight, "ctx": ctx,
            "total": round(pr["lambda_a"] + pr["lambda_b"], 2),
            "scores": s,
        })
        eng.apply_results([{"home": home, "away": away,
                            "home_score": hs, "away_score": as_,
                            "neutral": neutral, "host": host}])
    return {"agg": agg, "wsum": wsum, "rows": rows, "n": len(games)}


def validate(as_of: Optional[str] = None) -> Dict:
    games, profiles = prepare_data(as_of)
    on = walk_forward(games, profiles, use_ctx=True)
    off = walk_forward(games, profiles, use_ctx=False)
    rows = [{"match": o["match"], "control": o["control"], "weight": o["weight"],
             "ctx": o["ctx"], "total_on": o["total"], "total_off": f["total"],
             "on": o["scores"], "off": f["scores"]}
            for o, f in zip(on["rows"], off["rows"])]
    return {"games": rows, "agg": {"on": on["agg"], "off": off["agg"]},
            "wsum": on["wsum"], "n": on["n"]}


def _print(res: Dict) -> None:
    n, w = res["n"], res["wsum"]
    on, off = res["agg"]["on"], res["agg"]["off"]
    print("=" * 72)
    print(f"LAMBDA_CORRECTIONS validation — {n} real completed 2026 group games")
    print("  weighted (red-card / xG-defying games down-weighted to "
          f"{DOWNWEIGHT_FACTOR}); 'on' = with the 3 corrections, 'off' = baseline")
    print("=" * 72)

    def line(label, key, hib=True, pct=True, lower_better=False):
        vo, vf = on[key] / w, off[key] / w
        d = vo - vf
        fmt = (lambda x: f"{x:.1%}") if pct else (lambda x: f"{x:.3f}")
        arrow = ("▲" if d > 1e-6 else "▼" if d < -1e-6 else "·")
        good = (d < 0) if lower_better else (d > 0)
        tag = "" if abs(d) < 1e-6 else ("  (better)" if good else "  (worse)")
        print(f"  {label:<22} off {fmt(vf)}  ->  on {fmt(vo)}   {arrow}{tag}")

    print("  WORKING MARKETS (must NOT fall):")
    line("Result (1X2) acc", "result_hit")
    line("Result log-loss", "result_ll", pct=False, lower_better=True)
    line("Top-score hit", "topscore_hit")
    print("  TARGET MARKETS (error should shrink):")
    line("Over/Under 2.5 acc", "ou_hit")
    line("Over/Under 2.5 err", "ou_err", pct=False, lower_better=True)
    line("BTTS acc", "btts_hit")
    line("BTTS err", "btts_err", pct=False, lower_better=True)

    print("\n  Per-game detail (λ total off -> on; ✓/✗ = result | O/U | BTTS):")
    for r in res["games"]:
        c = r["ctx"]
        ctl = f"  [{r['control']}]" if r["control"] else ""
        dw = "  (down-weighted)" if r["weight"] < 1.0 else ""
        def mk(s):
            return (f"R{'✓' if s['result_hit'] else '✗'} "
                    f"OU{'✓' if s['ou_hit'] else '✗'} "
                    f"BT{'✓' if s['btts_hit'] else '✗'}")
        print(f"    {r['match']:<34}{ctl}{dw}")
        print(f"      λtot {r['total_off']} -> {r['total_on']}   "
              f"off[{mk(r['off'])}]  on[{mk(r['on'])}]")
        print(f"      low_block={{H:{c.low_block_a},A:{c.low_block_b}}}  "
              f"draw_pron={{H:{c.draw_proneness_a:.2f},A:{c.draw_proneness_b:.2f}}}  "
              f"atk_form={{H:{c.attack_form_a:.2f},A:{c.attack_form_b:.2f}}}  "
              f"def_form={{H:{c.defence_form_a:.2f},A:{c.defence_form_b:.2f}}}")
    print("=" * 72)


def _cli() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--as-of", default=None,
                    help="only score group games on/before YYYY-MM-DD")
    args = ap.parse_args()
    _print(validate(as_of=args.as_of))


if __name__ == "__main__":
    _cli()
