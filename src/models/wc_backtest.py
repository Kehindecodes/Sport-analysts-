"""
World Cup backtest  (walk-forward evaluation on a real, completed tournament)
=============================================================================

Evaluates the engine on a past World Cup without look-ahead bias:

  1. Seed Elo from a FROZEN pre-tournament snapshot (e.g. wc_elo_ratings_2022.json).
  2. Walk the 64 matches in chronological order. For each match:
       - predict 1X2 / O2.5 / BTTS from the CURRENT ratings (pre-match only),
       - score the prediction against the real regulation (90') result,
       - THEN apply the result via engine.apply_results to update Elo.
  Every prediction is therefore strictly out-of-sample.

Regulation (90') scores are used so knockout ties (decided by ET/penalties) are
compared on the same basis the engine predicts.

Data: API-Football v3 (league 1 = World Cup). Key via --key / API_FOOTBALL_KEY
env / .env. Free plan covers seasons 2022-2024.

    python -m src.models.wc_backtest --season 2022 \
        --ratings src/models/wc_elo_ratings_2022.json --host Qatar
"""

from __future__ import annotations

import argparse
import json
import math
import os
import urllib.request
from typing import Dict, List, Optional

try:
    from src.models.wc_lambda_engine import WorldCupLambdaEngine, load_ratings
except ImportError:
    from wc_lambda_engine import WorldCupLambdaEngine, load_ratings

API = "https://v3.football.api-sports.io/fixtures?league={league}&season={season}"

# API-Football spellings -> ratings keys.
NAME_MAP = {"South Korea": "Korea Republic"}


def _key(cli_key: Optional[str]) -> str:
    if cli_key:
        return cli_key
    if os.environ.get("API_FOOTBALL_KEY"):
        return os.environ["API_FOOTBALL_KEY"]
    try:
        for line in open(".env"):
            if line.startswith("API_FOOTBALL_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    except OSError:
        pass
    raise RuntimeError("No API-Football key (pass --key or set API_FOOTBALL_KEY).")


def fetch_fixtures(season: int, key: str, league: int = 1) -> List[Dict]:
    req = urllib.request.Request(API.format(league=league, season=season),
                                 headers={"x-apisports-key": key})
    data = json.loads(urllib.request.urlopen(req, timeout=40).read().decode())
    if data.get("errors"):
        raise RuntimeError(f"API error: {data['errors']}")
    return data.get("response", [])


def parse_results(fixtures: List[Dict]) -> List[Dict]:
    """Finished fixtures -> [{date, home, away, hs, as_}] with regulation scores
    and names mapped to ratings keys. Chronologically sorted."""
    rows = []
    for f in fixtures:
        if f["fixture"]["status"]["short"] not in ("FT", "AET", "PEN"):
            continue
        h = NAME_MAP.get(f["teams"]["home"]["name"], f["teams"]["home"]["name"])
        a = NAME_MAP.get(f["teams"]["away"]["name"], f["teams"]["away"]["name"])
        hs, as_ = _reg_score(f)
        if hs is None or as_ is None:
            continue
        rows.append({"date": f["fixture"]["date"], "home": h, "away": a,
                     "hs": int(hs), "as_": int(as_)})
    rows.sort(key=lambda r: r["date"])
    return rows


def _reg_score(f: Dict):
    """Regulation (90') score, falling back to final goals for group games."""
    ft = (f.get("score") or {}).get("fulltime") or {}
    h, a = ft.get("home"), ft.get("away")
    if h is None or a is None:
        g = f.get("goals") or {}
        h, a = g.get("home"), g.get("away")
    return h, a


def run_backtest(rows: List[Dict], ratings: Dict[str, float],
                 host: Optional[str] = None,
                 engine_params: Optional[Dict] = None) -> Dict:
    """Walk-forward evaluation over `rows` (from parse_results), seeded with a
    copy of `ratings`. `engine_params` overrides the goal-model coefficients
    (e.g. calibrated values)."""
    eng = WorldCupLambdaEngine(ratings=dict(ratings), **(engine_params or {}))

    n = ll = br = 0
    hits = ou_hits = btts_hits = 0
    home_p_sum = home_actual = 0
    log = []
    for r in rows:
        is_host = host in (r["home"], r["away"])
        pr = eng.match_probabilities(r["home"], r["away"],
                                     neutral=not is_host,
                                     host=host if is_host else None)
        p = {"home": pr["p_a_win"], "draw": pr["p_draw"], "away": pr["p_b_win"]}
        actual = ("home" if r["hs"] > r["as_"]
                  else "away" if r["as_"] > r["hs"] else "draw")
        pick = max(p, key=p.get)
        ll += -math.log(max(p[actual], 1e-12))
        br += sum((p[k] - (1.0 if k == actual else 0.0)) ** 2 for k in p)
        hits += pick == actual
        home_p_sum += p["home"]; home_actual += actual == "home"

        tot = r["hs"] + r["as_"]
        ou_hits += (pr["goals"]["over_2.5"] >= 0.5) == (tot > 2.5)
        btts = r["hs"] >= 1 and r["as_"] >= 1
        btts_hits += (pr["btts"] >= 0.5) == btts
        n += 1
        log.append((r, p, pick, actual))

        # update ratings AFTER scoring (walk-forward)
        eng.apply_results([{"home": r["home"], "away": r["away"],
                            "home_score": r["hs"], "away_score": r["as_"],
                            "neutral": not is_host,
                            "host": host if is_host else None}])

    return {"n": n, "hits": hits, "ll": ll / n, "br": br / n,
            "ou": ou_hits / n, "btts": btts_hits / n,
            "home_p": home_p_sum / n, "home_rate": home_actual / n,
            "log": log, "final_ratings": eng.ratings}


def _print_report(season: int, res: Dict) -> None:
    n = res["n"]
    print("=" * 66)
    print(f"WORLD CUP {season} BACKTEST — walk-forward, {n} matches")
    print("=" * 66)
    print(f"  1X2 accuracy   : {res['hits']}/{n} = {res['hits']/n:.1%}   "
          f"(naive-uniform 33.3%)")
    print(f"  mean log-loss  : {res['ll']:.3f}   (uniform 1.099; lower better)")
    print(f"  mean Brier     : {res['br']:.3f}   (uniform 0.667; lower better)")
    print(f"  Over 2.5 acc   : {res['ou']:.1%}")
    print(f"  BTTS acc       : {res['btts']:.1%}")
    print(f"  calibration    : mean P(team1 win) {res['home_p']:.1%} vs "
          f"actual {res['home_rate']:.1%}")
    # biggest surprises (highest log-loss)
    worst = sorted(res["log"], key=lambda x: -(-math.log(max(x[1][x[3]], 1e-12))))[:5]
    print("\n  Biggest misses (model most confident & wrong):")
    for r, p, pick, actual in worst:
        print(f"    {r['date'][:10]} {r['home']} {r['hs']}-{r['as_']} {r['away']}"
              f"  | said {pick} {p[pick]:.0%}, was {actual}")


# --------------------------------------------------------------- Task 7.4 openers
import os as _os

OPENER_SEED_PATH = _os.path.join(_os.path.dirname(__file__), "wc_opener_results.json")

# ⚠ UNFITTED GUESS — TODO(Phase 7): tune. Weight applied to process-invalid
#   (red-card / "downweight") games in the tuning objective so chaos results
#   cannot pull the coefficients. 0.0 would exclude them outright.
DOWNWEIGHT_FACTOR = 0.15


def load_opener_seed(path: str = OPENER_SEED_PATH) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _market_hits(g: Dict, pr: Dict) -> Dict[str, Optional[bool]]:
    """Score the engine's prediction `pr` for opener `g` per market. None == no
    genuine lean (excluded from the rate), mirroring the live tracker."""
    hs, as_ = g["home_score"], g["away_score"]
    tot = hs + as_
    actual = "home" if hs > as_ else ("away" if as_ > hs else "draw")
    p = {"home": pr["p_a_win"], "draw": pr["p_draw"], "away": pr["p_b_win"]}

    # modal score from the matrix
    m = pr["score_matrix"]; n = m.shape[0]
    mi = int(m.argmax()); modal = (mi // n, mi % n)

    fav = "home" if p["home"] >= p["away"] else "away"
    fav_won = (actual == fav)
    over = pr["total_goals_lines"][2.5]["over"]
    return {
        "topscore": modal == (hs, as_),
        "result": max(p, key=p.get) == actual,
        "asian_handicap": fav_won if abs(p["home"] - p["away"]) > 0.05 else None,
        "btts": (pr.get("btts_overlay", pr["btts"]) >= 0.5) == (hs >= 1 and as_ >= 1),
        "over_under": None if abs(over - 0.5) < 0.02 else ((over >= 0.5) == (tot > 2.5)),
    }


def score_openers(engine_params: Optional[Dict] = None,
                  seed: Optional[Dict] = None) -> Dict:
    """Run the CURRENT engine (with the auto-derived MatchContext) against the
    seeded openers; return weighted per-market hit rates (down-weighting
    process-invalid games) plus the two negative-control diagnostics. No leakage:
    these are fixed historical records."""
    from .wc_context import build_match_context  # noqa: local import (avoid cycle at load)
    from .wc_predict import build_data_profiles

    seed = seed or load_opener_seed()
    games = seed["games"]
    eng = WorldCupLambdaEngine.from_ratings_file(**(engine_params or {}))
    current = [{"home": g["home"], "away": g["away"], "hs": g["home_score"],
                "as_": g["away_score"], "played": True} for g in games]
    profiles = build_data_profiles(eng, current)

    markets = ["topscore", "result", "asian_handicap", "btts", "over_under"]
    acc = {m: {"w_hit": 0.0, "w": 0.0} for m in markets}
    strat = {"yes": {m: [0, 0] for m in markets}, "no": {m: [0, 0] for m in markets}}
    controls = []

    for g in games:
        ctx = build_match_context(g["home"], g["away"], profiles=profiles)
        pr = eng.match_probabilities(g["home"], g["away"], ctx=ctx)
        weight = DOWNWEIGHT_FACTOR if g["quality"] == "downweight" else 1.0
        hits = _market_hits(g, pr)
        for m in markets:
            if hits[m] is None:
                continue
            acc[m]["w"] += weight
            acc[m]["w_hit"] += weight * (1.0 if hits[m] else 0.0)
            s = strat["yes" if g["low_block"] else "no"][m]
            s[1] += 1; s[0] += 1 if hits[m] else 0

        if g.get("control"):
            # Diagnostic: did the dampener fire, and by how much did the total move?
            base = eng.expected_goals(g["home"], g["away"])  # no context
            warped = eng.expected_goals(g["home"], g["away"], ctx=ctx)
            controls.append({
                "match": g["match"], "control": g["control"],
                "low_block": {"home": ctx.low_block_a, "away": ctx.low_block_b},
                "draw_proneness": {"home": round(ctx.draw_proneness_a, 3),
                                   "away": round(ctx.draw_proneness_b, 3)},
                "attack_form": {"home": round(ctx.attack_form_a, 3),
                                "away": round(ctx.attack_form_b, 3)},
                "defence_form": {"home": round(ctx.defence_form_a, 3),
                                 "away": round(ctx.defence_form_b, 3)},
                "total_no_ctx": round(sum(base), 2),
                "total_with_ctx": round(sum(warped), 2),
            })

    rates = {m: (acc[m]["w_hit"] / acc[m]["w"] if acc[m]["w"] else None)
             for m in markets}
    return {"rates": rates, "stratified": strat, "controls": controls, "n": len(games)}


def _print_openers(res: Dict) -> None:
    labels = {"topscore": "Top-score cluster", "result": "Result (1X2)",
              "asian_handicap": "Asian handicap", "btts": "BTTS",
              "over_under": "Over/Under 2.5"}
    print("=" * 66)
    print(f"WORLD CUP OPENER VALIDATION (Task 7.4) — {res['n']} seeded games")
    print("  weighted per-market hit rate (red-card games down-weighted)")
    print("=" * 66)
    for m, lab in labels.items():
        r = res["rates"][m]
        print(f"  {lab:<20} {f'{r:.0%}' if r is not None else '— (no leans)'}")
    print("\n  Stratified by low_block (the dampener's target):")
    for flag in ("yes", "no"):
        ou = res["stratified"][flag]["over_under"]
        rs = res["stratified"][flag]["result"]
        print(f"    low_block={flag:<3}  O/U {ou[0]}/{ou[1]}   Result {rs[0]}/{rs[1]}")
    print("\n  Negative-control / low-block diagnostics:")
    for c in res["controls"]:
        print(f"    {c['match']:<34} [{c['control']}]")
        print(f"      low_block={c['low_block']}  draw_proneness={c['draw_proneness']}")
        print(f"      attack_form={c['attack_form']}  defence_form={c['defence_form']}")
        print(f"      total λ: {c['total_no_ctx']} (no ctx) -> "
              f"{c['total_with_ctx']} (with ctx)")
    print("=" * 66)


def _cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--openers", action="store_true",
                    help="run the Task 7.4 opener validation against the current "
                         "engine instead of the api-football season backtest")
    ap.add_argument("--season", type=int, default=2022)
    ap.add_argument("--league", type=int, default=1)
    ap.add_argument("--ratings", default="src/models/wc_elo_ratings_2022.json")
    ap.add_argument("--host", default="Qatar")
    ap.add_argument("--key", default=None)
    args = ap.parse_args()

    if args.openers:
        _print_openers(score_openers())
        return

    fixtures = fetch_fixtures(args.season, _key(args.key), league=args.league)
    rows = parse_results(fixtures)
    ratings = load_ratings(args.ratings)
    teams = {r["home"] for r in rows} | {r["away"] for r in rows}
    missing = sorted(teams - set(ratings))
    if missing:
        print(f"NOTE: {len(missing)} team(s) seeded at default 1500: {missing}")
    res = run_backtest(rows, ratings, host=args.host)
    _print_report(args.season, res)


if __name__ == "__main__":
    _cli()
