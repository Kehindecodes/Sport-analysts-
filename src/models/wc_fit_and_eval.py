"""
Calibrate, then re-backtest — WC 2022 + Euro 2024.

Methodology (no look-ahead, no train/test leakage):
  * CALIBRATE the goal-model params (base_total, goal_supremacy_scale,
    mismatch_bonus, rho) on UEFA Nations League 2022 + 2024 — 350 real
    international matches that are NEITHER test tournament.
  * TEST out-of-sample on WC 2022 and Euro 2024, each seeded with a frozen
    pre-tournament Elo snapshot and walked forward.
  * For each test, compare DEFAULT params vs CALIBRATED params on the *same*
    seed ratings, so the only thing that changes is the calibration.

API-Football, free plan (10 req/min) — responses cached under /tmp.

    API_FOOTBALL_KEY=... python -m src.models.wc_fit_and_eval
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Dict, List

import pandas as pd

from src.models.wc_lambda_engine import WorldCupLambdaEngine, load_ratings
from src.models.wc_backtest import (
    fetch_fixtures, parse_results, run_backtest, _key,
)
from src.models.wc_calibrate import calibrate_from_results

CACHE = "/tmp"
RATINGS_2022 = "src/models/wc_elo_ratings_2022.json"
# Approx pre-Euro-2024 snapshot is *derived* below from data, not hand-entered.


def cached_fixtures(league: int, season: int, key: str) -> List[Dict]:
    path = os.path.join(CACHE, f"wc_fix_{league}_{season}.json")
    if os.path.exists(path):
        return json.load(open(path))
    fx = fetch_fixtures(season, key, league=league)
    json.dump(fx, open(path, "w"))
    time.sleep(7)  # stay under 10 req/min
    return fx


def rows_to_df(rows: List[Dict], neutral: bool) -> pd.DataFrame:
    return pd.DataFrame([{
        "home_team": r["home"], "away_team": r["away"],
        "home_score": r["hs"], "away_score": r["as_"],
        "date": r["date"], "neutral": neutral,
    } for r in rows])


def derive_euro_seed(key: str) -> Dict[str, float]:
    """Pre-Euro-2024 ratings: 2022 snapshot walked through all 2022 results
    (Nations League + World Cup) — data-driven, uses only pre-tournament games.
    Stale by ~18 months (no 2023 feed on this plan), but identical across the
    default/calibrated comparison so it doesn't bias the contrast."""
    eng = WorldCupLambdaEngine(ratings=dict(load_ratings(RATINGS_2022)))
    nl22 = parse_results(cached_fixtures(5, 2022, key))
    wc22 = parse_results(cached_fixtures(1, 2022, key))
    walk = [{**r, "neutral": True, "host": "Qatar"} for r in wc22] + \
           [{**r, "neutral": False, "host": None} for r in nl22]
    walk.sort(key=lambda r: r["date"])
    eng.apply_results([{"home": r["home"], "away": r["away"],
                        "home_score": r["hs"], "away_score": r["as_"],
                        "neutral": r["neutral"], "host": r["host"]}
                       for r in walk], k_factor=40)
    return dict(eng.ratings)


def _line(label: str, res: Dict) -> str:
    n = res["n"]
    return (f"  {label:<12} acc {res['hits']}/{n}={res['hits']/n:5.1%}  "
            f"logloss {res['ll']:.3f}  brier {res['br']:.3f}  "
            f"O2.5 {res['ou']:.0%}  BTTS {res['btts']:.0%}")


def main() -> None:
    key = _key(None)

    # ---- calibration set: Nations League 2022 + 2024 (not a test tournament) --
    print("Fetching calibration data (Nations League 2022 + 2024)...")
    nl = parse_results(cached_fixtures(5, 2022, key)) + \
        parse_results(cached_fixtures(5, 2024, key))
    cal_df = rows_to_df(nl, neutral=False)
    print(f"Calibrating on {len(cal_df)} international matches...")
    params = calibrate_from_results(
        cal_df, seed_ratings=load_ratings(RATINGS_2022), k_factor=40, verbose=True)

    # ---- test 1: World Cup 2022 -------------------------------------------
    wc22 = parse_results(cached_fixtures(1, 2022, key))
    r2022 = load_ratings(RATINGS_2022)
    wc_def = run_backtest(wc22, r2022, host="Qatar")
    wc_cal = run_backtest(wc22, r2022, host="Qatar", engine_params=params)

    # ---- test 2: Euro 2024 ------------------------------------------------
    euro = parse_results(cached_fixtures(4, 2024, key))
    euro_seed = derive_euro_seed(key)
    eu_def = run_backtest(euro, euro_seed, host="Germany")
    eu_cal = run_backtest(euro, euro_seed, host="Germany", engine_params=params)

    print("\n" + "=" * 70)
    print("CALIBRATED vs DEFAULT — out-of-sample tournament backtests")
    print("=" * 70)
    print(f"\nWORLD CUP 2022 ({wc_def['n']} matches, seed=frozen Nov-2022 snapshot):")
    print(_line("default", wc_def))
    print(_line("calibrated", wc_cal))
    print(f"\nEURO 2024 ({eu_def['n']} matches, seed=derived pre-2024 ratings):")
    print(_line("default", eu_def))
    print(_line("calibrated", eu_cal))
    print("\n(lower log-loss / brier = better; acc = 1X2 hit rate)")


if __name__ == "__main__":
    main()
