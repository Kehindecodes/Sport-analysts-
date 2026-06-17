"""
End-to-end with openfootball data: calibrate on real World Cup history,
re-backtest 2022, predict the live 2026 fixtures.

  * CALIBRATE goal-model params on WC 1994-2018 (real tournament football — the
    correct domain, unlike the earlier Nations League calibration).
  * BACKTEST 2022 (held out) with default vs calibrated params.
  * PREDICT live 2026: ingest results already played, price the upcoming games.

    python -m src.models.wc_openfootball
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from src.fetchers.fetch_openfootball import fetch_edition, fetch_history
from src.models.wc_lambda_engine import WorldCupLambdaEngine, load_ratings
from src.models.wc_backtest import run_backtest
from src.models.wc_calibrate import calibrate_from_results
from src.models.wc_predict import predict_fixture, _print

CAL_EDITIONS = [1994, 1998, 2002, 2006, 2010, 2014, 2018]  # excludes 2022 test
RATINGS_2022 = "src/models/wc_elo_ratings_2022.json"


def _line(label: str, res: Dict) -> str:
    n = res["n"]
    return (f"  {label:<11} acc {res['hits']}/{n}={res['hits']/n:5.1%}  "
            f"logloss {res['ll']:.3f}  brier {res['br']:.3f}  "
            f"O2.5 {res['ou']:.0%}  BTTS {res['btts']:.0%}")


def main() -> None:
    # ---- calibrate on real World Cup history (1994-2018) ------------------
    hist = fetch_history(CAL_EDITIONS)
    cal_df = pd.DataFrame([{
        "home_team": r["home"], "away_team": r["away"],
        "home_score": r["hs"], "away_score": r["as_"],
        "date": r["date"], "neutral": True,  # World Cup = neutral venues
    } for r in hist])
    print(f"Calibrating on {len(cal_df)} real World Cup matches "
          f"({CAL_EDITIONS[0]}-{CAL_EDITIONS[-1]})...")
    params = calibrate_from_results(cal_df, k_factor=60, verbose=True)

    # ---- backtest 2022 (held out): default vs calibrated ------------------
    wc22 = fetch_edition(2022)
    r2022 = load_ratings(RATINGS_2022)
    d = run_backtest(wc22, r2022, host="Qatar")
    c = run_backtest(wc22, r2022, host="Qatar", engine_params=params)
    print("\n" + "=" * 64)
    print("WORLD CUP 2022 BACKTEST (openfootball data, held out)")
    print("=" * 64)
    print(_line("default", d))
    print(_line("calibrated", c))

    # ---- live 2026: ingest played results, predict upcoming ---------------
    wc26 = fetch_edition(2026)
    played = [{"home": r["home"], "away": r["away"],
               "home_score": r["hs"], "away_score": r["as_"],
               "neutral": r["neutral"] if "neutral" in r else True}
              for r in wc26 if r["played"]]
    eng = WorldCupLambdaEngine.from_ratings_file(**params)  # 2026 ratings + calib
    if played:
        eng.apply_results(played)
    upcoming = [r for r in wc26 if not r["played"] and not r["knockout"]]
    print("\n" + "=" * 64)
    print(f"LIVE 2026 — {len(played)} result(s) ingested, next group games")
    print("=" * 64)
    for r in upcoming[:6]:
        host = r["home"] if r["home"] in {"USA", "Canada", "Mexico"} else (
            r["away"] if r["away"] in {"USA", "Canada", "Mexico"} else None)
        _print(predict_fixture(eng, r["home"], r["away"],
                               neutral=host is None, host=host,
                               knockout=r["knockout"]))


if __name__ == "__main__":
    main()
