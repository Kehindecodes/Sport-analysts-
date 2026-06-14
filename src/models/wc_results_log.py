"""
World Cup Results Log
=====================

Records each WC fixture's pre-match prediction (from WorldCupLambdaEngine)
alongside the actual result, and reports running calibration metrics so you can
judge — over a meaningful sample — whether the engine's probabilities hold up.

Two matches prove nothing; favourites winning is the base-rate-likely outcome.
The honest test is to log every group-stage game and watch the running log-loss /
Brier scores settle as the sample grows.

The prediction snapshot (1X2 probs, derived markets, modal score) is frozen into
the log at `add` time, so reports stay reproducible even if `wc_elo_ratings.json`
is later refreshed mid-tournament.

Usage
-----

    # Log a played fixture (actual score = 2-0). --host applies the venue bump.
    python -m src.models.wc_results_log add "Mexico" "South Africa" 2 0 --host Mexico
    python -m src.models.wc_results_log add "Korea Republic" "Czechia" 2 1

    # Running scorecard across everything logged so far
    python -m src.models.wc_results_log report

    # List / drop entries
    python -m src.models.wc_results_log list
    python -m src.models.wc_results_log remove 3

The log lives next to the ratings at src/models/wc_results_log.json.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional

import numpy as np

try:  # normal package import
    from src.models.wc_lambda_engine import WorldCupLambdaEngine
except ImportError:  # fallback when run from within src/models
    from wc_lambda_engine import WorldCupLambdaEngine


LOG_PATH = os.path.join(os.path.dirname(__file__), "wc_results_log.json")

# Uniform-prior baselines to read the metrics against (3-way 1X2, 2-way market).
UNIFORM_1X2_LOGLOSS = -np.log(1 / 3)            # 1.0986
UNIFORM_1X2_BRIER = (1 - 1 / 3) ** 2 + 2 * (1 / 3) ** 2  # 0.667 (one true class, two wrong)
COINFLIP_LOGLOSS = -np.log(0.5)                 # 0.6931


# ------------------------------------------------------------------ persistence
def _load_log(path: str = LOG_PATH) -> List[Dict]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_log(entries: List[Dict], path: str = LOG_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)


# ------------------------------------------------------------------ add a result
def add_result(
    team_a: str,
    team_b: str,
    score_a: int,
    score_b: int,
    host: Optional[str] = None,
    engine: Optional[WorldCupLambdaEngine] = None,
    path: str = LOG_PATH,
) -> Dict:
    """
    Snapshot the model's prediction for a fixture and pair it with the result.
    Returns the stored entry.
    """
    engine = engine or WorldCupLambdaEngine.from_ratings_file()
    kw = {"host": host} if host else {}
    p = engine.match_probabilities(team_a, team_b, **kw)

    matrix = p["score_matrix"]
    matrix = matrix / matrix.sum()
    n = matrix.shape[0]
    if score_a >= n or score_b >= n:
        # Out-of-grid score (>=max_goals); clamp the lookup, flag it.
        prob_score = float(matrix[min(score_a, n - 1), min(score_b, n - 1)])
        rank = None
    else:
        prob_score = float(matrix[score_a, score_b])
        flat = sorted(
            (matrix[i, j] for i in range(n) for j in range(n)), reverse=True
        )
        rank = flat.index(matrix[score_a, score_b]) + 1
    modal_idx = int(np.argmax(matrix))
    modal = f"{modal_idx // n}-{modal_idx % n}"

    entry = {
        "team_a": team_a,
        "team_b": team_b,
        "host": host,
        "score_a": int(score_a),
        "score_b": int(score_b),
        # frozen prediction snapshot
        "p_a_win": p["p_a_win"],
        "p_draw": p["p_draw"],
        "p_b_win": p["p_b_win"],
        "btts": p["btts"],
        "over_2.5": p["goals"]["over_2.5"],
        "lambda_a": p["lambda_a"],
        "lambda_b": p["lambda_b"],
        "modal_score": modal,
        "actual_score_prob": prob_score,
        "actual_score_rank": rank,
    }

    entries = _load_log(path)
    dup = next(
        (e for e in entries if e["team_a"] == team_a and e["team_b"] == team_b),
        None,
    )
    if dup:
        print(f"  (replacing existing entry for {team_a} vs {team_b})")
        entries = [e for e in entries if e is not dup]
    entries.append(entry)
    _save_log(entries, path)
    return entry


# --------------------------------------------------------------------- scoring
def _outcome(score_a: int, score_b: int) -> str:
    return "a" if score_a > score_b else ("b" if score_b > score_a else "draw")


def report(path: str = LOG_PATH) -> Optional[Dict]:
    """Print and return running calibration metrics over the logged fixtures."""
    entries = _load_log(path)
    if not entries:
        print("No fixtures logged yet. Add some with `... add TeamA TeamB a b`.")
        return None

    n = len(entries)
    correct = 0          # modal 1X2 pick was right
    loglosses, briers = [], []
    btts_hit = over_hit = 0
    btts_brier, over_brier = [], []
    modal_hits, ranks = 0, []

    print("=" * 74)
    print(f"WORLD CUP RESULTS LOG — {n} fixture(s)")
    print("=" * 74)
    print(f"  {'fixture':<34}{'score':>7}{'P(actual)':>11}{'result':>8}{'logloss':>9}")

    for e in entries:
        res = _outcome(e["score_a"], e["score_b"])
        probs = {"a": e["p_a_win"], "draw": e["p_draw"], "b": e["p_b_win"]}
        p_actual = max(probs[res], 1e-12)
        loglosses.append(-np.log(p_actual))

        # multiclass Brier on 1X2
        onehot = {"a": 0, "draw": 0, "b": 0}; onehot[res] = 1
        briers.append(sum((probs[k] - onehot[k]) ** 2 for k in probs))

        pick = max(probs, key=probs.get)
        hit = pick == res
        correct += hit

        # derived markets vs realised
        actual_btts = e["score_a"] > 0 and e["score_b"] > 0
        btts_hit += (e["btts"] >= 0.5) == actual_btts
        btts_brier.append((e["btts"] - (1 if actual_btts else 0)) ** 2)
        actual_over = (e["score_a"] + e["score_b"]) > 2.5
        over_hit += (e["over_2.5"] >= 0.5) == actual_over
        over_brier.append((e["over_2.5"] - (1 if actual_over else 0)) ** 2)

        if e.get("actual_score_rank") == 1:
            modal_hits += 1
        if e.get("actual_score_rank"):
            ranks.append(e["actual_score_rank"])

        fixture = f"{e['team_a']} v {e['team_b']}"
        mark = "WIN " if hit else "miss"
        print(f"  {fixture[:33]:<34}{e['score_a']}-{e['score_b']:<5}"
              f"{p_actual:>10.1%}{mark:>8}{-np.log(p_actual):>9.3f}")

    ll = float(np.mean(loglosses))
    br = float(np.mean(briers))
    print("-" * 74)
    print("  1X2 (3-way)")
    print(f"    accuracy (modal pick):  {correct}/{n} = {correct/n:.1%}")
    print(f"    mean log-loss:          {ll:.3f}   (uniform baseline {UNIFORM_1X2_LOGLOSS:.3f}; lower better)")
    print(f"    mean Brier:             {br:.3f}   (uniform baseline {UNIFORM_1X2_BRIER:.3f}; lower better)")
    print("  Derived markets")
    print(f"    BTTS accuracy:          {btts_hit}/{n} = {btts_hit/n:.1%}   "
          f"(Brier {np.mean(btts_brier):.3f})")
    print(f"    Over 2.5 accuracy:      {over_hit}/{n} = {over_hit/n:.1%}   "
          f"(Brier {np.mean(over_brier):.3f})")
    print("  Exact score")
    print(f"    actual was modal score: {modal_hits}/{n} = {modal_hits/n:.1%}")
    if ranks:
        print(f"    mean rank of actual:    {np.mean(ranks):.1f}  (of 64 scorelines; 1=best)")
    print("=" * 74)
    if n < 15:
        print(f"  NOTE: only {n} games — too few to judge calibration. Keep logging;")
        print("        the metrics stabilise around 20-40 fixtures.")

    return {
        "n": n,
        "accuracy_1x2": correct / n,
        "logloss_1x2": ll,
        "brier_1x2": br,
        "btts_accuracy": btts_hit / n,
        "over_accuracy": over_hit / n,
        "modal_hit_rate": modal_hits / n,
    }


# ------------------------------------------------------------------------- misc
def list_entries(path: str = LOG_PATH) -> None:
    entries = _load_log(path)
    if not entries:
        print("Log is empty.")
        return
    for i, e in enumerate(entries):
        h = f"  host={e['host']}" if e.get("host") else ""
        print(f"  [{i}] {e['team_a']} {e['score_a']}-{e['score_b']} {e['team_b']}{h}")


def remove_entry(index: int, path: str = LOG_PATH) -> None:
    entries = _load_log(path)
    if not 0 <= index < len(entries):
        print(f"No entry at index {index} (have {len(entries)}).")
        return
    dropped = entries.pop(index)
    _save_log(entries, path)
    print(f"Removed [{index}] {dropped['team_a']} v {dropped['team_b']}.")


# --------------------------------------------------------------------------- CLI
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="World Cup prediction-vs-result log")
    sub = parser.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", help="log a played fixture")
    a.add_argument("team_a")
    a.add_argument("team_b")
    a.add_argument("score_a", type=int)
    a.add_argument("score_b", type=int)
    a.add_argument("--host", default=None, help="host nation (applies venue bump)")

    sub.add_parser("report", help="running calibration scorecard")
    sub.add_parser("list", help="list logged fixtures")

    r = sub.add_parser("remove", help="remove a fixture by index")
    r.add_argument("index", type=int)

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.cmd == "add":
        e = add_result(args.team_a, args.team_b, args.score_a, args.score_b, host=args.host)
        print(f"Logged: {e['team_a']} {e['score_a']}-{e['score_b']} {e['team_b']}  "
              f"| model gave the actual result "
              f"{max(e['p_a_win'] if e['score_a']>e['score_b'] else e['p_b_win'] if e['score_b']>e['score_a'] else e['p_draw'], 0):.1%}")
    elif args.cmd == "report":
        report()
    elif args.cmd == "list":
        list_entries()
    elif args.cmd == "remove":
        remove_entry(args.index)


if __name__ == "__main__":
    main()
