"""
Calibration for the World Cup Lambda Engine  (IMPLEMENTATION_PLAN §5 item 1)
============================================================================

Fits the engine's goal-mapping parameters to a real international results set by
maximum likelihood over the Dixon-Coles score matrix — the same MLE idea already
used for `rho` in `correct_score_model.estimate_rho_from_history`, generalised to
all four free parameters:

    base_total, goal_supremacy_scale, mismatch_bonus, rho

Pipeline:

    results CSV/df  ->  compute_pre_match_elo()  ->  rows carry (home_elo, away_elo)
                                                          |
                                                          v
                                       calibrate()  (scipy.minimize NLL)
                                                          |
                                                          v
                                  best-fit params  ->  WorldCupLambdaEngine(**params)

A real dataset (e.g. martj42/international_results on Kaggle) has columns like
home_team, away_team, home_score, away_score, neutral, date but **no Elo** — so we
first walk World-Football-Elo forward through history to attach each match's
PRE-match ratings, then fit the goal model on top.

Run the offline self-test (generates synthetic matches from known params and
checks they're recovered — no network/data needed):

    python -m src.models.wc_calibrate
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

try:
    from src.models.wc_lambda_engine import WorldCupLambdaEngine
except ImportError:
    from wc_lambda_engine import WorldCupLambdaEngine


REQUIRED_COLS = ("home_team", "away_team", "home_score", "away_score")


def compute_pre_match_elo(
    results: pd.DataFrame,
    seed_ratings: Optional[Dict[str, float]] = None,
    k_factor: float = 60.0,
    start_rating: float = 1500.0,
) -> pd.DataFrame:
    """
    Attach pre-match World-Football-Elo (`home_elo`, `away_elo`) to each row by
    walking the results forward in date order. Reuses the engine's own Elo update
    (`apply_results`) one match at a time so the calibration Elo and the live
    `apply_results` path can never drift apart.

    `results` needs home_team, away_team, home_score, away_score, and optionally
    `neutral` (default True) and `date` (used only for ordering).
    """
    for col in REQUIRED_COLS:
        if col not in results.columns:
            raise ValueError(f"results is missing required column '{col}'")

    df = results.copy()
    if "date" in df.columns:
        df = df.sort_values("date")
    df = df.reset_index(drop=True)
    if "neutral" not in df.columns:
        df["neutral"] = True

    engine = WorldCupLambdaEngine(ratings=dict(seed_ratings or {}),
                                  home_field_elo=0.0)  # ratings-only use here
    engine.lambda_min = 0.0  # not used here, but keep the object inert/safe

    home_elo, away_elo = [], []
    for _, row in df.iterrows():
        h, a = row["home_team"], row["away_team"]
        engine.ratings.setdefault(h, start_rating)
        engine.ratings.setdefault(a, start_rating)
        home_elo.append(engine.ratings[h])
        away_elo.append(engine.ratings[a])

        if pd.notna(row["home_score"]) and pd.notna(row["away_score"]):
            engine.apply_results([{
                "home": h, "away": a,
                "home_score": int(row["home_score"]),
                "away_score": int(row["away_score"]),
                "neutral": bool(row["neutral"]),
            }], k_factor=k_factor)

    df["home_elo"] = home_elo
    df["away_elo"] = away_elo
    return df


# Parameter names fit by the MLE, in vector order. The first four are the base
# goal map; the optional trailing three are LAMBDA_CORRECTIONS_PLAN Term 2 (the
# non-linear gap boost). Term 2 MUST be fit jointly with the base map — it and the
# linear Elo->goals scale overlap, so tuning either alone double-counts (Task 2.4).
BASE_PARAM_NAMES = ("base_total", "goal_supremacy_scale", "mismatch_bonus", "rho")
GAP_BOOST_PARAM_NAMES = ("gap_boost_threshold", "gap_boost_coef", "gap_boost_convexity")

# (x0, lower, upper) per parameter. Wide bounds around every seed (the seeds are
# guesses, not priors) so the optimiser can drive any term to ~neutral — e.g.
# gap_boost_coef -> 0 if the data doesn't support a non-linear tail (Term 2 note).
_PARAM_SPECS = {
    "base_total":          (2.6, 1.5, 4.0),
    "goal_supremacy_scale": (0.40, 0.05, 1.20),
    "mismatch_bonus":      (0.18, 0.0, 0.60),
    "rho":                 (-0.11, -0.30, 0.10),
    "gap_boost_threshold": (1.0, 0.3, 2.5),
    "gap_boost_coef":      (0.35, 0.0, 1.50),
    "gap_boost_convexity": (1.5, 1.0, 3.0),
}


def _engine_from_params(values: Dict[str, float], max_goals: int) -> WorldCupLambdaEngine:
    """Build an engine from a name->value param dict, defaulting gap-boost knobs
    so a base-only (4-param) fit reproduces the engine defaults for Term 2."""
    return WorldCupLambdaEngine(
        base_total=values["base_total"],
        goal_supremacy_scale=values["goal_supremacy_scale"],
        mismatch_bonus=max(0.0, values["mismatch_bonus"]),
        rho=values["rho"],
        max_goals=max_goals,
        **{k: values[k] for k in GAP_BOOST_PARAM_NAMES if k in values},
    )


def _nll(params: np.ndarray, df: pd.DataFrame, max_goals: int,
         names: Sequence[str]) -> float:
    """Negative log-likelihood of observed scores under the engine's matrix.

    `names` maps the flat `params` vector to engine kwargs, so the same NLL serves
    both the base-only (4-param) and the joint base+gap-boost (7-param) fits. The
    gap boost is rating-driven, so it flows through `lambdas_from_elo` here exactly
    as it does at prediction time — no MatchContext needed in the likelihood."""
    values = dict(zip(names, params))
    eng = _engine_from_params(values, max_goals)
    rho = values["rho"]
    total_ll = 0.0
    for _, row in df.iterrows():
        hs, as_ = int(row["home_score"]), int(row["away_score"])
        if hs >= max_goals or as_ >= max_goals:
            continue  # observation outside the grid; skip rather than bias
        home_field = 0.0 if row.get("neutral", True) else eng.home_field_elo
        lam_a, lam_b = eng.lambdas_from_elo(row["home_elo"], row["away_elo"], home_field)
        p = poisson.pmf(hs, lam_a) * poisson.pmf(as_, lam_b)
        p *= eng._dc.dc_tau(hs, as_, lam_a, lam_b, rho)
        total_ll += np.log(max(p, 1e-12))
    return -total_ll


def calibrate(
    results_with_elo: pd.DataFrame,
    max_goals: int = 8,
    x0: Optional[Sequence[float]] = None,
    include_gap_boost: bool = False,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    MLE-fit the engine's goal-map parameters to a results frame that already
    carries `home_elo`/`away_elo` (see compute_pre_match_elo).

    By default fits the four base params (base_total, goal_supremacy_scale,
    mismatch_bonus, rho). With `include_gap_boost=True` it ALSO fits Term 2's
    (gap_boost_threshold, gap_boost_coef, gap_boost_convexity) in the SAME
    optimisation — the only correct way to split a gap into goals between the
    linear map and the convex tail (Task 2.4). Wide bounds let the optimiser send
    gap_boost_coef to 0 if a non-linear term isn't warranted.

    Returns a dict ready to splat into WorldCupLambdaEngine(**params).
    """
    needed = set(REQUIRED_COLS) | {"home_elo", "away_elo"}
    missing = needed - set(results_with_elo.columns)
    if missing:
        raise ValueError(f"results_with_elo missing columns: {sorted(missing)}")

    df = results_with_elo.dropna(subset=["home_score", "away_score"]).reset_index(drop=True)

    names = list(BASE_PARAM_NAMES)
    if include_gap_boost:
        names += list(GAP_BOOST_PARAM_NAMES)
    if x0 is None:
        x0 = [_PARAM_SPECS[n][0] for n in names]
    bounds = [_PARAM_SPECS[n][1:] for n in names]

    res = minimize(_nll, x0=np.array(x0, dtype=float),
                   args=(df, max_goals, names),
                   method="L-BFGS-B", bounds=bounds)

    params = {n: float(v) for n, v in zip(names, res.x)}
    if verbose:
        print(f"Calibrated on {len(df)} matches (NLL={res.fun:.1f}, "
              f"converged={res.success}):")
        for k, v in params.items():
            print(f"  {k:<22} {v:.4f}")
    return params


def calibrate_from_results(
    results: pd.DataFrame,
    seed_ratings: Optional[Dict[str, float]] = None,
    k_factor: float = 60.0,
    max_goals: int = 8,
    include_gap_boost: bool = False,
    verbose: bool = True,
) -> Dict[str, float]:
    """End-to-end: raw results -> pre-match Elo -> calibrated goal params."""
    enriched = compute_pre_match_elo(results, seed_ratings, k_factor=k_factor)
    return calibrate(enriched, max_goals=max_goals,
                     include_gap_boost=include_gap_boost, verbose=verbose)


# --------------------------------------------------------------- offline self-test
def _synthesise(n: int, true_params: Dict[str, float], seed: int = 0) -> pd.DataFrame:
    """Sample n matches from an engine with known params and random Elo pairs.
    Recovering `true_params` from this set validates the calibrator end-to-end
    without any external data."""
    rng = np.random.default_rng(seed)
    eng = WorldCupLambdaEngine(**true_params)
    rows = []
    for _ in range(n):
        ea, eb = rng.normal(1750, 130, size=2)
        lam_a, lam_b = eng.lambdas_from_elo(ea, eb)
        rows.append({
            "home_team": "A", "away_team": "B",
            "home_elo": ea, "away_elo": eb,
            "home_score": int(rng.poisson(lam_a)),
            "away_score": int(rng.poisson(lam_b)),
            "neutral": True,
        })
    return pd.DataFrame(rows)


def _self_test() -> None:
    true_params = {
        "base_total": 2.7, "goal_supremacy_scale": 0.45,
        "mismatch_bonus": 0.20, "rho": -0.08,
    }
    print("=" * 60)
    print("CALIBRATION SELF-TEST (synthetic round-trip)")
    print("=" * 60)
    print("True params:", {k: round(v, 3) for k, v in true_params.items()})
    df = _synthesise(4000, true_params, seed=1)
    fitted = calibrate(df, verbose=True)
    # base_total and scale are the well-identified ones; assert they're close.
    assert abs(fitted["base_total"] - true_params["base_total"]) < 0.25, fitted
    assert abs(fitted["goal_supremacy_scale"] - true_params["goal_supremacy_scale"]) < 0.15, fitted
    print("\nRecovered the dominant parameters within tolerance. OK.")

    # Joint base + Term-2 gap-boost fit: synthesise from a known non-linear tail
    # and check the 7-param optimiser runs, converges, and still pins the
    # well-identified base params (the gap knobs are weakly identified by design).
    print("\n" + "=" * 60)
    print("JOINT base + gap-boost round-trip (7 params)")
    print("=" * 60)
    gap_true = {**true_params, "gap_boost_coef": 0.45, "gap_boost_threshold": 0.9,
                "gap_boost_convexity": 1.6}
    df2 = _synthesise(6000, gap_true, seed=3)
    fitted2 = calibrate(df2, include_gap_boost=True, verbose=True)
    assert abs(fitted2["base_total"] - true_params["base_total"]) < 0.30, fitted2
    assert abs(fitted2["goal_supremacy_scale"] - true_params["goal_supremacy_scale"]) < 0.20, fitted2
    assert set(GAP_BOOST_PARAM_NAMES) <= set(fitted2), fitted2
    print("\nJoint fit converged and recovered the base params. OK.")


if __name__ == "__main__":
    _self_test()
