"""
MatchContext factory  (IMPLEMENTATION_PLAN §2 Task 2.5, Phase 2)
================================================================

Computes the INPUTS to the two prediction-time context features (which are
already implemented in the engine's lambda layer) and assembles a `MatchContext`
so they fire automatically in the default prediction path. The two features have
DIFFERENT data needs — do not assume event data for both:

draw_proneness  (∈ [0,1])  — DATA-DRIVEN, batch from historical FINAL SCORES,
  zero event-data dependency. Preferred definition: *excess draws vs the model's
  own expectation* — for each of a team's recent internationals, take the draw
  probability the λ engine implies and sum to get expected draws, then compare to
  actual draws and normalise the gap into [0,1]. A simpler v1 (no engine) is the
  raw draw share over the last N games (noisier, not opponent-adjusted). Computed
  once at ingestion, refreshed as results land — NOT accrued during the tournament.

low_block  — TIERED (the precise version needs paid event data):
  1. **Manual seed** (guaranteed fallback): hand-labelled in wc_team_profiles.json.
  2. **Box-score proxy** (cheap data): low possession + many shots conceded + few
     goals/xG conceded. Needs possession/shots-against (API-Football tier) which
     is NOT ingested yet — `low_block_box_score_proxy` returns None until it is.
  3. **Event-data version** (upgrade): opponent shot volume vs xG/shot, PPDA,
     line height (Sportmonks/StatsBomb/Opta). Not implemented; hook documented.
  Live in-tournament results are ADJUSTMENT ONLY (a team plays 3 group games — you
  cannot learn its style here): they may strengthen/relax a SEEDED flag, never
  DISCOVER a new low_block team. This is the USA-Paraguay guard rail.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

try:  # normal package import
    from src.models.wc_lambda_engine import MatchContext
except ImportError:  # fallback when run from within src/models
    from wc_lambda_engine import MatchContext

PROFILES_PATH = os.path.join(os.path.dirname(__file__), "wc_team_profiles.json")
HOSTS_2026 = {"USA", "Canada", "Mexico"}

# ⚠ UNFITTED GUESSES — TODO(Phase 7): tune against held-out results / the live
#   tracker. Not data-derived; only shape the normalisations sensibly.
DRAW_PRONENESS_N_RECENT = 20       # window of a team's most recent internationals
DRAW_PRONENESS_PRIOR_GAMES = 5.0   # shrink toward 0 when the sample is small
DRAW_EXCESS_FULLSCALE = 0.18       # excess-draw gap (preferred) mapped to dp == 1
BASELINE_DRAW_RATE = 0.26          # v1: typical international draw rate
DRAW_SHARE_FULLSCALE = 0.60        # v1: draw share mapped to dp == 1
LOW_BLOCK_RELAX_AVG_GA = 2.0       # live adjust: relax a seeded block shipping >2 GA/game
FORM_WINDOW = 5                    # Term 3: short-window form lookback (internationals)
FORM_PRIOR_GAMES = 3.0             # Term 3: shrink the form ratio toward 1.0 for
                                   # small samples (only ~5 games -> do not over-react)

_profiles_cache: Optional[Dict] = None


# ------------------------------------------------------------------ profiles file
def load_profiles(path: str = PROFILES_PATH) -> Dict:
    """Load (and cache) the curated profiles file. Missing file -> neutral
    defaults, so the factory degrades to no-op context."""
    global _profiles_cache
    fallback = {"profiles": {}, "defaults": {"low_block": False, "high_line": False}}
    if path != PROFILES_PATH:
        if not os.path.exists(path):
            return fallback
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    if _profiles_cache is None:
        if not os.path.exists(path):
            return fallback
        with open(path, "r", encoding="utf-8") as f:
            _profiles_cache = json.load(f)
    return _profiles_cache


def _profile_for(team: str, profiles: Dict) -> Dict:
    """Merge a team's profile over the defaults (absent fields -> neutral)."""
    defaults = profiles.get("defaults", {})
    float_keys = ("draw_proneness", "attack_form", "defence_form")
    bool_keys = ("low_block", "high_line")
    merged = {
        "draw_proneness": float(defaults.get("draw_proneness", 0.0)),
        "attack_form": float(defaults.get("attack_form", 1.0)),
        "defence_form": float(defaults.get("defence_form", 1.0)),
        "low_block": bool(defaults.get("low_block", False)),
        "high_line": bool(defaults.get("high_line", False)),
    }
    p = profiles.get("profiles", {}).get(team)
    if p:
        for k in float_keys + bool_keys:
            if k in p:
                merged[k] = float(p[k]) if k in float_keys else bool(p[k])
    return merged


# ----------------------------------------------------- draw_proneness (data-driven)
def _scores(r: Dict):
    """Pull a (home, away) final score out of either match row shape
    (openfootball uses hs/as_; the normalized/football-data shape uses
    home_score/away_score). Returns (None, None) for unplayed rows."""
    hs = r.get("hs", r.get("home_score"))
    as_ = r.get("as_", r.get("away_score"))
    return hs, as_


def derive_draw_proneness(
    team: str,
    results: List[Dict],
    engine=None,
    n_recent: int = DRAW_PRONENESS_N_RECENT,
) -> float:
    """draw_proneness in [0,1] from a team's recent FINAL SCORES.

    With an `engine`, uses the preferred opponent-adjusted definition (excess
    draws vs the λ engine's implied draw probability). Without one, falls back to
    the v1 raw-draw-share heuristic. Either way the result is shrunk toward 0 for
    small samples. Zero event-data dependency."""
    rows = []
    for r in results:
        if team not in (r.get("home"), r.get("away")):
            continue
        hs, as_ = _scores(r)
        if hs is None or as_ is None:
            continue
        rows.append(r)
    rows.sort(key=lambda r: r.get("date") or "")
    if n_recent:
        rows = rows[-n_recent:]
    g = len(rows)
    if g == 0:
        return 0.0

    draws = sum(1 for r in rows if _scores(r)[0] == _scores(r)[1])

    if engine is not None:
        # Preferred: excess draws over what the model expected.
        expected = 0.0
        for r in rows:
            try:
                p = engine.match_probabilities(r["home"], r["away"])
                expected += float(p["p_draw"])
            except Exception:
                expected += draws / g  # neutral contribution if a team is unrated
        gap = (draws - expected) / g
        dp = gap / DRAW_EXCESS_FULLSCALE
    else:
        # v1: raw draw share, re-based on the typical international draw rate.
        share = draws / g
        dp = (share - BASELINE_DRAW_RATE) / (DRAW_SHARE_FULLSCALE - BASELINE_DRAW_RATE)

    dp = max(0.0, dp)
    shrink = g / (g + DRAW_PRONENESS_PRIOR_GAMES)
    return float(min(1.0, dp * shrink))


# ----------------------------------------------------- short-window form (Term 3)
def derive_form(
    team: str,
    results: List[Dict],
    engine=None,
    n_recent: int = FORM_WINDOW,
) -> "tuple[float, float]":
    """Opponent-adjusted (attack_form, defence_form) ratios for a team over its
    last `n_recent` internationals, each centred on 1.0 (LAMBDA_CORRECTIONS_PLAN
    Term 3, Task 3.1).

    attack_form  = recent goals SCORED / the λ the team *should* have scored given
                   its opponents (the engine's rating-driven base λ for that side);
    defence_form = recent goals CONCEDED / the λ it *should* have conceded.
    <1 => misfiring / tight, >1 => hot / leaky.

    Needs an `engine` to compute the opponent-adjusted expectation; without one
    (or with no usable history) it returns the neutral (1.0, 1.0) — a Term-3
    no-op, which is also what preserves the ctx=None == pure-rating contract.
    Ratios are shrunk toward 1.0 for small samples (FORM_PRIOR_GAMES) so a single
    fluke result cannot swing λ. Zero event-data dependency (final scores only)."""
    if engine is None:
        return 1.0, 1.0

    rows = []
    for r in results:
        if team not in (r.get("home"), r.get("away")):
            continue
        hs, as_ = _scores(r)
        if hs is None or as_ is None:
            continue
        rows.append(r)
    rows.sort(key=lambda r: r.get("date") or "")
    if n_recent:
        rows = rows[-n_recent:]
    g = len(rows)
    if g == 0:
        return 1.0, 1.0

    gf = ga = exp_gf = exp_ga = 0.0
    used = 0
    for r in rows:
        home, away = r.get("home"), r.get("away")
        hs, as_ = _scores(r)
        try:
            lam_h, lam_a = engine.expected_goals(home, away)
        except Exception:
            continue  # unrated opponent -> no usable expectation, skip this game
        if home == team:
            gf += hs; ga += as_; exp_gf += lam_h; exp_ga += lam_a
        else:
            gf += as_; ga += hs; exp_gf += lam_a; exp_ga += lam_h
        used += 1

    if used == 0 or exp_gf <= 0.0 or exp_ga <= 0.0:
        return 1.0, 1.0

    atk = gf / exp_gf
    dfn = ga / exp_ga
    shrink = used / (used + FORM_PRIOR_GAMES)
    atk = 1.0 + shrink * (atk - 1.0)
    dfn = 1.0 + shrink * (dfn - 1.0)
    return float(atk), float(dfn)


# --------------------------------------------------------------- low_block (tiered)
def low_block_box_score_proxy(stats: Optional[Dict]) -> Optional[bool]:
    """Tier 2: approximate low_block from cheap box-score data — low possession,
    many shots conceded, few goals conceded. Returns None when the required
    stats are absent (the case today: possession/shots-against are NOT ingested),
    so callers fall back to the manual seed. `stats` keys: possession (%),
    shots_against, goals_against, games."""
    if not stats:
        return None
    needed = ("possession", "shots_against", "goals_against", "games")
    if any(stats.get(k) is None for k in needed):
        return None
    g = stats["games"] or 1
    poss = stats["possession"]
    sa = stats["shots_against"] / g
    ga = stats["goals_against"] / g
    return bool(poss < 45.0 and sa >= 13.0 and ga <= 1.2)


def _adjust_low_block(seeded: bool, team: str, current_results: Optional[List[Dict]]) -> bool:
    """Live = adjustment only. May RELAX a seeded block that is shipping goals in
    the current tournament; NEVER promotes an unseeded team to low_block."""
    if not seeded or not current_results:
        return bool(seeded)
    ga = games = 0
    for r in current_results:
        if team not in (r.get("home"), r.get("away")):
            continue
        hs, as_ = _scores(r)
        if hs is None or as_ is None:
            continue
        ga += as_ if r.get("home") == team else hs
        games += 1
    if games and (ga / games) > LOW_BLOCK_RELAX_AVG_GA:
        return False  # block isn't holding -> relax
    return True


def resolve_low_block(
    team: str,
    profiles: Dict,
    boxscore: Optional[Dict] = None,
    current_results: Optional[List[Dict]] = None,
) -> bool:
    """Combine the tiers: manual seed OR box-score proxy (discovery sources),
    then a live downgrade-only adjustment. Guaranteed to resolve from the manual
    seed alone when no box-score/event data exists."""
    seed = _profile_for(team, profiles)["low_block"]
    proxy = low_block_box_score_proxy(boxscore.get(team) if boxscore else None)
    flag = bool(seed) or (proxy is True)
    return _adjust_low_block(flag, team, current_results)


# ---------------------------------------------------------------- profile assembly
def build_profiles(
    history: Optional[List[Dict]] = None,
    *,
    engine=None,
    current_results: Optional[List[Dict]] = None,
    boxscore: Optional[Dict] = None,
    teams: Optional[set] = None,
    profiles_path: str = PROFILES_PATH,
) -> Dict:
    """Batch-compute a full profiles dict (same shape as the file) from data:
    data-driven draw_proneness over `history` (+ current_results), tiered
    low_block. Pass `teams` to restrict the (potentially expensive) computation
    to a known set — e.g. just the current fixtures' sides; the seeded teams are
    always included. Pass the result to `build_match_context(..., profiles=...)`."""
    base = load_profiles(profiles_path)
    history = list(history or [])
    pooled = history + list(current_results or [])

    want = set(base.get("profiles", {}).keys())  # always include manual seeds
    if teams is not None:
        want |= set(teams)
    else:
        for r in pooled:
            want.add(r.get("home"))
            want.add(r.get("away"))
    want.discard(None)

    out = {}
    for t in want:
        atk_form, dfn_form = derive_form(t, pooled, engine=engine)
        out[t] = {
            "draw_proneness": derive_draw_proneness(t, pooled, engine=engine),
            "attack_form": atk_form,
            "defence_form": dfn_form,
            "low_block": resolve_low_block(t, base, boxscore=boxscore,
                                           current_results=current_results),
            "high_line": _profile_for(t, base)["high_line"],
        }
    return {"profiles": out, "defaults": base.get("defaults", {})}


def build_match_context(
    home: str,
    away: str,
    *,
    stage: str = "group",
    knockout: bool = False,
    host: Optional[str] = None,
    must_win_home: bool = False,
    must_win_away: bool = False,
    profiles: Optional[Dict] = None,
) -> MatchContext:
    """Assemble a MatchContext for `home` (axis A) vs `away` (axis B). Pass a
    `profiles` dict from `build_profiles` for data-driven draw_proneness; omitting
    it uses the file (manual low_block seeds; draw_proneness 0 until computed)."""
    profiles = profiles if profiles is not None else load_profiles()
    pa = _profile_for(home, profiles)
    pb = _profile_for(away, profiles)

    return MatchContext(
        low_block_a=pa["low_block"],
        low_block_b=pb["low_block"],
        draw_proneness_a=pa["draw_proneness"],
        draw_proneness_b=pb["draw_proneness"],
        high_line_a=pa["high_line"],
        high_line_b=pb["high_line"],
        must_win_a=must_win_home,
        must_win_b=must_win_away,
        attack_form_a=pa["attack_form"],
        attack_form_b=pb["attack_form"],
        defence_form_a=pa["defence_form"],
        defence_form_b=pb["defence_form"],
        stage="knockout" if knockout else stage,
    )
