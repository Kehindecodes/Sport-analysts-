"""
World Cup fixture predictor  (IMPLEMENTATION_PLAN §5 — live single-fixture use)
==============================================================================

Ties the data layer to the engine:

    fetch_worldcup_matches  ->  engine.apply_results(played)  ->  current Elo
                                                                       |
                                                                       v
                                          match_probabilities for each upcoming fixture

So predictions reflect the tournament *so far*: every finished result has already
walked the ratings forward before any upcoming game is priced.

CLI:
    # offline, from the bundled sample (no API key needed):
    python -m src.models.wc_predict --source local:src/fetchers/sample_worldcup_matches.json
    python -m src.models.wc_predict --source local:src/fetchers/sample_worldcup_matches.json --date 2026-06-15
    # one specific fixture:
    python -m src.models.wc_predict --home Argentina --away Mexico
    # live (needs FOOTBALL_DATA_API_KEY):
    python -m src.models.wc_predict --date 2026-06-15
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Optional

try:
    from src.models.wc_lambda_engine import WorldCupLambdaEngine, MatchContext
    from src.models.wc_context import (
        build_match_context, build_profiles, check_input_completeness,
    )
    from src.models.wc_orchestrator import (
        resolution_from_read, build_dampening_source, low_block_activated,
    )
    from src.fetchers.fetch_worldcup import (
        fetch_worldcup_matches, played_results, upcoming,
    )
    from src.fetchers.fetch_openfootball import fetch_edition
    from src.fetchers.fetch_rezarahiminia import fetch_rezarahiminia_matches
    from src.fetchers.fetch_martj42 import recent_international_results
except ImportError:  # running from within src/
    from wc_lambda_engine import WorldCupLambdaEngine, MatchContext
    from wc_context import (
        build_match_context, build_profiles, check_input_completeness,
    )
    from wc_orchestrator import (
        resolution_from_read, build_dampening_source, low_block_activated,
    )
    import sys, os
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "fetchers"))
    from fetch_worldcup import fetch_worldcup_matches, played_results, upcoming
    from fetch_openfootball import fetch_edition
    from fetch_rezarahiminia import fetch_rezarahiminia_matches
    from fetch_martj42 import recent_international_results

HOSTS_2026 = {"USA", "Canada", "Mexico"}

# Recent-form window (years) for draw_proneness — martj42 internationals.
HISTORY_YEARS_BACK = 4


def load_history_results(years_back: int = HISTORY_YEARS_BACK) -> List[Dict]:
    """Recent internationals (all competitions) for data-driven draw_proneness,
    from martj42. Best-effort: a network failure yields an empty corpus (so
    draw_proneness degrades to 0) rather than crashing the prediction."""
    try:
        return recent_international_results(years_back=years_back)
    except Exception:
        return []


def build_data_profiles(engine, current_matches=None) -> Dict:
    """Batch-build the team profiles (data-driven draw_proneness from recent
    martj42 form + tiered low_block) for the teams in the current fixtures."""
    current_matches = current_matches or []
    current = [m for m in current_matches if m.get("played")]
    teams = {t for m in current_matches for t in (m.get("home"), m.get("away")) if t}
    return build_profiles(load_history_results(), engine=engine,
                          current_results=current, teams=teams or None)


def build_engine_with_state(
    source: Optional[str] = None,
    competition: str = "WC",
    api_key: Optional[str] = None,
    **engine_kwargs,
) -> "tuple[WorldCupLambdaEngine, List[Dict]]":
    """Engine seeded from wc_elo_ratings.json, advanced by all played results.
    Returns (engine, all_matches)."""
    engine = WorldCupLambdaEngine.from_ratings_file(**engine_kwargs)
    matches = fetch_worldcup_matches(competition, source=source, api_key=api_key)
    done = played_results(matches)
    if done:
        engine.apply_results(done)
    return engine, matches


def is_placeholder_team(name: str) -> bool:
    """openfootball knockout slots use codes, not teams: '2A', '1E', 'W74',
    'L101', '3A/B/C/D/F'. Real national-team names never start with a digit,
    are never 'W'/'L'+digits, and contain no '/'."""
    n = (name or "").strip()
    if not n or "/" in n:
        return True
    if n[0].isdigit():
        return True
    if len(n) <= 4 and n[0] in "WL" and n[1:].isdigit():
        return True
    return False


def _normalize_openfootball(rows: List[Dict]) -> List[Dict]:
    """openfootball rows -> the match shape the predictor/endpoint expect
    (adds neutral/host from the 2026 co-hosts, renames hs/as_)."""
    out = []
    for r in rows:
        host = (r["home"] if r["home"] in HOSTS_2026
                else r["away"] if r["away"] in HOSTS_2026 else None)
        out.append({
            "home": r["home"], "away": r["away"],
            "home_score": r["hs"], "away_score": r["as_"],
            "date": r["date"], "stage": r["stage"],
            "knockout": r["knockout"], "played": r["played"],
            "neutral": host is None, "host": host,
        })
    return out


def build_engine_openfootball(
    year: int = 2026, **engine_kwargs,
) -> "tuple[WorldCupLambdaEngine, List[Dict]]":
    """Default live source: openfootball edition `year`. Engine seeded from
    wc_elo_ratings.json and advanced through every result already played.
    Returns (engine, all_matches) in the normalized match shape."""
    engine = WorldCupLambdaEngine.from_ratings_file(**engine_kwargs)
    matches = _normalize_openfootball(fetch_edition(year))
    done = [{"home": m["home"], "away": m["away"],
             "home_score": m["home_score"], "away_score": m["away_score"],
             "neutral": m["neutral"], "host": m["host"]}
            for m in matches if m["played"]]
    if done:
        engine.apply_results(done)
    return engine, matches


def build_engine_rezarahiminia(
    **engine_kwargs,
) -> "tuple[WorldCupLambdaEngine, List[Dict]]":
    """Opt-in secondary source: rezarahiminia/worldcup2026 fixtures. Engine seeded
    from wc_elo_ratings.json and advanced through any finished results (currently
    none — this snapshot is fixtures-only with TBD playoff slots; openfootball
    remains the preferred live source). Returns (engine, all_matches)."""
    engine = WorldCupLambdaEngine.from_ratings_file(**engine_kwargs)
    matches = fetch_rezarahiminia_matches()
    done = [{"home": m["home"], "away": m["away"],
             "home_score": m["hs"], "away_score": m["as_"],
             "neutral": m["neutral"], "host": m["host"]}
            for m in matches if m["played"] and not m.get("tbd")]
    if done:
        engine.apply_results(done)
    return engine, matches


class InputIncomplete(RuntimeError):
    """Task 8.3: raised in strict mode when a fixture's correction inputs are
    unresolved for a hard-gated (manual low-block seed) team — block the
    prediction rather than silently shipping the base-model numbers."""


def predict_fixture(engine: WorldCupLambdaEngine, home: str, away: str,
                    neutral: bool = True, host: Optional[str] = None,
                    knockout: bool = False,
                    ctx: Optional[MatchContext] = None,
                    auto_context: bool = True,
                    profiles: Optional[Dict] = None,
                    strict_inputs: bool = False,
                    tactical_read: Optional[Dict] = None) -> Dict:
    # Phase 2.5 factory: auto-derive the prediction-time context (low_block,
    # draw_proneness, ...) so the features fire in the default path. Pass
    # `profiles` (from build_data_profiles) for data-driven draw_proneness;
    # pass `ctx` to override, or `auto_context=False` to opt out (reproduces the
    # pre-factory rating-only prediction). An optional `tactical_read` (agent
    # Pass-0 output) overrides the proxy-ladder low_block / form when confident.
    if ctx is None and auto_context:
        ctx = build_match_context(home, away, knockout=knockout, host=host,
                                  profiles=profiles, tactical_read=tactical_read)
    p = engine.match_probabilities(home, away, neutral=neutral, host=host, ctx=ctx)
    ah = p["asian_handicap"]

    def r(x, n=4):  # plain-float round so the payload is JSON-serialisable
        return round(float(x), n)

    out = {
        "fixture": f"{home} vs {away}",
        "stage": "knockout" if knockout else "group",
        "elo": {"home": r(p["elo_a"], 1), "away": r(p["elo_b"], 1)},
        "lambda": {"home": r(p["lambda_a"], 2), "away": r(p["lambda_b"], 2)},
        # 1X2 is the 90-minute (regulation) market — valid in both stages.
        "one_x_two": {
            "home_win": r(p["p_a_win"]),
            "draw": r(p["p_draw"]),
            "away_win": r(p["p_b_win"]),
        },
        "btts_yes": r(p["btts_overlay"]),
        "over_2_5": r(p["goals"]["over_2.5"]),
        "under_2_5": r(p["goals"]["under_2.5"]),
        "first_half": {k: r(v) for k, v in p["first_half"].items()},
        "expected_total_goals": r(p["expected_total_goals"], 2),
        "asian_handicap": {
            "line_home": r(ah["line_team_a"], 2),
            "home_cover": r(ah["team_a_cover_prob"]),
            "push": r(ah["push_prob"]),
            "away_cover": r(ah["team_b_cover_prob"]),
        },
        "top_scorelines": [{"score": s, "prob": r(v)} for s, v in p["top_scorelines"]],
    }
    # Surface which context flags fired so the dampener's effect is auditable.
    if ctx is not None:
        def _ll(flag, likelihood):  # effective low-block likelihood (audit only)
            return r(likelihood) if likelihood is not None else (1.0 if flag else 0.0)
        out["context"] = {
            "low_block": {"home": ctx.low_block_a, "away": ctx.low_block_b},
            "low_block_likelihood": {
                "home": _ll(ctx.low_block_a, ctx.low_block_likelihood_a),
                "away": _ll(ctx.low_block_b, ctx.low_block_likelihood_b),
            },
            "low_block_source": {"home": ctx.low_block_source_a,
                                 "away": ctx.low_block_source_b},
            "draw_proneness": {"home": ctx.draw_proneness_a, "away": ctx.draw_proneness_b},
            "attack_form": {"home": r(ctx.attack_form_a), "away": r(ctx.attack_form_b)},
            "defence_form": {"home": r(ctx.defence_form_a), "away": r(ctx.defence_form_b)},
            "stage": ctx.stage,
        }
        # Task O.5: dampening_source provenance — REQUIRED on every prediction, so a
        # dampened number is always traceable to the tier that produced it. The
        # `tactical_read` (if any) drove ctx via build_match_context; absent one this
        # is the proxy ladder by design (not a degraded failure).
        resolution = resolution_from_read(tactical_read)
        pmap = (profiles or {}).get("profiles", {})

        def _src(team):
            p = pmap.get(team, {})
            return (p.get("form_source", "defaulted"),
                    bool(p.get("low_block_seeded", p.get("low_block", False))))

        fs_h, seed_h = _src(home)
        fs_a, seed_a = _src(away)
        out["dampening_source"] = build_dampening_source(
            ctx, resolution,
            underdog_is_home=p["p_a_win"] < p["p_b_win"],
            activated=low_block_activated(engine, home, away, ctx, neutral, host),
            form_source_home=fs_h, form_source_away=fs_a,
            form_seeded_home=seed_h, form_seeded_away=seed_a)
    # Task 8.3 input-completeness guard: never silently ship the base model on a
    # fixture whose correction inputs (form / low_block) were left unresolved.
    if auto_context:
        gate = check_input_completeness(home, away, profiles)
        if gate["errors"] and strict_inputs:
            raise InputIncomplete(
                f"{home} vs {away}: " + "; ".join(gate["errors"])
            )
        warns = [f"ERROR: {e}" for e in gate["errors"]] + gate["warnings"]
        if warns:
            out["input_warnings"] = warns

    # In a knockout, a draw isn't a result — add who progresses (ET + penalties).
    if knockout:
        p_h_adv, p_a_adv = engine.knockout_win_probability(
            home, away, neutral=neutral, host=host)
        out["to_advance"] = {"home": r(p_h_adv), "away": r(p_a_adv)}
    return out


def _print(pred: Dict) -> None:
    o = pred["one_x_two"]
    ah = pred["asian_handicap"]
    tag = " [KNOCKOUT]" if pred.get("stage") == "knockout" else ""
    print(f"\n{pred['fixture']}{tag}   (Elo {pred['elo']['home']} vs {pred['elo']['away']}"
          f" | xG {pred['lambda']['home']} vs {pred['lambda']['away']})")
    print(f"  1X2 (90'):  H {o['home_win']:.1%}  D {o['draw']:.1%}  A {o['away_win']:.1%}")
    if "to_advance" in pred:
        print(f"  to advance: {pred['to_advance']['home']:.1%} / "
              f"{pred['to_advance']['away']:.1%}  (incl. ET + penalties)")
    print(f"  BTTS {pred['btts_yes']:.1%}  O2.5 {pred['over_2_5']:.1%}  "
          f"xG total {pred['expected_total_goals']}")
    print(f"  AH home {ah['line_home']:+.1f}: cover {ah['home_cover']:.1%} "
          f"push {ah['push']:.1%} away {ah['away_cover']:.1%}")
    print("  scores: " + ", ".join(f"{s['score']} {s['prob']:.0%}"
                                    for s in pred["top_scorelines"]))
    if pred.get("input_warnings"):
        print("  ⚠ INPUT WARNINGS: " + "; ".join(pred["input_warnings"]))


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Predict World Cup fixtures.")
    ap.add_argument("--source", default=None,
                    help="local:<path> for offline data, or 'rezarahiminia' for the "
                         "secondary fixtures source (default: openfootball)")
    ap.add_argument("--competition", default="WC")
    ap.add_argument("--date", default=None, help="predict upcoming fixtures on YYYY-MM-DD")
    ap.add_argument("--home", default=None, help="one-off fixture: home team")
    ap.add_argument("--away", default=None, help="one-off fixture: away team")
    ap.add_argument("--host", default=None, help="host nation (gets the venue edge)")
    ap.add_argument("--knockout", action="store_true",
                    help="one-off fixture is a knockout (adds to-advance via ET + penalties)")
    args = ap.parse_args()

    # No --source given -> keyless openfootball (the module's default live source);
    # --source local:<path> (or a FOOTBALL_DATA_API_KEY) routes through football-data.
    def _build():
        if args.source == "rezarahiminia":
            return build_engine_rezarahiminia()
        if args.source:
            return build_engine_with_state(source=args.source, competition=args.competition)
        return build_engine_openfootball(2026)

    if args.home and args.away:
        # One specific fixture; still ingest any available results for current Elo.
        engine, matches = _build()
        profiles = build_data_profiles(engine, matches)
        neutral = args.host not in (args.home, args.away)
        _print(predict_fixture(engine, args.home, args.away,
                               neutral=neutral, host=args.host,
                               knockout=args.knockout, profiles=profiles))
        return

    engine, matches = _build()
    profiles = build_data_profiles(engine, matches)
    fixtures = upcoming(matches, args.date)
    done = sum(1 for m in matches if m["played"])
    print(f"Ratings advanced through {done} played match(es). "
          f"{len(fixtures)} upcoming fixture(s)"
          f"{f' on {args.date}' if args.date else ''}:")
    for m in fixtures:
        if m.get("tbd"):  # unresolved playoff slot (rezarahiminia) — not a real fixture
            continue
        _print(predict_fixture(engine, m["home"], m["away"],
                               neutral=m["neutral"], host=m["host"],
                               knockout=m.get("knockout", False), profiles=profiles))


if __name__ == "__main__":
    _cli()
