"""Ad-hoc: predict a hand-supplied fixture list with the FULL model.

Full-model path:
  * Elo advanced through every result already played in the 2026 edition
    (openfootball), so ratings reflect the tournament so far.
  * Data-driven context profiles (draw_proneness + attack/defence form from
    recent internationals), so the lambda-correction layer actually fires.

No-leakage guard: any fixture in FIXTURES that is ALREADY PLAYED in the source is
excluded from BOTH the Elo update and the form corpus, so the model is never fed
the result of a match it is being asked to predict. (Residual caveat: the martj42
recent-internationals corpus behind draw_proneness/form is a separate fetch and
is not filtered — for an already-played fixture its form inputs may still reflect
that game. Predict upcoming fixtures for a fully clean read.)
"""
from src.models.wc_lambda_engine import WorldCupLambdaEngine
from src.models.wc_predict import (
    predict_fixture, build_data_profiles, _normalize_openfootball,
)
from src.fetchers.fetch_openfootball import fetch_edition

FIXTURES = [
    ("Ghana", "Panama"),
    ("Uzbekistan", "Colombia"),
]

YEAR = 2026


def _build_full_model(fixtures):
    """Full-model engine + profiles, with `fixtures` held out of all result-fed
    inputs. Returns (engine, profiles, leaked) where `leaked` is the set of
    requested pairs that were found already-played (and thus excluded)."""
    targets = {frozenset(f) for f in fixtures}
    is_target = lambda m: frozenset((m["home"], m["away"])) in targets

    engine = WorldCupLambdaEngine.from_ratings_file()
    matches = _normalize_openfootball(fetch_edition(YEAR))

    # Elo advancement — every played result EXCEPT the fixtures we're predicting.
    done = [{"home": m["home"], "away": m["away"],
             "home_score": m["home_score"], "away_score": m["away_score"],
             "neutral": m["neutral"], "host": m["host"]}
            for m in matches if m["played"] and not is_target(m)]
    if done:
        engine.apply_results(done)

    # Form/draw-proneness profiles — also blind to the target fixtures.
    safe = [m for m in matches if not is_target(m)]
    profiles = build_data_profiles(engine, safe)

    leaked = {frozenset((m["home"], m["away"]))
              for m in matches if m["played"] and is_target(m)}
    return engine, profiles, len(done), leaked


def main():
    engine, profiles, n_done, leaked = _build_full_model(FIXTURES)
    print(f"Full model: Elo advanced through {n_done} played result(s); "
          f"data-driven form/draw-proneness profiles built.")
    known = set(engine.ratings)

    for home, away in FIXTURES:
        miss = [t for t in (home, away) if t not in known]
        held_out = frozenset((home, away)) in leaked
        pred = predict_fixture(engine, home, away, neutral=True,
                               auto_context=True, profiles=profiles)
        o, ah, c = pred["one_x_two"], pred["asian_handicap"], pred.get("context", {})
        print(f"\n{'='*60}\n{home} vs {away}")
        if miss:
            print(f"  (no seed rating for {', '.join(miss)} -> defaulted to Elo 1500)")
        if held_out:
            print("  ⚠ already played in source — held out of Elo & form inputs "
                  "(martj42 form may still reflect it; not a fully clean read)")
        print(f"  Elo:  {pred['elo']['home']} vs {pred['elo']['away']}")
        print(f"  xG (lambda):  {pred['lambda']['home']} vs {pred['lambda']['away']}"
              f"   total {pred['expected_total_goals']}")
        print(f"  1X2:  {home} win {o['home_win']:.1%}  |  Draw {o['draw']:.1%}  "
              f"|  {away} win {o['away_win']:.1%}")
        pick = max(o, key=o.get)
        print(f"  PICK: {pick.replace('_',' ')}  ({o[pick]:.1%})")
        print(f"  BTTS yes {pred['btts_yes']:.1%}   O2.5 {pred['over_2_5']:.1%}   "
              f"U2.5 {pred['under_2_5']:.1%}")
        print(f"  AH line (home) {ah['line_home']:+.2f}:  "
              f"home cover {ah['home_cover']:.1%}  |  push {ah['push']:.1%}  "
              f"|  away cover {ah['away_cover']:.1%}")
        print("  Top scorelines:")
        for s in pred["top_scorelines"]:
            print(f"     {s['score']:>5}   {s['prob']:.1%}")
        if c:
            print(f"  context fired: low_block {c['low_block']} | "
                  f"draw_proneness {c['draw_proneness']} | "
                  f"attack_form {c['attack_form']} | defence_form {c['defence_form']}")
        if pred.get("input_warnings"):
            print("  ⚠ warnings:", pred["input_warnings"])


if __name__ == "__main__":
    main()
