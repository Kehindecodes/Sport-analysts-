"""
Sanity tests for the World Cup Lambda Engine.

Run directly (no pytest needed):

    python -m src.models.test_wc_lambda_engine

or under pytest:

    python -m pytest src/models/test_wc_lambda_engine.py
"""

from __future__ import annotations

import random

try:
    from src.models.wc_lambda_engine import WorldCupLambdaEngine, MatchContext
    from src.models.wc_select import select_pick
    from src.models.wc_serialize import build_agent_payload
    from src.models.wc_context import (
        build_match_context, derive_draw_proneness, derive_form,
        resolve_low_block, resolve_low_block_with_source, load_profiles,
        recent_defence_collapse, low_block_box_score_proxy, build_profiles,
        check_input_completeness, apply_tactical_read,
    )
    from src.models.wc_predict import predict_fixture, InputIncomplete
except ImportError:
    from wc_lambda_engine import WorldCupLambdaEngine, MatchContext
    from wc_select import select_pick
    from wc_serialize import build_agent_payload
    from wc_context import (
        build_match_context, derive_draw_proneness, derive_form,
        resolve_low_block, resolve_low_block_with_source, load_profiles,
        recent_defence_collapse, low_block_box_score_proxy, build_profiles,
        check_input_completeness, apply_tactical_read,
    )
    from wc_predict import predict_fixture, InputIncomplete


def _engine() -> WorldCupLambdaEngine:
    # Fixed, self-contained ratings so tests don't depend on the JSON file.
    return WorldCupLambdaEngine(ratings={
        "Strong": 2000.0,
        "Strong2": 2000.0,
        "Mid": 1750.0,
        "Weak": 1500.0,
    })


def test_score_matrix_sums_to_one():
    eng = _engine()
    m = eng.score_matrix("Strong", "Weak")
    assert abs(m.sum() - 1.0) < 1e-9, m.sum()


def test_neutral_equal_elo_is_symmetric():
    eng = _engine()
    lam_a, lam_b = eng.expected_goals("Strong", "Strong2", neutral=True)
    assert abs(lam_a - lam_b) < 1e-9, (lam_a, lam_b)
    pred = eng.match_probabilities("Strong", "Strong2", neutral=True)
    assert abs(pred["p_a_win"] - pred["p_b_win"]) < 1e-6, pred


def test_win_prob_monotonic_in_elo():
    eng = _engine()
    vs_weak = eng.match_probabilities("Strong", "Weak")["p_a_win"]
    vs_mid = eng.match_probabilities("Strong", "Mid")["p_a_win"]
    vs_equal = eng.match_probabilities("Strong", "Strong2")["p_a_win"]
    assert vs_weak > vs_mid > vs_equal, (vs_weak, vs_mid, vs_equal)


def test_stronger_team_has_higher_lambda():
    eng = _engine()
    lam_s, lam_w = eng.expected_goals("Strong", "Weak")
    assert lam_s > lam_w


def test_one_x_two_sums_to_one():
    eng = _engine()
    p = eng.match_probabilities("Strong", "Mid")
    s = p["p_a_win"] + p["p_draw"] + p["p_b_win"]
    assert abs(s - 1.0) < 1e-6, s


def test_knockout_probabilities_sum_to_one():
    eng = _engine()
    p_a, p_b = eng.knockout_win_probability("Strong", "Weak")
    assert abs((p_a + p_b) - 1.0) < 1e-9
    assert p_a > p_b  # stronger side more likely to advance


def test_knockout_simulation_never_draws():
    eng = _engine()
    rng = random.Random(1)
    for _ in range(500):
        res = eng.simulate_match("Mid", "Weak", knockout=True, rng=rng)
        assert res["winner"] in ("Mid", "Weak"), res


def test_host_bonus_helps_host():
    eng = _engine()
    neutral = eng.match_probabilities("Mid", "Strong", neutral=True)["p_a_win"]
    hosted = eng.match_probabilities("Mid", "Strong", neutral=True, host="Mid")["p_a_win"]
    assert hosted > neutral


def test_tournament_title_probs_sum_to_one():
    # Distinct team names across both groups keep the tally unambiguous.
    eng2 = WorldCupLambdaEngine(ratings={
        "T1": 1900, "T2": 1850, "T3": 1700, "T4": 1600,
        "T5": 1880, "T6": 1820, "T7": 1680, "T8": 1550,
    })
    groups = {
        "A": ["T1", "T2", "T3", "T4"],
        "B": ["T5", "T6", "T7", "T8"],
    }
    res = eng2.simulate_tournament(groups, n_sims=300, seed=7)
    total = sum(v["champion"] for v in res.values())
    assert abs(total - 1.0) < 1e-9, total
    # Every team should appear in the tally.
    assert len(res) == 8


def test_apply_results_moves_elo_correctly():
    eng = _engine()
    before_w = eng.elo("Weak")
    before_s = eng.elo("Strong")
    # Weak beats Strong: Weak's Elo must rise, Strong's must fall, conserving sum.
    eng.apply_results([{"home": "Weak", "away": "Strong",
                        "home_score": 2, "away_score": 0}])
    assert eng.elo("Weak") > before_w
    assert eng.elo("Strong") < before_s
    assert abs((eng.elo("Weak") + eng.elo("Strong")) - (before_w + before_s)) < 1e-6


def test_apply_results_skips_unplayed():
    eng = _engine()
    before = dict(eng.ratings)
    eng.apply_results([{"home": "Weak", "away": "Strong",
                        "home_score": None, "away_score": None}])
    assert eng.ratings == before


def test_apply_results_invalidates_cache():
    eng = _engine()
    p1 = eng.match_probabilities("Strong", "Weak")["p_a_win"]
    eng.apply_results([{"home": "Weak", "away": "Strong",
                        "home_score": 3, "away_score": 0}])
    p2 = eng.match_probabilities("Strong", "Weak")["p_a_win"]
    assert p2 < p1  # Strong got weaker, so its win prob drops


def test_asian_handicap_sums_to_one():
    eng = _engine()
    p = eng.match_probabilities("Strong", "Weak")
    ah = p["asian_handicap"]
    total = ah["team_a_cover_prob"] + ah["push_prob"] + ah["team_b_cover_prob"]
    assert abs(total - 1.0) < 1e-6, ah
    # Favourite's line is negative (gives goals).
    assert ah["line_team_a"] <= 0


# ---------------------------------------------------------- Phase 2.5: context features
def test_ctx_none_matches_default_ctx():
    # An all-defaults MatchContext must reproduce the pure rating-driven lambdas.
    eng = _engine()
    base = eng.expected_goals("Strong", "Weak")
    with_ctx = eng.expected_goals("Strong", "Weak", ctx=MatchContext())
    assert base == with_ctx, (base, with_ctx)


def test_low_block_dampens_favourite():
    # Favourite (Strong) vs a low_block underdog (Weak) -> lower favourite lambda.
    eng = _engine()
    lam_a, _ = eng.expected_goals("Strong", "Weak")
    lam_a_lb, _ = eng.expected_goals(
        "Strong", "Weak", ctx=MatchContext(low_block_b=True))
    assert lam_a_lb < lam_a, (lam_a, lam_a_lb)


def test_low_block_does_not_fire_on_open_underdog():
    # USA-Paraguay guard rail: an OPEN underdog (no low_block flag on the
    # underdog) must NOT dampen the favourite. Flagging the FAVOURITE is a no-op.
    eng = _engine()
    lam_a, _ = eng.expected_goals("Strong", "Weak")
    lam_a_open, _ = eng.expected_goals(
        "Strong", "Weak", ctx=MatchContext(low_block_a=True))  # fav flagged, not underdog
    assert lam_a_open == lam_a, (lam_a, lam_a_open)


def test_draw_proneness_compresses_supremacy():
    eng = _engine()
    lam_a, lam_b = eng.expected_goals("Strong", "Weak")
    lam_a2, lam_b2 = eng.expected_goals(
        "Strong", "Weak", ctx=MatchContext(draw_proneness_b=1.0))
    assert abs(lam_a2 - lam_b2) < abs(lam_a - lam_b), (lam_a, lam_b, lam_a2, lam_b2)


# ----------------------------------------------------------------- Phase 4: markets
def test_total_goals_lines_consistent():
    eng = _engine()
    p = eng.match_probabilities("Strong", "Mid")
    tg = p["total_goals_lines"]
    for line in (1.5, 2.5, 3.5):
        assert abs(tg[line]["over"] + tg[line]["under"] - 1.0) < 1e-9
    assert tg[1.5]["over"] > tg[2.5]["over"] > tg[3.5]["over"]


def test_first_half_probs_sum_to_one_and_more_draws():
    eng = _engine()
    p = eng.match_probabilities("Strong", "Weak")
    fh = p["first_half"]
    assert abs(fh["home"] + fh["draw"] + fh["away"] - 1.0) < 1e-6, fh
    # Fewer goals in 45' => more draws than the full match.
    assert fh["draw"] > p["p_draw"], (fh["draw"], p["p_draw"])


def test_btts_overlay_monotonic_for_open_game():
    eng = _engine()
    open_ctx = MatchContext(high_line_a=True, high_line_b=True,
                            must_win_a=True, must_win_b=True)
    p = eng.match_probabilities("Strong", "Strong2", ctx=open_ctx)
    assert p["btts_overlay"] >= p["btts"], (p["btts_overlay"], p["btts"])
    # With no context the overlay is a no-op (equals the raw matrix BTTS).
    p0 = eng.match_probabilities("Strong", "Strong2")
    assert abs(p0["btts_overlay"] - p0["btts"]) < 1e-12


# ----------------------------------------------------------------- Phase 5: pick
def test_select_pick_below_floor_is_no_bet():
    # Synthetic near-even fixture: best candidate sits below the group floor.
    pred = {
        "team_a": "A", "team_b": "B",
        "p_a_win": 0.45, "p_draw": 0.10, "p_b_win": 0.45,
        "total_goals_lines": {2.5: {"over": 0.52, "under": 0.48}},
        "first_half": {"home": 0.45, "draw": 0.10, "away": 0.45},
        "btts": 0.50, "btts_overlay": 0.50,
    }
    out = select_pick(pred)
    assert out["model_pick"] == "NO BET", out
    assert 0.0 <= out["model_confidence"] <= 1.0


def test_select_pick_never_btts_and_one_of_allowed():
    eng = _engine()
    pred = eng.match_probabilities("Strong", "Weak")
    pred["team_a"], pred["team_b"] = "Strong", "Weak"
    out = select_pick(pred)
    assert out["model_pick"] != "NO BET"
    assert "BTTS" not in out["model_pick"], out
    assert any(tag in out["model_pick"]
               for tag in ("Goals", "AH", "First Half")), out


# --------------------------------------------------------- Phase 6: agent payload
def test_agent_payload_shape_and_ah_consistency():
    eng = _engine()
    payload = build_agent_payload(eng, "Strong", "Weak", stage="group_1")
    for key in ("match", "model_pick", "model_confidence", "model_probabilities",
                "player_props", "assumed_lineups", "expected_goals", "markets",
                "tournament_context"):
        assert key in payload, key
    assert payload["player_props"] == []
    assert set(payload["assumed_lineups"]) == {"home", "away"}
    mk = payload["markets"]
    assert set(mk) == {"total_goals", "asian_handicap", "btts", "first_half"}
    # AH -0.5 cover for the home favourite == its straight win probability.
    assert (mk["asian_handicap"]["home_minus_0_5"]["cover"]
            == payload["model_probabilities"]["home_win"])
    assert abs(mk["btts"]["yes"] + mk["btts"]["no"] - 1.0) < 1e-6


# ------------------------------------------------ Phase 2.5: MatchContext factory
def test_factory_flags_curated_low_block_underdog():
    # Bosnia is a manually-seeded low_block profile.
    ctx = build_match_context("Canada", "Bosnia and Herzegovina")
    assert ctx.low_block_b is True


def test_factory_guard_rail_unlisted_underdog_is_open():
    # Paraguay is NOT in the profiles -> defaults -> open underdog (guard rail).
    ctx = build_match_context("USA", "Paraguay")
    assert ctx.low_block_b is False
    assert ctx.draw_proneness_b == 0.0


def test_draw_proneness_from_scores_only_no_event_data():
    # Built from final scores alone (no engine, no event data). A draw-heavy team
    # scores > 0; an all-wins team scores 0. Zero event-data dependency.
    results = [
        {"home": "Drawy", "away": "X1", "hs": 1, "as_": 1, "date": "2024-01-01"},
        {"home": "X2", "away": "Drawy", "hs": 0, "as_": 0, "date": "2024-02-01"},
        {"home": "Drawy", "away": "X3", "hs": 2, "as_": 2, "date": "2024-03-01"},
        {"home": "Drawy", "away": "X4", "hs": 1, "as_": 0, "date": "2024-04-01"},
        {"home": "Winny", "away": "X1", "hs": 3, "as_": 0, "date": "2024-01-01"},
        {"home": "Winny", "away": "X2", "hs": 2, "as_": 1, "date": "2024-02-01"},
    ]
    assert derive_draw_proneness("Drawy", results) > 0.0
    assert derive_draw_proneness("Winny", results) == 0.0


def test_low_block_resolves_from_seed_without_any_data():
    # Manual seed is the guaranteed fallback: no box-score, no event, no results.
    profiles = load_profiles()
    assert resolve_low_block("Bosnia and Herzegovina", profiles) is True
    assert resolve_low_block("Paraguay", profiles) is False  # unseeded -> open


# ------------------------------ LAMBDA_CORRECTIONS Task 1.1/1.2: live low_block
def test_defence_form_collapse_vetoes_a_seeded_low_block():
    # Task 1.1 veto: Tunisia "is a block" by reputation, but its recent defence has
    # collapsed (5-0 to Belgium) -> defence_form spikes above the threshold -> NOT a
    # live block. Without the form signal the seed still wins.
    profiles = load_profiles()
    assert resolve_low_block("Qatar", profiles) is True          # seed alone
    assert resolve_low_block("Qatar", profiles, defence_form=1.0) is True   # holding
    assert resolve_low_block("Qatar", profiles, defence_form=1.8) is False  # leaking


def test_recent_defence_collapse_threshold():
    assert recent_defence_collapse(None) is False     # no form -> no veto
    assert recent_defence_collapse(1.0) is False      # exactly as expected
    assert recent_defence_collapse(1.39) is False     # below threshold
    assert recent_defence_collapse(1.5) is True       # collapse


def test_form_veto_does_not_promote_an_unseeded_team():
    # The veto can only DEACTIVATE a flag, never discover one (USA-Paraguay guard
    # rail): an unseeded team stays open whatever its defence_form.
    profiles = load_profiles()
    assert resolve_low_block("Paraguay", profiles, defence_form=0.5) is False


def test_box_score_fingerprint_confirms_a_minnow_block():
    # Task 1.1 confirm: a minnow with the deep-block fingerprint (low possession,
    # high shot volume conceded, low xG/shot, few goals) resolves to low_block True
    # even with NO seed and a big Elo gap (Cape Verde analogue).
    empty = {"profiles": {}, "defaults": {"low_block": False, "high_line": False}}
    cv_stats = {"Minnow": {"possession": 38.0, "shots_against": 18,
                           "goals_against": 0, "games": 1, "xg_against": 1.5}}
    assert low_block_box_score_proxy(cv_stats["Minnow"]) is True
    assert resolve_low_block("Minnow", empty, boxscore=cv_stats) is True


def test_box_score_fingerprint_rejects_high_xg_per_shot():
    # Volume conceded but high xG/shot (1.8 / 9 = 0.2 > 0.09) is NOT a low block:
    # the opponent is getting quality chances, not just shots.
    stats = {"possession": 40.0, "shots_against": 9, "goals_against": 1,
             "games": 1, "xg_against": 1.8}
    assert low_block_box_score_proxy(stats) is False


def test_box_score_proxy_none_without_data():
    # No stats / missing fields -> None, so callers fall back to the manual seed.
    assert low_block_box_score_proxy(None) is None
    assert low_block_box_score_proxy({"possession": 40.0}) is None


def test_build_profiles_form_vetoes_seeded_block():
    # End-to-end: a seeded block (Qatar) that has leaked badly in its recent
    # history comes out of build_profiles with low_block=False (form veto wired in).
    eng = _engine()
    eng.ratings["Qatar"] = 1500.0
    # Qatar gets thrashed repeatedly -> defence_form >> 1.0 (enough games that the
    # small-sample shrink toward 1.0 still leaves it above the veto threshold).
    history = [
        {"home": "Qatar", "away": "Strong", "hs": 0, "as_": 6, "date": "2025-01-01"},
        {"home": "Strong2", "away": "Qatar", "hs": 6, "as_": 0, "date": "2025-02-01"},
        {"home": "Qatar", "away": "Mid", "hs": 0, "as_": 5, "date": "2025-03-01"},
        {"home": "Strong", "away": "Qatar", "hs": 6, "as_": 0, "date": "2025-04-01"},
        {"home": "Qatar", "away": "Strong2", "hs": 0, "as_": 6, "date": "2025-05-01"},
    ]
    profiles = build_profiles(history, engine=eng, teams={"Qatar"})
    assert profiles["profiles"]["Qatar"]["defence_form"] > 1.4
    assert profiles["profiles"]["Qatar"]["low_block"] is False


# ------------------------------------------ LAMBDA_CORRECTIONS Term 2: gap boost
def _flat_engine() -> WorldCupLambdaEngine:
    """Same ratings as _engine() but with Term 2 disabled (gap_boost_coef=0), so
    the only difference from _engine() is the gap boost itself."""
    return WorldCupLambdaEngine(
        ratings={"Strong": 2000.0, "Strong2": 2000.0, "Mid": 1750.0, "Weak": 1500.0},
        gap_boost_coef=0.0,
    )


def test_gap_boost_noop_below_and_at_threshold():
    # Strong-Mid supremacy == threshold (0.40*250/100 == 1.0): boost must NOT fire.
    eng, flat = _engine(), _flat_engine()
    assert (eng.lambdas_from_elo(2000, 1750, ctx=MatchContext())
            == flat.lambdas_from_elo(2000, 1750, ctx=MatchContext()))


def test_gap_boost_is_monotonic_in_gap():
    eng, flat = _engine(), _flat_engine()

    def boost(diff):  # favourite's extra lambda from Term 2 at a given Elo gap
        lam = eng.lambdas_from_elo(1800 + diff, 1800, ctx=MatchContext())[0]
        base = flat.lambdas_from_elo(1800 + diff, 1800, ctx=MatchContext())[0]
        return lam - base

    b_small, b_big = boost(300), boost(600)  # supremacy 1.2 vs 2.4
    assert b_big > b_small > 0, (b_small, b_big)


def test_gap_boost_lifts_total_and_margin():
    # Germany-Curaçao analogue: a large OPEN mismatch lifts both the total and
    # (more so) the margin vs the linear map.
    eng = WorldCupLambdaEngine(ratings={"Ger": 1950.0, "Cur": 1450.0})
    flat = WorldCupLambdaEngine(ratings={"Ger": 1950.0, "Cur": 1450.0}, gap_boost_coef=0.0)
    p = eng.match_probabilities("Ger", "Cur", ctx=MatchContext())
    p0 = flat.match_probabilities("Ger", "Cur", ctx=MatchContext())
    assert p["expected_total_goals"] > p0["expected_total_goals"]
    assert (p["lambda_a"] - p["lambda_b"]) > (p0["lambda_a"] - p0["lambda_b"])


def test_gap_boost_suppressed_for_low_block_underdog():
    # Negative control: a deep-block underdog earns Term 1, never Term 2.
    eng, flat = _engine(), _flat_engine()
    assert (eng.lambdas_from_elo(2000, 1500, ctx=MatchContext(low_block_b=True))
            == flat.lambdas_from_elo(2000, 1500, ctx=MatchContext(low_block_b=True)))


def test_gap_boost_fires_without_ctx():
    # Term 2 is rating-driven: it must fire even with ctx=None (no low_block info).
    eng, flat = _engine(), _flat_engine()
    assert eng.expected_goals("Strong", "Weak")[0] > flat.expected_goals("Strong", "Weak")[0]


# ----------------------------------------- LAMBDA_CORRECTIONS Term 3: short form
def test_form_neutral_is_exact_noop():
    eng = _engine()
    base = eng.expected_goals("Strong", "Weak", ctx=MatchContext())
    neutral = eng.expected_goals("Strong", "Weak", ctx=MatchContext(
        attack_form_a=1.0, attack_form_b=1.0, defence_form_a=1.0, defence_form_b=1.0))
    assert base == neutral, (base, neutral)


def test_misfiring_attack_form_drops_lambda():
    eng = _engine()
    base_a, _ = eng.expected_goals("Strong", "Weak", ctx=MatchContext())
    cold_a, _ = eng.expected_goals("Strong", "Weak", ctx=MatchContext(attack_form_a=0.6))
    assert cold_a < base_a, (base_a, cold_a)


def test_hot_attack_form_is_a_capped_nudge_not_a_takeover():
    eng = _engine()
    base_a, _ = eng.expected_goals("Strong", "Weak", ctx=MatchContext())
    hot_a, _ = eng.expected_goals("Strong", "Weak", ctx=MatchContext(attack_form_a=1.4))
    assert base_a < hot_a < base_a * 1.4, (base_a, hot_a)  # weight < 1 => nudge


def test_leaky_defence_form_raises_opponent_lambda():
    eng = _engine()
    _, base_b = eng.expected_goals("Strong", "Weak", ctx=MatchContext())
    _, leaky_b = eng.expected_goals("Strong", "Weak", ctx=MatchContext(defence_form_a=1.5))
    assert leaky_b > base_b, (base_b, leaky_b)


def test_derive_form_no_engine_is_neutral():
    results = [{"home": "A", "away": "B", "hs": 3, "as_": 0, "date": "2025-01-01"}]
    assert derive_form("A", results) == (1.0, 1.0)


def test_derive_form_flags_a_misfiring_attack():
    # Strong should be expected to score vs weaker sides; here it keeps blanking,
    # so its opponent-adjusted attack_form must come out below 1.0.
    eng = _engine()
    results = [
        {"home": "Strong", "away": "Weak", "hs": 0, "as_": 0, "date": "2025-01-01"},
        {"home": "Mid", "away": "Strong", "hs": 1, "as_": 0, "date": "2025-02-01"},
        {"home": "Strong", "away": "Mid", "hs": 0, "as_": 1, "date": "2025-03-01"},
    ]
    atk, _ = derive_form("Strong", results, engine=eng)
    assert atk < 1.0, atk


def test_btts_decoupled_from_low_block_dampener():
    # Refinement B: the low-block dampener lowers the total (Under signal) but BTTS
    # must be read off the UN-dampened λ, or a low-block 1-1 gets dragged to the
    # wrong side. BTTS == the un-dampened-matrix BTTS, and differs from what the
    # dampened matrix would have given.
    eng = _engine()
    ctx = MatchContext(low_block_b=True)
    p = eng.match_probabilities("Strong", "Weak", ctx=ctx)

    undamp = eng.expected_goals("Strong", "Weak", ctx=ctx, apply_low_block=False)
    damp = eng.expected_goals("Strong", "Weak", ctx=ctx)  # apply_low_block=True
    undamp_btts = eng._dc.derive_btts_probability(eng._matrix_for_lambdas(*undamp))
    damp_btts = eng._dc.derive_btts_probability(eng._matrix_for_lambdas(*damp))

    assert abs(p["btts"] - undamp_btts) < 1e-9, (p["btts"], undamp_btts)
    assert undamp_btts > damp_btts, (undamp_btts, damp_btts)  # decoupling lifted BTTS
    # The total / O-U still reflects the dampened λ (the Under win is preserved).
    assert sum(damp) < sum(undamp)


def test_btts_decoupling_is_noop_without_low_block():
    # No dampener fired -> un-dampened λ == λ -> BTTS unchanged.
    eng = _engine()
    p_ctx = eng.match_probabilities("Strong", "Weak", ctx=MatchContext())
    p_none = eng.match_probabilities("Strong", "Weak")
    assert abs(p_ctx["btts"] - p_none["btts"]) < 1e-12


def test_knockout_reduces_total_vs_group():
    eng = _engine()
    group = eng.expected_goals("Strong", "Weak", ctx=MatchContext(stage="group_1"))
    ko = eng.expected_goals("Strong", "Weak", ctx=MatchContext(stage="knockout_r16"))
    assert sum(ko) < sum(group), (group, ko)


def test_predict_fixture_auto_context_dampens_vs_low_block():
    eng = WorldCupLambdaEngine(ratings={
        "Canada": 1640.0, "Bosnia and Herzegovina": 1500.0})
    auto = predict_fixture(eng, "Canada", "Bosnia and Herzegovina")
    off = predict_fixture(eng, "Canada", "Bosnia and Herzegovina", auto_context=False)
    assert auto["expected_total_goals"] < off["expected_total_goals"], (auto, off)
    assert auto["context"]["low_block"]["away"] is True


def test_predict_fixture_auto_context_no_op_for_open_underdog():
    # USA-Paraguay guard rail end to end: auto context must NOT change the totals.
    eng = WorldCupLambdaEngine(ratings={"USA": 1800.0, "Paraguay": 1635.0})
    auto = predict_fixture(eng, "USA", "Paraguay")
    off = predict_fixture(eng, "USA", "Paraguay", auto_context=False)
    assert auto["expected_total_goals"] == off["expected_total_goals"], (auto, off)


# ----------------------------------------- Task 8.3: input-completeness guard
def test_build_profiles_marks_form_computed_vs_defaulted():
    eng = _engine()
    history = [
        {"home": "Strong", "away": "Weak", "hs": 3, "as_": 0, "date": "2025-01-01"},
        {"home": "Mid", "away": "Strong", "hs": 0, "as_": 2, "date": "2025-02-01"},
    ]
    # Strong has usable history -> computed; an engine-less call -> defaulted.
    prof = build_profiles(history, engine=eng, teams={"Strong"})
    assert prof["profiles"]["Strong"]["form_source"] == "computed"
    prof_no_engine = build_profiles(history, engine=None, teams={"Strong"})
    assert prof_no_engine["profiles"]["Strong"]["form_source"] == "defaulted"


def test_check_input_completeness_warns_on_defaulted_form():
    # No profiles dict -> file profiles (no form_source) -> defaulted -> warn.
    gate = check_input_completeness("Strong", "Weak", profiles=None)
    assert any("strong.form defaulted" == w for w in gate["warnings"]), gate
    assert any("weak.form defaulted" == w for w in gate["warnings"]), gate


def test_check_input_completeness_errors_on_seeded_block_defaulted_form():
    # Hard-gate: a MANUAL low-block seed with defaulted form can't be form-vetoed,
    # so Term 1 would fire on an unverified block -> ERROR, not just a warning.
    gate = check_input_completeness("Strong", "Bosnia and Herzegovina", profiles=None)
    assert any("bosnia" in e and "low_block unresolved" in e for e in gate["errors"]), gate


def test_check_input_completeness_clean_when_form_computed():
    eng = _engine()
    history = [
        {"home": "Strong", "away": "Weak", "hs": 2, "as_": 1, "date": "2025-01-01"},
        {"home": "Weak", "away": "Strong", "hs": 0, "as_": 1, "date": "2025-02-01"},
        {"home": "Strong", "away": "Mid", "hs": 1, "as_": 1, "date": "2025-03-01"},
        {"home": "Mid", "away": "Weak", "hs": 1, "as_": 0, "date": "2025-04-01"},
    ]
    prof = build_profiles(history, engine=eng, teams={"Strong", "Weak"})
    gate = check_input_completeness("Strong", "Weak", profiles=prof)
    assert gate["warnings"] == [] and gate["errors"] == [], gate


def test_predict_fixture_surfaces_input_warnings():
    eng = WorldCupLambdaEngine(ratings={"Strong": 2000.0, "Bosnia and Herzegovina": 1500.0})
    pred = predict_fixture(eng, "Strong", "Bosnia and Herzegovina")  # profiles=None
    assert "input_warnings" in pred
    assert any(w.startswith("ERROR:") for w in pred["input_warnings"]), pred["input_warnings"]


def test_predict_fixture_strict_blocks_seeded_unresolved():
    eng = WorldCupLambdaEngine(ratings={"Strong": 2000.0, "Bosnia and Herzegovina": 1500.0})
    try:
        predict_fixture(eng, "Strong", "Bosnia and Herzegovina", strict_inputs=True)
    except InputIncomplete:
        return
    raise AssertionError("strict_inputs must block a seeded block with defaulted form")


def test_agent_payload_carries_input_warnings():
    eng = WorldCupLambdaEngine(ratings={"Strong": 2000.0, "Bosnia and Herzegovina": 1500.0})
    payload = build_agent_payload(eng, "Strong", "Bosnia and Herzegovina")
    assert "input_warnings" in payload
    assert any(w.startswith("ERROR:") for w in payload["input_warnings"]), payload["input_warnings"]


# ------------------------ LAMBDA_CORRECTIONS Task 1.3: fixture-activation + blend
def test_low_block_dormant_below_activation_threshold():
    # The flag is matchup behaviour: at a small gap (supremacy 0.4 < 0.5 threshold)
    # a low_block underdog is DORMANT -> the favourite is NOT dampened (Cape Verde
    # vs a near-peer). An exact no-op, like an open underdog.
    eng = WorldCupLambdaEngine(ratings={"Fav": 1600.0, "Dog": 1500.0})  # supremacy 0.4
    base = eng.expected_goals("Fav", "Dog")
    dormant = eng.expected_goals("Fav", "Dog", ctx=MatchContext(low_block_b=True))
    assert dormant == base, (base, dormant)


def test_low_block_active_above_activation_threshold():
    # At a clear gap (supremacy 1.2 > threshold) the same flag is ACTIVE and dampens.
    eng = WorldCupLambdaEngine(ratings={"Fav": 1800.0, "Dog": 1500.0})
    base_a, _ = eng.expected_goals("Fav", "Dog")
    damp_a, _ = eng.expected_goals("Fav", "Dog", ctx=MatchContext(low_block_b=True))
    assert damp_a < base_a, (base_a, damp_a)


def test_low_block_likelihood_blends_monotonically():
    # The soft likelihood blends Term 1 (dampen) against Term 2 (boost): the
    # favourite's λ falls monotonically as the underdog's block likelihood rises.
    eng = WorldCupLambdaEngine(ratings={"Fav": 1800.0, "Dog": 1500.0})
    base_a, _ = eng.expected_goals("Fav", "Dog", ctx=MatchContext())            # ll 0
    half_a, _ = eng.expected_goals("Fav", "Dog", ctx=MatchContext(low_block_likelihood_b=0.5))
    full_a, _ = eng.expected_goals("Fav", "Dog", ctx=MatchContext(low_block_likelihood_b=1.0))
    assert full_a < half_a < base_a, (base_a, half_a, full_a)
    # ll == 1.0 is identical to the boolean flag.
    bool_a, _ = eng.expected_goals("Fav", "Dog", ctx=MatchContext(low_block_b=True))
    assert abs(full_a - bool_a) < 1e-12, (full_a, bool_a)


def test_low_block_likelihood_overrides_boolean():
    # likelihood (when set) wins over the boolean: a 0.0 likelihood neutralises a
    # True flag, so the favourite behaves exactly as vs an open underdog.
    eng = WorldCupLambdaEngine(ratings={"Fav": 1800.0, "Dog": 1500.0})
    open_a, _ = eng.expected_goals("Fav", "Dog", ctx=MatchContext())
    override_a, _ = eng.expected_goals(
        "Fav", "Dog", ctx=MatchContext(low_block_b=True, low_block_likelihood_b=0.0))
    assert override_a == open_a, (open_a, override_a)


# ------------------------------ LAMBDA_CORRECTIONS Task 1.1 §A.3: flag provenance
def test_resolve_low_block_with_source_provenance():
    profiles = load_profiles()
    flag, src = resolve_low_block_with_source("Bosnia and Herzegovina", profiles)
    assert flag is True and src == "seed_coldstart", (flag, src)
    flag, src = resolve_low_block_with_source("Paraguay", profiles)
    assert flag is False and src == "default_open", (flag, src)
    # Box-score data present -> the flag is COMPUTED, not seeded.
    empty = {"profiles": {}, "defaults": {"low_block": False, "high_line": False}}
    cv = {"Minnow": {"possession": 38.0, "shots_against": 18, "goals_against": 0,
                     "games": 1, "xg_against": 1.5}}
    flag, src = resolve_low_block_with_source("Minnow", empty, boxscore=cv)
    assert flag is True and src == "computed", (flag, src)


# --------------------------------- LAMBDA_CORRECTIONS interface I.1/I.2/I.5: agent
def test_apply_tactical_read_low_confidence_falls_back():
    # A low-confidence read is IGNORED -> proxy ladder kept (graceful degradation).
    ctx = MatchContext(low_block_b=True)
    out, notes = apply_tactical_read(ctx, "Fav", "Dog",
                                     {"low_block_likelihood": 0.1, "confidence": "low"})
    assert out.low_block_likelihood_b is None
    assert any("proxy ladder" in n for n in notes), notes


def test_apply_tactical_read_confident_overrides_low_block_and_form():
    # A confident read OVERRIDES the proxy ladder: sets the underdog likelihood on
    # both axes (engine routes to the underdog), tags provenance, and re-sources form.
    ctx = MatchContext(low_block_b=True, low_block_source_b="seed_coldstart")
    tr = {"low_block_likelihood": 0.2, "confidence": "high",
          "attack_form": {"Dog": 0.55}, "defence_form": {"Fav": 1.1}}
    out, notes = apply_tactical_read(ctx, "Fav", "Dog", tr)
    assert out.low_block_likelihood_a == 0.2 and out.low_block_likelihood_b == 0.2
    assert out.low_block_source_b == "agent"
    assert out.attack_form_b == 0.55   # Dog is the away axis (b)
    assert out.defence_form_a == 1.1   # Fav is the home axis (a)


def test_build_match_context_applies_tactical_read():
    # End-to-end through the factory: a confident read sets the likelihood field.
    ctx = build_match_context("USA", "Paraguay",
                              tactical_read={"low_block_likelihood": 0.7,
                                             "confidence": "medium"})
    assert ctx.low_block_likelihood_b == 0.7
    assert ctx.low_block_source_b == "agent"


# ---------------------------------- LAMBDA_CORRECTIONS interface I.2: read drives λ
def test_agent_payload_applies_tactical_read_when_confident():
    eng = WorldCupLambdaEngine(ratings={"Strong": 2000.0, "Weak": 1500.0})
    tr = {"low_block_likelihood": 0.9, "confidence": "high"}
    base = build_agent_payload(eng, "Strong", "Weak")
    live = build_agent_payload(eng, "Strong", "Weak", tactical_read=tr)
    assert live["expected_goals"]["home"] < base["expected_goals"]["home"], (live, base)
    assert live["tactical_read"]["applied"] is True
    assert live["tactical_read"]["low_block_source"]["away"] == "agent"


def test_agent_payload_expected_read_missing_warns():
    # I.5 no-silent-revert: when a read was expected but absent, warn loudly.
    eng = WorldCupLambdaEngine(ratings={"Strong": 2000.0, "Weak": 1500.0})
    payload = build_agent_payload(eng, "Strong", "Weak", expect_tactical_read=True)
    assert any("tactical_read expected but missing" in w for w in payload["input_warnings"])
    # The default path (not expecting a read) stays clean of that warning.
    clean = build_agent_payload(eng, "Strong", "Weak")
    assert not any("tactical_read expected" in w for w in clean["input_warnings"])


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        fn()
        print(f"  PASS  {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()
