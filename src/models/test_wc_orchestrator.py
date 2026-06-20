"""
Tests for the Pass-0 -> model -> Pass-1 orchestration (wc_orchestrator).

Run directly (no pytest needed):

    python -m src.models.test_wc_orchestrator

or under pytest:

    python -m pytest src/models/test_wc_orchestrator.py
"""

from __future__ import annotations

try:
    from src.models.wc_orchestrator import (
        Pass0Outcome, classify_pass0, is_transient, register_transient,
        resolve_tactical_read, resolution_from_read, read_version,
        TacticalReadCache, PredictionCache, build_dampening_source,
        low_block_activated, prewarm,
    )
    from src.models.wc_lambda_engine import WorldCupLambdaEngine
    from src.models.wc_context import build_match_context
    from src.models.wc_serialize import build_agent_payload
except ImportError:
    from wc_orchestrator import (
        Pass0Outcome, classify_pass0, is_transient, register_transient,
        resolve_tactical_read, resolution_from_read, read_version,
        TacticalReadCache, PredictionCache, build_dampening_source,
        low_block_activated, prewarm,
    )
    from wc_lambda_engine import WorldCupLambdaEngine
    from wc_context import build_match_context
    from wc_serialize import build_agent_payload


CONF_READ = {"low_block_likelihood": 0.8, "confidence": "high"}
LOW_READ = {"low_block_likelihood": 0.8, "confidence": "low"}


class _Transient(Exception):
    transient = True


# ------------------------------------------------------------------ O.1 classify
def test_classify_three_way():
    assert classify_pass0(CONF_READ) == Pass0Outcome.AGENT
    assert classify_pass0(LOW_READ) == Pass0Outcome.LOW_CONFIDENCE
    assert classify_pass0({"confidence": "medium"}) == Pass0Outcome.AGENT
    assert classify_pass0(None) == Pass0Outcome.HARD_FAIL
    assert classify_pass0({}) == Pass0Outcome.HARD_FAIL
    assert classify_pass0(None, TimeoutError()) == Pass0Outcome.TRANSIENT
    assert classify_pass0(None, ValueError("bad")) == Pass0Outcome.HARD_FAIL
    assert classify_pass0(None, _Transient()) == Pass0Outcome.TRANSIENT


def test_register_transient():
    class MyErr(Exception):
        pass
    assert not is_transient(MyErr())
    register_transient(MyErr)
    assert is_transient(MyErr())


# ------------------------------------------------------------------ O.2 retry
def test_retry_only_transient_then_succeeds():
    calls = {"n": 0}

    def pass0(_fid):
        calls["n"] += 1
        if calls["n"] < 3:
            raise _Transient()
        return CONF_READ

    cache = TacticalReadCache(clock=lambda: 0.0)
    slept = []
    res = resolve_tactical_read("F1", pass0, cache, sleep=slept.append)
    assert res.outcome == Pass0Outcome.AGENT
    assert res.attempts == 3
    assert calls["n"] == 3
    assert slept == [2.0, 4.0]  # exp backoff before attempts 2 and 3


def test_low_confidence_is_not_retried():
    calls = {"n": 0}

    def pass0(_fid):
        calls["n"] += 1
        return LOW_READ

    cache = TacticalReadCache(clock=lambda: 0.0)
    res = resolve_tactical_read("F1", pass0, cache)
    assert res.outcome == Pass0Outcome.LOW_CONFIDENCE
    assert calls["n"] == 1            # honest "I don't know" -> no retry
    assert res.applies_read is False  # falls back to the proxy ladder
    assert res.degraded is False      # but NOT a degradation


def test_hard_fail_after_exhausted_retries_degrades():
    def pass0(_fid):
        raise _Transient()

    cache = TacticalReadCache(clock=lambda: 0.0)
    res = resolve_tactical_read("F1", pass0, cache, sleep=lambda s: None)
    assert res.outcome == Pass0Outcome.HARD_FAIL
    assert res.degraded is True
    assert res.attempts == 3
    assert cache.is_failed("F1")  # failure marker set (O.2)


def test_hard_error_not_retried():
    calls = {"n": 0}

    def pass0(_fid):
        calls["n"] += 1
        raise ValueError("non-transient")

    cache = TacticalReadCache(clock=lambda: 0.0)
    res = resolve_tactical_read("F1", pass0, cache, sleep=lambda s: None)
    assert res.outcome == Pass0Outcome.HARD_FAIL
    assert calls["n"] == 1  # a hard error is not retried


def test_failure_marker_defuses_retry_storm():
    calls = {"n": 0}

    def pass0(_fid):
        calls["n"] += 1
        raise _Transient()

    cache = TacticalReadCache(clock=lambda: 0.0)
    resolve_tactical_read("F1", pass0, cache, sleep=lambda s: None)
    first = calls["n"]
    # A second page-load inside the failure window must NOT re-run the ladder.
    res2 = resolve_tactical_read("F1", pass0, cache, sleep=lambda s: None)
    assert calls["n"] == first            # no new agent calls
    assert res2.degraded is True
    assert "failure marker" in " ".join(res2.notes)


# ------------------------------------------------------------------ O.3 caches
def test_tactical_cache_hit_skips_agent():
    calls = {"n": 0}

    def pass0(_fid):
        calls["n"] += 1
        return CONF_READ

    cache = TacticalReadCache(clock=lambda: 0.0)
    resolve_tactical_read("F1", pass0, cache)
    res2 = resolve_tactical_read("F1", pass0, cache)
    assert calls["n"] == 1  # second call served from cache
    assert res2.from_cache is True


def test_tactical_cache_ttl_expiry():
    t = {"v": 0.0}
    cache = TacticalReadCache(ttl_s=100.0, clock=lambda: t["v"])
    cache.set("F1", CONF_READ)
    assert cache.get("F1") == CONF_READ
    t["v"] = 101.0
    assert cache.get("F1") is None  # expired


def test_tactical_cache_lineup_invalidation():
    cache = TacticalReadCache(clock=lambda: 0.0)
    cache.set("F1", CONF_READ, lineup_version="xi-v1")
    assert cache.get("F1", lineup_version="xi-v1") == CONF_READ
    # A confirmed XI that changes the read's premise invalidates the cached read.
    assert cache.get("F1", lineup_version="xi-v2") is None


def test_read_version_changes_with_read():
    assert read_version(None) == "proxy"
    assert read_version(CONF_READ) == read_version(dict(CONF_READ))  # stable
    assert read_version(CONF_READ) != read_version(LOW_READ)


def test_prediction_cache_invalidates_superseded_read():
    pc = PredictionCache(clock=lambda: 0.0)
    v1, v2 = read_version(CONF_READ), read_version(LOW_READ)
    pc.set("F1", v1, {"pick": "home"})
    assert pc.get("F1", v1) == {"pick": "home"}
    # A new read (different version) for the same fixture evicts the old prediction.
    pc.set("F1", v2, {"pick": "draw"})
    assert pc.get("F1", v1) is None        # superseded -> never served
    assert pc.get("F1", v2) == {"pick": "draw"}


# ------------------------------------------------------------------ O.5 provenance
def _eng():
    return WorldCupLambdaEngine(ratings={"Strong": 2000.0, "Weak": 1480.0})


def test_dampening_source_agent_tier():
    eng = _eng()
    tr = {"low_block_likelihood": 0.9, "confidence": "high"}
    payload = build_agent_payload(eng, "Strong", "Weak", tactical_read=tr)
    ds = payload["dampening_source"]
    assert ds["low_block"] == "agent"
    assert ds["activated"] is True            # significant favourite + block -> fires
    assert ds["low_block_likelihood"] == 0.9
    assert ds["degraded"] is False


def test_dampening_source_degraded_tagged_loudly():
    eng = _eng()
    payload = build_agent_payload(eng, "Strong", "Weak", degraded=True)
    ds = payload["dampening_source"]
    assert ds["low_block"] == "FAILED_fallback_proxy"
    assert ds["degraded"] is True
    assert any("degraded to proxy ladder" in w for w in payload["input_warnings"])


def test_dampening_source_proxy_by_design_not_degraded():
    eng = _eng()
    payload = build_agent_payload(eng, "Strong", "Weak")  # no read at all
    ds = payload["dampening_source"]
    assert ds["low_block"] != "FAILED_fallback_proxy"
    assert ds["degraded"] is False


def test_dampening_source_dormant_when_not_underdog():
    # Near-peers: even a low-block read should be DORMANT (below activation gap).
    eng = WorldCupLambdaEngine(ratings={"A": 1600.0, "B": 1580.0})
    tr = {"low_block_likelihood": 0.9, "confidence": "high"}
    payload = build_agent_payload(eng, "A", "B", tactical_read=tr)
    assert payload["dampening_source"]["activated"] is False


def test_low_block_activated_helper():
    eng = _eng()
    ctx_block = build_match_context(
        "Strong", "Weak",
        tactical_read={"low_block_likelihood": 0.9, "confidence": "high"})
    assert low_block_activated(eng, "Strong", "Weak", ctx_block, True, None) is True
    ctx_open = build_match_context("Strong", "Weak")  # no block
    assert low_block_activated(eng, "Strong", "Weak", ctx_open, True, None) is False


# ------------------------------------------------------------------ O.4 degrade
def test_resolution_from_read_degraded():
    res = resolution_from_read(None, degraded=True)
    assert res.outcome == Pass0Outcome.HARD_FAIL
    assert res.degraded is True
    res2 = resolution_from_read(None)
    assert res2.degraded is False  # benign proxy by design


# ------------------------------------------------------------------ O.6 prewarm
def test_prewarm_populates_cache():
    def pass0(fid):
        return CONF_READ

    cache = TacticalReadCache(clock=lambda: 0.0)
    seen = []
    out = prewarm(["F1", "F2"], pass0, cache, on_result=lambda f, r: seen.append(f))
    assert set(out) == {"F1", "F2"}
    assert seen == ["F1", "F2"]
    # A subsequent resolve is now a cache hit (no extra agent call).
    calls = {"n": 0}

    def counting(_fid):
        calls["n"] += 1
        return CONF_READ
    res = resolve_tactical_read("F1", counting, cache)
    assert res.from_cache is True
    assert calls["n"] == 0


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
