"""
World Cup Pass-0 -> model -> Pass-1 orchestration
=================================================

Implements the ORCHESTRATION FLOW (LAMBDA_CORRECTIONS_PLAN tasks O.1-O.6): the
model is NEVER priced without a *resolved* tactical input, but "resolved" is
THREE-WAY, not pass/fail. This module owns the model-side half of the flow:

    user requests predictions
            │
            ▼
    PASS 0 (agent)  ── cache_get(fixture_id) ──► hit -> cached tactical_read
            │ miss                                       │
            ├─ run pass0_fn (with retry, O.2) ───────────┘
            ▼  classify (O.1, three-way)  ──► cache (O.3)
    MODEL prediction  (tactical_read -> MatchContext)
            │  cache_set(prediction, key = fixture_id + read_version)  (O.3)
            ▼
    PASS 1 (agent)  ── uses cached prediction -> verdict

The actual Pass-0 web read and Pass-1 verdict are AGENT operations that live in
the SCOUT_AI repo; here `pass0_fn` is INJECTED (a callable `fixture_id -> read`).
This module supplies the parts that must be deterministic and model-side:

  * O.1  `classify_pass0` — three-way (+ transient/hard split) outcome enum;
  * O.2  `resolve_tactical_read` — bounded retry, exponential backoff, transient
          errors only, plus the short-TTL failure marker that defuses retry storms;
  * O.3  `TacticalReadCache` (fixture TTL + lineup invalidation + failure marker)
          and `PredictionCache` (keyed fixture_id + read_version);
  * O.4  degrade-with-warning: exhausted retries fall back to the proxy ladder and
          ship anyway, tagged `FAILED_fallback_proxy`, never silently;
  * O.5  `build_dampening_source` — provenance REQUIRED on every prediction;
  * O.6  `prewarm` — run Pass 0 eagerly on fixture ingest so the first user hits a
          warm cache, not a cold agent call.

The agent DETECTS; the model RESPONDS — nothing here invents a new prediction
pathway, it only re-sources the EXISTING MatchContext fields and records how.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

try:  # normal package import
    from src.models.wc_context import (
        TACTICAL_READ_MIN_CONFIDENCE, recent_defence_collapse,
    )
except ImportError:  # fallback when run from within src/models
    from wc_context import (
        TACTICAL_READ_MIN_CONFIDENCE, recent_defence_collapse,
    )

# ----------------------------------------------------------------- tunables (O.2/O.3)
RETRY_MAX_ATTEMPTS = 3            # bounded attempts on a transient Pass-0 failure
RETRY_BASE_DELAY_S = 2.0         # exponential backoff: 2s -> 4s -> 8s
TACTICAL_READ_TTL_S = 6 * 3600   # setup is stable pre-match (O.3: TTL in hours)
FAILURE_MARKER_TTL_S = 60        # short-TTL "failed" marker (O.2: defuse retry storms)
PREDICTION_TTL_S = 6 * 3600      # prediction cache mirrors the read's freshness


# ====================================================================== O.1 classify
class Pass0Outcome(str, Enum):
    """Three-way Pass-0 result, with the error case split into transient vs hard
    so the retry wrapper (O.2) knows which to retry.

    AGENT          — valid read, confidence >= medium: it OVERRIDES the proxy ladder.
    LOW_CONFIDENCE — valid read, but the agent is honestly unsure: ACCEPT and let the
                     model fall back to the proxy ladder. This is NOT a retry — retrying
                     an honest "I don't know" returns the same thing.
    TRANSIENT      — timeout / 429 / network / bad-JSON-that-reparses: RETRY.
    HARD_FAIL      — retries exhausted or a non-recoverable error: degrade to the
                     proxy ladder with a LOUD warning (Task O.4).
    """

    AGENT = "agent"
    LOW_CONFIDENCE = "low_confidence"
    TRANSIENT = "transient"
    HARD_FAIL = "hard_fail"


# Exception types treated as transient (retryable). Callers (e.g. the SCOUT_AI
# Pass-0 client) can register their own — an HTTP 429 wrapper, a JSON decode error
# that a reparse might fix — via `register_transient`.
_TRANSIENT_EXC: Tuple[type, ...] = (TimeoutError, ConnectionError)


def register_transient(*exc_types: type) -> None:
    """Extend the set of exception types classified TRANSIENT (retryable). Lets the
    agent client tag its HTTP-429 / network / reparse errors without this module
    importing the client's exception classes."""
    global _TRANSIENT_EXC
    _TRANSIENT_EXC = tuple({*_TRANSIENT_EXC, *exc_types})


def is_transient(exc: BaseException) -> bool:
    """Whether an exception raised by `pass0_fn` is a transient (retryable) error.
    Matches the registered transient types, or any exception flagged by a truthy
    `transient` attribute (a convention the agent client can set on its errors)."""
    return bool(getattr(exc, "transient", False)) or isinstance(exc, _TRANSIENT_EXC)


def classify_pass0(
    read: Optional[Dict], exc: Optional[BaseException] = None
) -> Pass0Outcome:
    """O.1 — map a raw Pass-0 attempt to its three-way outcome.

    A raised exception is TRANSIENT (retry) or HARD_FAIL (give up). A returned read
    is AGENT (confident) or LOW_CONFIDENCE (accept-but-fall-back). A *missing* read
    with no exception is a hard fail (the agent returned nothing usable)."""
    if exc is not None:
        return Pass0Outcome.TRANSIENT if is_transient(exc) else Pass0Outcome.HARD_FAIL
    if not read:
        return Pass0Outcome.HARD_FAIL
    conf = str(read.get("confidence", "")).lower()
    if conf in TACTICAL_READ_MIN_CONFIDENCE:
        return Pass0Outcome.AGENT
    return Pass0Outcome.LOW_CONFIDENCE


# ====================================================================== O.3 caches
@dataclass
class _Entry:
    value: object
    expires_at: float
    version: Optional[str] = None  # lineup version a tactical_read was read under


class TacticalReadCache:
    """O.3 — fixture-keyed tactical_read cache (TTL in hours, setup is stable
    pre-match) PLUS the short-TTL failure marker from O.2.

    A read is invalidated when the *lineup version* it was taken under changes
    (`get(..., lineup_version=...)`), because a confirmed XI can flip the read.
    The failure marker is a separate short-TTL entry so repeated page-loads inside
    the failure window get the proxy fallback immediately instead of each spawning
    its own retry storm against the LLM quota. Thread-safe (the API fans matches
    out across a ThreadPoolExecutor)."""

    def __init__(
        self,
        ttl_s: float = TACTICAL_READ_TTL_S,
        failure_ttl_s: float = FAILURE_MARKER_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._ttl = ttl_s
        self._failure_ttl = failure_ttl_s
        self._clock = clock
        self._reads: Dict[str, _Entry] = {}
        self._failures: Dict[str, _Entry] = {}
        self._lock = threading.Lock()

    def get(
        self, fixture_id: str, lineup_version: Optional[str] = None
    ) -> Optional[Dict]:
        """Return the cached read, or None on miss / expiry / lineup change."""
        now = self._clock()
        with self._lock:
            e = self._reads.get(fixture_id)
            if e is None or e.expires_at <= now:
                self._reads.pop(fixture_id, None)
                return None
            if lineup_version is not None and e.version not in (None, lineup_version):
                # A confirmed XI changed the read's premise -> invalidate (O.3).
                self._reads.pop(fixture_id, None)
                return None
            return e.value  # type: ignore[return-value]

    def set(
        self,
        fixture_id: str,
        read: Dict,
        lineup_version: Optional[str] = None,
        ttl_s: Optional[float] = None,
    ) -> None:
        now = self._clock()
        ttl = self._ttl if ttl_s is None else ttl_s
        with self._lock:
            self._reads[fixture_id] = _Entry(read, now + ttl, lineup_version)
            self._failures.pop(fixture_id, None)  # a success clears any marker

    def mark_failed(self, fixture_id: str) -> None:
        """Record a short-TTL failure marker so the next page-loads in the window
        degrade immediately instead of re-running the retry ladder (O.2)."""
        with self._lock:
            self._failures[fixture_id] = _Entry(
                True, self._clock() + self._failure_ttl)

    def is_failed(self, fixture_id: str) -> bool:
        now = self._clock()
        with self._lock:
            e = self._failures.get(fixture_id)
            if e is None or e.expires_at <= now:
                self._failures.pop(fixture_id, None)
                return False
            return True

    def invalidate(self, fixture_id: str) -> None:
        with self._lock:
            self._reads.pop(fixture_id, None)
            self._failures.pop(fixture_id, None)


def read_version(read: Optional[Dict]) -> str:
    """Stable short hash of a tactical_read, so a prediction can be keyed to the
    EXACT read it was built on (O.3). When Pass 0 re-runs and yields a DIFFERENT
    read, the version changes and the old prediction is invalidated, not served.
    A None/empty read (proxy-ladder path) has the fixed version 'proxy'."""
    if not read:
        return "proxy"
    blob = json.dumps(read, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:12]


class PredictionCache:
    """O.3 — prediction cache keyed on (fixture_id, read_version). A prediction
    built on a superseded tactical read is never served: a new read changes the
    version, which misses, which forces a fresh prediction."""

    def __init__(
        self,
        ttl_s: float = PREDICTION_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._ttl = ttl_s
        self._clock = clock
        self._store: Dict[Tuple[str, str], _Entry] = {}
        self._lock = threading.Lock()

    def get(self, fixture_id: str, version: str) -> Optional[Dict]:
        now = self._clock()
        key = (fixture_id, version)
        with self._lock:
            e = self._store.get(key)
            if e is None or e.expires_at <= now:
                self._store.pop(key, None)
                return None
            return e.value  # type: ignore[return-value]

    def set(self, fixture_id: str, version: str, prediction: Dict) -> None:
        now = self._clock()
        with self._lock:
            # Drop any stale prediction on a different version for this fixture, so
            # a superseded read's prediction can never be served (O.3).
            for k in [k for k in self._store if k[0] == fixture_id and k[1] != version]:
                self._store.pop(k, None)
            self._store[(fixture_id, version)] = _Entry(
                prediction, now + self._ttl, version)


# ====================================================================== O.2 resolve
@dataclass
class TacticalResolution:
    """The resolved Pass-0 state handed to the model + recorded in provenance."""

    read: Optional[Dict]              # the tactical_read to apply (None -> proxy ladder)
    outcome: Pass0Outcome            # the three-way (+ split) classification
    version: str                     # read_version(read), the prediction cache key part
    attempts: int = 1                # how many Pass-0 attempts were made
    from_cache: bool = False         # served from the tactical_read cache
    notes: List[str] = field(default_factory=list)

    @property
    def degraded(self) -> bool:
        """True when the model is pricing on the proxy ladder because Pass 0 hard
        failed (Task O.4) — distinct from an honest LOW_CONFIDENCE fall-back."""
        return self.outcome == Pass0Outcome.HARD_FAIL

    @property
    def applies_read(self) -> bool:
        """True iff a confident agent read should drive the MatchContext."""
        return self.outcome == Pass0Outcome.AGENT and bool(self.read)


def resolution_from_read(
    read: Optional[Dict], *, degraded: bool = False
) -> TacticalResolution:
    """Synthesize a `TacticalResolution` for callers that resolved Pass 0 outside
    `resolve_tactical_read` — e.g. the POST endpoint receives a tactical_read
    directly, or signals a degraded fallback after its own retries failed.

    `degraded=True` forces the HARD_FAIL / FAILED_fallback_proxy tag (Task O.4). A
    falsy read with `degraded=False` is the benign "no agent, proxy ladder by
    design" case (NOT a failure), so it is not tagged FAILED_fallback_proxy."""
    if degraded:
        return TacticalResolution(
            read=None, outcome=Pass0Outcome.HARD_FAIL, version="proxy",
            notes=["tactical_read: upstream hard fail -> proxy ladder (degraded)"])
    if not read:
        return TacticalResolution(
            read=None, outcome=Pass0Outcome.LOW_CONFIDENCE, version="proxy",
            notes=["no tactical_read (proxy ladder by design)"])
    return TacticalResolution(
        read=read, outcome=classify_pass0(read), version=read_version(read))


def resolve_tactical_read(
    fixture_id: str,
    pass0_fn: Callable[[str], Optional[Dict]],
    cache: Optional[TacticalReadCache] = None,
    *,
    lineup_version: Optional[str] = None,
    max_attempts: int = RETRY_MAX_ATTEMPTS,
    base_delay_s: float = RETRY_BASE_DELAY_S,
    sleep: Callable[[float], None] = time.sleep,
) -> TacticalResolution:
    """O.1+O.2+O.3+O.4 — resolve the BLOCKING tactical input for one fixture.

    1. Cache hit -> return the stored read (no agent call).
    2. Recent failure marker -> degrade immediately (no retry storm, O.2).
    3. Else run `pass0_fn` under the retry ladder: bounded `max_attempts`,
       exponential backoff, retrying TRANSIENT errors ONLY. A valid read (confident
       OR low-confidence) and a HARD_FAIL both stop the ladder — only TRANSIENT
       retries (retrying an honest "I don't know" is pointless).
    4. Cache a confident/low-confidence read (TTL); mark a hard failure (short TTL)
       and degrade to the proxy ladder, tagged for the LOUD warning (O.4).

    Returns a `TacticalResolution`. `pass0_fn(fixture_id)` returns the tactical_read
    schema (interface I.1) or raises; tag transient errors via `register_transient`
    or a truthy `.transient` attribute."""
    cache = cache if cache is not None else _default_tactical_cache()

    cached = cache.get(fixture_id, lineup_version=lineup_version)
    if cached is not None:
        return TacticalResolution(
            read=cached, outcome=classify_pass0(cached),
            version=read_version(cached), from_cache=True,
            notes=["tactical_read: cache hit"])

    if cache.is_failed(fixture_id):
        return TacticalResolution(
            read=None, outcome=Pass0Outcome.HARD_FAIL, version="proxy",
            notes=["tactical_read: recent failure marker -> proxy ladder (no retry)"])

    last_exc: Optional[BaseException] = None
    for attempt in range(1, max_attempts + 1):
        try:
            read = pass0_fn(fixture_id)
        except BaseException as e:  # noqa: BLE001 — classify, don't swallow blindly
            last_exc = e
            outcome = classify_pass0(None, e)
            if outcome == Pass0Outcome.TRANSIENT and attempt < max_attempts:
                sleep(base_delay_s * (2 ** (attempt - 1)))  # 2s, 4s, 8s, ...
                continue
            # Hard error, or transient with retries exhausted -> degrade (O.4).
            cache.mark_failed(fixture_id)
            return TacticalResolution(
                read=None, outcome=Pass0Outcome.HARD_FAIL, version="proxy",
                attempts=attempt,
                notes=[f"tactical_read: {type(e).__name__} "
                       f"({'transient, retries exhausted' if outcome == Pass0Outcome.TRANSIENT else 'hard fail'}) "
                       f"-> proxy ladder"])

        outcome = classify_pass0(read)
        if outcome == Pass0Outcome.HARD_FAIL:
            # An empty/garbage read with no exception is not retryable.
            cache.mark_failed(fixture_id)
            return TacticalResolution(
                read=None, outcome=outcome, version="proxy", attempts=attempt,
                notes=["tactical_read: empty/unusable read -> proxy ladder"])

        # Valid read (confident OR honest low-confidence): accept and cache it.
        cache.set(fixture_id, read, lineup_version=lineup_version)
        note = ("tactical_read: agent (confident)"
                if outcome == Pass0Outcome.AGENT
                else "tactical_read: low-confidence -> proxy ladder (accepted, no retry)")
        return TacticalResolution(
            read=read, outcome=outcome, version=read_version(read),
            attempts=attempt, notes=[note])

    # Unreachable (the loop always returns), but keeps type-checkers happy.
    cache.mark_failed(fixture_id)
    return TacticalResolution(
        read=None, outcome=Pass0Outcome.HARD_FAIL, version="proxy",
        attempts=max_attempts,
        notes=[f"tactical_read: exhausted ({last_exc}) -> proxy ladder"])


# ====================================================================== O.5 provenance
def _map_low_block_source(ctx_source: str, resolution: TacticalResolution) -> str:
    """Translate the context's low_block_source tag into the Task O.5 provenance
    vocabulary. A hard-failed Pass 0 that fell back to the proxy ladder is the
    explicit FAILED_fallback_proxy tag (the LOUD-warning case, O.4)."""
    if resolution.degraded:
        return "FAILED_fallback_proxy"
    return {
        "agent": "agent",
        "computed": "proxy_boxscore",   # the box-score shot-quality proxy (tier 2)
        "seed_coldstart": "seed_coldstart",
        "default_open": "default_open",
    }.get(ctx_source, ctx_source)


def build_dampening_source(
    ctx,
    resolution: TacticalResolution,
    *,
    underdog_is_home: bool,
    activated: bool,
    form_source_home: str = "defaulted",
    form_source_away: str = "defaulted",
    form_seeded_home: bool = False,
    form_seeded_away: bool = False,
) -> Dict:
    """O.5 — the `dampening_source` provenance block, REQUIRED on every prediction.

    Records WHICH tier set each correction input so any dampened number is traceable
    to its source, and so the Task 7.5 tracker can stratify hit-rate by source (is
    the agent read beating the proxy? is the seed cold-start ever wrong?).

    `underdog_is_home` selects whose low-block likelihood drives the favourite's
    dampener (the engine only reads the underdog's). `activated` is whether the
    Term-1 dampener actually fired this fixture (an underdog flag is DORMANT below
    the supremacy activation threshold). `form_vetoed` reports a seeded block whose
    flag was deactivated because its recent defence collapsed (Tunisia 5-0)."""
    # low_block tier + effective likelihood from whichever side is the underdog.
    if underdog_is_home:
        lb_ctx_source = ctx.low_block_source_a
        ll = ctx.low_block_likelihood_a
        flag = ctx.low_block_a
        dfn_form, seeded = ctx.defence_form_a, form_seeded_home
    else:
        lb_ctx_source = ctx.low_block_source_b
        ll = ctx.low_block_likelihood_b
        flag = ctx.low_block_b
        dfn_form, seeded = ctx.defence_form_b, form_seeded_away
    likelihood = float(ll) if ll is not None else (1.0 if flag else 0.0)

    # form tier: an agent read that set form owns it; else computed-from-final-scores
    # ("computed_goals" — no xG feed exists yet); else the neutral default.
    def _form_tier(src: str) -> str:
        if resolution.applies_read and _read_set_form(resolution.read):
            return "agent"
        return "computed_goals" if src == "computed" else "default_neutral"

    # form_vetoed: a seeded block whose defence_form spiked past the collapse ratio,
    # so resolve_low_block deactivated the flag before the engine ran (Task 1.1).
    form_vetoed = bool(seeded and not flag and recent_defence_collapse(dfn_form))

    return {
        "low_block": _map_low_block_source(lb_ctx_source, resolution),
        "form": _form_tier(form_source_home if underdog_is_home else form_source_away),
        "low_block_likelihood": round(float(likelihood), 4),
        "activated": bool(activated),
        "form_vetoed": form_vetoed,
        # Per-side form tiers too, so the audit isn't underdog-only.
        "form_home": _form_tier(form_source_home),
        "form_away": _form_tier(form_source_away),
        "outcome": resolution.outcome.value,
        "pass0_attempts": resolution.attempts,
        "degraded": resolution.degraded,
    }


def _read_set_form(read: Optional[Dict]) -> bool:
    """Whether a tactical_read carried any form override (so the form tier is
    'agent' rather than 'computed_goals')."""
    return bool(read and (read.get("attack_form") or read.get("defence_form")))


def low_block_activated(engine, home: str, away: str, ctx, neutral: bool,
                        host: Optional[str]) -> bool:
    """Whether the Term-1 low-block dampener actually moved a λ this fixture.

    Cheap and engine-internal-agnostic: the favourite's λ WITH the low-block
    correction differs from the same λ computed with `apply_low_block=False` iff the
    dampener fired (it is dormant below the supremacy activation threshold, and a
    no-op when no underdog flag is set). Reuses the engine's own `expected_goals`,
    so it stays correct if the activation math changes."""
    lam = engine.expected_goals(home, away, neutral, host, ctx)
    lam_no_lb = engine.expected_goals(home, away, neutral, host, ctx,
                                      apply_low_block=False)
    return lam != lam_no_lb


# ====================================================================== O.6 prewarm
def prewarm(
    fixture_ids: List[str],
    pass0_fn: Callable[[str], Optional[Dict]],
    cache: Optional[TacticalReadCache] = None,
    *,
    lineup_versions: Optional[Dict[str, str]] = None,
    on_result: Optional[Callable[[str, TacticalResolution], None]] = None,
) -> Dict[str, TacticalResolution]:
    """O.6 — run Pass 0 EAGERLY on fixture ingest so prediction-load is a cache hit,
    not a cold agent call the first user waits through. The WC fixture list is known
    ahead, so this is a batch over `fixture_ids`. Each resolution is cached by
    `resolve_tactical_read`; `on_result` is an optional per-fixture hook (telemetry,
    UI skeleton fill). Returns the resolutions keyed by fixture_id."""
    cache = cache if cache is not None else _default_tactical_cache()
    lineup_versions = lineup_versions or {}
    out: Dict[str, TacticalResolution] = {}
    for fid in fixture_ids:
        res = resolve_tactical_read(
            fid, pass0_fn, cache, lineup_version=lineup_versions.get(fid))
        out[fid] = res
        if on_result is not None:
            on_result(fid, res)
    return out


# --------------------------------------------------------------- module-level caches
_TACTICAL_CACHE: Optional[TacticalReadCache] = None
_PREDICTION_CACHE: Optional[PredictionCache] = None
_cache_lock = threading.Lock()


def _default_tactical_cache() -> TacticalReadCache:
    global _TACTICAL_CACHE
    if _TACTICAL_CACHE is None:
        with _cache_lock:
            if _TACTICAL_CACHE is None:
                _TACTICAL_CACHE = TacticalReadCache()
    return _TACTICAL_CACHE


def default_prediction_cache() -> PredictionCache:
    global _PREDICTION_CACHE
    if _PREDICTION_CACHE is None:
        with _cache_lock:
            if _PREDICTION_CACHE is None:
                _PREDICTION_CACHE = PredictionCache()
    return _PREDICTION_CACHE


def default_tactical_cache() -> TacticalReadCache:
    """Public accessor for the process-wide tactical_read cache (so the API layer
    and the prewarm pass share one cache)."""
    return _default_tactical_cache()
