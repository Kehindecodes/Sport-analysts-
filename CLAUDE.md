# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

API-only prediction service for Football (EPL, La Liga, Serie A, Bundesliga, Ligue 1), NBA, and NHL. FastAPI backend serves ML predictions (1X2, BTTS, Over/Under goals, corners, Asian handicap, player shots/passes). Consumed by the SCOUT_AI agent (separate repo) via `/api/scout/predictions`; player-prop predictions are owned by a separate codebase.

## Environment

Two separate Python virtualenvs — activate the right one:

```bash
source .venv/bin/activate          # app, preprocessing, training (pandas, scikit-learn, xgboost, fastapi)
source .venv_scraper/bin/activate  # fetchers that scrape fbref / use soccerdata
```

Python scripts are invoked as modules from the repo root (e.g. `python -m src.app.api`) — the package layout relies on the repo root being on `PYTHONPATH`, which is set in Docker but assumed locally.

## Commands

### Run app

```bash
uvicorn src.app.api:app --reload        # API on :8000 (dev)
python -m src.app.api                   # API on :8000 (no reload)
```

### Environment variables

- `ODDS_API_KEY` — The Odds API key (football + NBA). If unset, odds fetching is skipped (predictions still work, just without bookmaker comparison).
- `SCOUT_AI_API_KEY` — shared secret enforced on `/api/scout/*` via `X-API-Key` header. If unset, the endpoint is open (dev mode).
- `ALLOWED_ORIGINS` — CORS allow-list, comma-separated. Defaults to `null` (file://) + localhost dev ports for the SCOUT_AI browser consumer. Set to `*` to disable the allow-list entirely (don't do this in prod).

### Data pipeline (run in order)

```bash
# 1. Fetch — DB-direct (preferred; writes to src/data/raw.db)
.venv_scraper/bin/python -m src.fetchers.update_weekly_db                                  # all leagues, current season
.venv_scraper/bin/python -m src.fetchers.update_weekly_db --league ENG_Premier_League      # subset; --league repeatable
.venv_scraper/bin/python -m src.fetchers.fetch_to_raw_db --league ITA_Serie_A              # one league, all seasons
.venv_scraper/bin/python -m src.fetchers.fetch_to_raw_db --league ENG_Premier_League --season 2324
.venv_scraper/bin/python -m src.fetchers.fetch_to_raw_db --league ESP_La_Liga --season 2122 --stat passing --skip-schedule

# 1a. CSV-direct fetchers (legacy; do not use for new work — see Gotchas)
python -m src.fetchers.update_weekly_data                                 # all active leagues, CSV
python -m src.fetchers.update_epl_only                                    # EPL fast path, CSV
python -m src.fetchers.fetch_all_data_robust --league "ENG_Premier_League"

# 1b. Other sports
python -m src.fetchers.update_nba_data
python -m src.fetch_nhl_data

# 2. Preprocess (standard stats)
python -m src.preprocessing.preprocess_all

# 3. Preprocess match-outcome / 1X2 (ORDER MATTERS — ELO depends on #1)
python -m src.preprocessing.preprocessing_match_outcome
python -m src.preprocessing.add_elo_to_training

# 4. Train
python -m src.training.train_all_models                 # core football models
python -m src.training.train_match_outcome_model        # individual
python -m src.training.evaluate_models
```

`fetch_to_raw_db` is the canonical football fetcher. Both it and `update_weekly_db` write into `src/data/raw.db` via natural-key upserts (`game_id` for matches, `(game_id, team)` for stats), so re-runs heal broken/missing rows — no append/dedup logic. Use `update_weekly_db` for the routine "between gameweeks" refresh; reach for `fetch_to_raw_db` for historical seasons or single-stat refetches.

`current_season()` in `update_weekly_db` resolves the season from today (Aug→new season, otherwise prior), so cron-style invocations need no flags.

Note: `train_all_models.py` currently skips `shot_prediction_model` and `pass_prediction_model` (player stats missing). Re-enable in that file if the player-stat fetchers are restored.

### Inspecting raw.db

```bash
sqlite3 src/data/raw.db ".tables"
sqlite3 src/data/raw.db "SELECT league, COUNT(*) FROM matches GROUP BY league;"
```

Per-league/season coverage query (matches × shooting/passing/passing_types/possession) is the standard validation — see Data status below for the canonical pattern.

## Architecture

### Request flow — `/api/matches?date=YYYY-MM-DD`

This endpoint is the hot path and drives several performance choices that propagate through the codebase:

1. Check on-disk JSON cache at `data/cache/matches_responses/matches_{date}.json`. If hit, return.
2. Read each league's `src/data/raw/<LEAGUE>/schedule.csv`, filter to the target date, fetch odds once per league.
3. Lazy-init `ShotPredictor` and `MatchOutcomePredictor` (see `src/app/api.py:58`, `inference.py:23`). Models are loaded on first property access, double-checked-lock-guarded by `_load_lock`.
4. Fan out matches through `ThreadPoolExecutor(max_workers=5)` — intentionally capped for Render free-tier 512MB RAM. Each task runs BTTS/Goals/Corners/Match Outcome/Correct Score on one fixture.
5. Hydrate cache file and return. Empty dates are cached too, to avoid re-reading schedules.

When editing prediction code, preserve: lazy model loading, per-thread SQLite connections (`inference.py:_get_conn`), and the cache contract. Don't eagerly load models at import.

### `/api/scout/predictions`

SCOUT_AI-shaped adapter. Same call pattern as `/api/predictions/final` — reuses `get_matches` (and therefore the cache + thread pool). Per-match payload: ensemble `model_probabilities` triplet, `model_pick`/`model_confidence`, `derived_markets` (BTTS, O2.5, goals, corners, AH), `model_agreement` (max-min spread between the 1X2 model and Dixon-Coles matrix per outcome — surface model disagreement to the agent without making it do math), plus empty `player_props`/`assumed_lineups` placeholders for the player-prop codebase to fill later. Auth via `X-API-Key` header against `SCOUT_AI_API_KEY` env var (no-op if unset).

### ML model layout

- `src/preprocessing/` — one module per target (btts, goals, corners, passes, match_outcome, asian_handicap). Orchestrated by `preprocess_all.py`. Outputs `src/data/processed/training_data_*.csv`.
- `src/preprocessing/add_elo_to_training.py` is the source of truth for ELO; `elo_calculator.py` is the engine. The 1X2 model depends on this enrichment step.
- `src/training/` — one trainer per model; `train_all_models.py` orchestrates. Outputs `.pkl` / `.json` to `src/models/`.
- `src/models/` — serialized artifacts loaded by `src/app/inference.py`. Predictors: `ShotPredictor`, `MatchOutcomePredictor`, `NBAPredictor`, `NBATotalsPredictor`.

### Databases

Three SQLite files coexist — don't assume one is canonical:

- `src/data/raw.db` — **canonical raw fbref source**, written by `fetch_to_raw_db` / `update_weekly_db`. Tables: `matches`, `team_shooting`, `team_passing`, `team_passing_types`, `team_possession`, `player_summary`. Schema in `src/utils/raw_db.py`. This replaces the per-league CSVs under `src/data/raw/` for new work; preprocessing has not yet been migrated to read from it.
- `football.db` (repo root and `src/app/football.db`) — SQLAlchemy-managed `MatchResult` table via `src/app/database.py`. Bundled into the Docker image.
- `src/data/football_data.db` — feature store read directly via `sqlite3` by `ShotPredictor`/`MatchOutcomePredictor` for team stats at inference time.

Per-league `raw.db` coverage (last validated 2026-04-25): EPL ✅ all 5 seasons, La Liga ✅ except 2122 passing (1/380), Ligue 1/Bundesliga 🟡 only 2526 (historical missing), Serie A ❌ entirely missing. See [essential-commands.md §7](essential-commands.md) for the full breakdown and heal commands.

### Team name aliasing

fbref and odds APIs disagree on team names. `inference.py:TEAM_ALIASES` and `src/fetchers/reconcile_team_names.py` handle the mapping — extend these when adding teams/leagues rather than patching at the call site.

### Deployment

Single-stage Docker image (root `Dockerfile`) — Python 3.9-slim, copies `src/` and `football.db`, runs uvicorn. Render config in `render.yaml`. No frontend, no static serving.

## Known issues

- **Corners model is poisoned by NaN-fill-zero (2026-05-23).** [preprocessing_corners.py:181](src/preprocessing/preprocessing_corners.py#L181) does `team_matches.fillna(0)`, which turns missing `PassTypes_CK` into "team had 0 corners." Source CSVs have CK populated for only ~29% (EPL) / ~40% (La Liga) of rows, so ~67% of training labels are fake zeros. Model systematically under-predicts (~1.5 vs true ~5). The `predicted_corners_total` field in `/api/scout/predictions` is not trustworthy. Fix path: either swap the source to `raw.db.team_passing_types` (which has proper coverage) or `dropna(subset=['CK'])` before fill — and investigate why the CSV fetcher dropped CK for 70% of rows (probably an fbref schema change).

- **Fetcher→preprocessing data gap (2026-05-23).** `update_weekly_db` / `fetch_to_raw_db` write to `raw.db` only, but preprocessing scripts (btts, goals, match_outcome, corners, asian_handicap) still read from the legacy per-league CSVs in `src/data/raw/<league>/`. New rows fetched via the DB path therefore do **not** reach training data. Applies to all leagues. Off-season migration task: either (a) migrate preprocessing to read from `raw.db`, or (b) write a one-off raw.db→CSV exporter to run after each fetch. Until then, retraining after a `update_weekly_db` run will silently reuse stale CSV-vintage data.

## Gotchas

- Two venvs: don't `pip install` scraper deps into `.venv` or vice versa.
- Scripts use `python -m src.X.Y` — running `python src/X/Y.py` directly breaks imports.
- Cache survives restarts (`data/cache/matches_responses/`). When retraining models or fixing prediction logic, delete affected date files or the entire dir — otherwise stale cached responses mask the change.
- `max_workers=5` in `get_matches` is a memory ceiling, not a perf knob. Raising it has OOM'd Render deploys before.
- `src/data/raw/*/*.csv` files are tracked in git and get modified by fetchers — expect large diffs after data updates.
- `improved_selenium_fbref.py` defines its own monkey-patch of `soccerdata.fbref._parse_table`. Both it and `fetch_to_raw_db.py` need the UTF-8 round-trip fix (`html_str.encode("latin-1").decode("utf-8")`) — fbref's cached HTML has no charset declaration, so lxml decodes as latin-1 and mangles en-dashes in score columns. If scores in `matches.home_score`/`away_score` come out NULL after a fetch, this is the regression to look for.
