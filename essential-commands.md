# Essential Commands Cheat Sheet

This document serves as a quick reference for the most common commands used in the football analysts project. Run all commands from the **project root** unless otherwise specified.

---

## 1. Setup & Environment

Ensure your virtual environment is active before running any Python scripts.

```bash
# Activate Python Virtual Environment
source .venv/bin/activate

# fetcher virtual environment
source .venv_scraper/bin/activate

# Install/Update Frontend Dependencies
cd web && npm install && cd ..
```

---

## 2. Data Fetching

Fetch new data for leagues and seasons.

### DB-direct (preferred — writes to `src/data/raw.db`)

Use the scraper venv. Upserts on natural keys, so re-runs heal broken rows.

```bash
# Weekly refresh — all leagues, current season (auto-resolved from today's date)
.venv_scraper/bin/python -m src.fetchers.update_weekly_db

# Subset of leagues; --league can be repeated
.venv_scraper/bin/python -m src.fetchers.update_weekly_db --league ENG_Premier_League
.venv_scraper/bin/python -m src.fetchers.update_weekly_db --league ENG_Premier_League --league ESP_La_Liga

# Pin a season explicitly
.venv_scraper/bin/python -m src.fetchers.update_weekly_db --season 2526

# Lower-level fetcher — historical seasons, single-stat refetches
.venv_scraper/bin/python -m src.fetchers.fetch_to_raw_db                                          # all leagues × all seasons
.venv_scraper/bin/python -m src.fetchers.fetch_to_raw_db --league ITA_Serie_A                     # one league, all seasons
.venv_scraper/bin/python -m src.fetchers.fetch_to_raw_db --league ENG_Premier_League --season 2324
.venv_scraper/bin/python -m src.fetchers.fetch_to_raw_db --league ESP_La_Liga --season 2122 --stat passing --skip-schedule

# Inspect raw.db
sqlite3 src/data/raw.db ".tables"
sqlite3 src/data/raw.db "SELECT league, COUNT(*) FROM matches GROUP BY league;"
```

### Legacy CSV fetchers (kept for now; do not use for new work)

```bash
python -m src.fetchers.update_weekly_data                                  # all active leagues, CSV
python -m src.fetchers.update_epl_only                                     # EPL fast path, CSV
python -m src.fetchers.fetch_all_data_robust --league "ENG_Premier_League" # full season CSV
```

### Other sports

```bash
python -m src.fetchers.update_nba_data
python -m src.fetch_nhl_data
```

---

## 3. Data Preprocessing

Convert raw data into training-ready CSVs.

### Category-Specific Stats (Shots, Passes, BTTS, Goals, Corners)

```bash
# Standard Preprocessing Flow (Runs shots, passes, btts, goals, corners)
python -m src.preprocessing.preprocess_all
```

### Match Outcome (1X2) & ELO Flow

These must be run in order:

```bash
# 1. Generate Base Matches
python -m src.preprocessing.preprocessing_match_outcome

# 2. Enrich with ELO and Rest Statistics
python -m src.preprocessing.add_elo_to_training

# 3. Asian Handicap Preprocessing (Optional/Specific)
python -m src.preprocessing.preprocessing_asian_handicap
```

---

## 4. Model Training

Retrain your models with the latest preprocessed data.

```bash
# Unified Training (Retrains Shots, Passes, BTTS, Goals, Corners, 1X2, and Asian Handicap)
python -m src.training.train_all_models

# Individual Model Training (Examples)
python -m src.training.train_match_outcome_model
python -m src.training.train_asian_handicap_model
python -m src.training.train_nhl_1x2_model
```

---

## 5. Running the Application

Start the backend and frontend services.

### Backend API (FastAPI)

```bash
# Standard Start
python -m src.app.api

# Development Start (Auto-reload on changes)
uvicorn src.app.api:app --reload
```

### Frontend Web (Vite)

```bash
# Run from the web directory
cd web
npm run dev
```

---

## 6. Utilities

```bash
# Evaluate all models
python -m src.training.evaluate_models

# Test API Inference
python -m src.test_inference
```

---

## 7. Data Status (raw.db, as of 2026-04-25)

Schedule = matches table; Played = matches with scores; S/P/PT/Po = team_shooting / team_passing / team_passing_types / team_possession game counts. ✅ = full coverage; 🟡 = partial; ❌ = missing.

### EPL (`ENG-Premier League`) — training-ready

| Season | Sched | Played | S | P | PT | Po |
|---|---|---|---|---|---|---|
| 2122 | 380 | 380 | 380 | 368 | 380 | 380 |
| 2223 | 380 | 380 | 380 | 378 | 380 | 380 |
| 2324 | 380 | 380 | 380 | 378 | 380 | 380 |
| 2425 | 380 | 380 | 380 | 374 | 380 | 380 |
| 2526 | 333 | 333 | 333 | 333 | 333 | 333 |

### La Liga (`ESP-La Liga`) — training-ready except 2122 passing

| Season | Sched | Played | S | P | PT | Po |
|---|---|---|---|---|---|---|
| 2122 | 380 | 380 | 380 | **1 🔴** | 380 | 380 |
| 2223 | 380 | 380 | 380 | 374 | 380 | 380 |
| 2324 | 380 | 380 | 380 | 368 | 380 | 380 |
| 2425 | 380 | 380 | 380 | 374 | 380 | 380 |
| 2526 | 321 | 321 | 321 | 321 | 321 | 321 |

Heal: `.venv_scraper/bin/python -m src.fetchers.fetch_to_raw_db --league ESP_La_Liga --season 2122 --stat passing --skip-schedule`

### Ligue 1 (`FRA-Ligue 1`) — historical missing

| Season | Sched | Played | S | P | PT | Po |
|---|---|---|---|---|---|---|
| 2122–2425 | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| 2526 | 262 | 262 | 262 | 262 | 262 | 262 |

Heal historical: `for s in 2122 2223 2324 2425; do .venv_scraper/bin/python -m src.fetchers.fetch_to_raw_db --league FRA_Ligue_1 --season $s; done`

### Bundesliga (`GER-Bundesliga`) — historical missing + 2526 passing partial

| Season | Sched | Played | S | P | PT | Po |
|---|---|---|---|---|---|---|
| 2122–2425 | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| 2526 | 217 | 217 | 206 | 81 🟡 | 217 | 217 |

Heal historical: same pattern as Ligue 1, swap league name.
Heal 2526 passing: `.venv_scraper/bin/python -m src.fetchers.fetch_to_raw_db --league GER_Bundesliga --season 2526 --stat passing --skip-schedule`

### Serie A (`ITA-Serie A`) — completely missing

```bash
.venv_scraper/bin/python -m src.fetchers.fetch_to_raw_db --league ITA_Serie_A
```

### Validation query (drop into sqlite3)

```sql
WITH per_season AS (
  SELECT
    CASE
      WHEN date >= '2025-08-01' THEN '2526'
      WHEN date >= '2024-08-01' THEN '2425'
      WHEN date >= '2023-08-01' THEN '2324'
      WHEN date >= '2022-08-01' THEN '2223'
      WHEN date >= '2021-08-01' THEN '2122'
    END AS season,
    league, game_id, date, home_score
  FROM matches
)
SELECT league, season, COUNT(*) AS sched,
       SUM(CASE WHEN home_score IS NOT NULL THEN 1 ELSE 0 END) AS played,
       (SELECT COUNT(DISTINCT g) FROM (SELECT ts.game_id g FROM team_shooting ts JOIN per_season p ON p.game_id=ts.game_id WHERE p.season=ps.season AND p.league=ps.league)) AS s,
       (SELECT COUNT(DISTINCT g) FROM (SELECT tp.game_id g FROM team_passing tp JOIN per_season p ON p.game_id=tp.game_id WHERE p.season=ps.season AND p.league=ps.league)) AS p,
       (SELECT COUNT(DISTINCT g) FROM (SELECT tpt.game_id g FROM team_passing_types tpt JOIN per_season p ON p.game_id=tpt.game_id WHERE p.season=ps.season AND p.league=ps.league)) AS pt,
       (SELECT COUNT(DISTINCT g) FROM (SELECT tps.game_id g FROM team_possession tps JOIN per_season p ON p.game_id=tps.game_id WHERE p.season=ps.season AND p.league=ps.league)) AS po
FROM per_season ps
GROUP BY league, season
ORDER BY league, season;
```
