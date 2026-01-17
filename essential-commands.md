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

```bash
# Weekly Update (Fetch latest results for all active leagues)
python -m src.fetchers.update_weekly_data

# Weekly Update (Fetch latest results for all active leagues)
python3 update_weekly_data.py                    # Update all leagues
python3 update_weekly_data.py --league "ENG-Premier League"  # Update single league

# Robust League Fetch (Fetch full season data for a specific league)
python -m src.fetchers.fetch_all_data_robust --league "ENG_Premier_League"

# NBA Data Update
python -m src.fetchers.update_nba_data

# NHL Data Fetch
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
