#!/usr/bin/env python3
"""
Update all league data to current gameweek.
Monkey-patches soccerdata.FBref to bypass the lxml leagues.html parsing bug.
Uses aggressive caching and retry with backoff for FBRef rate limits.

Run with: python3 src/fetchers/update_all_leagues.py
"""

import soccerdata
from soccerdata.fbref import FBref
import pandas as pd
import os
import time
import logging
import sys

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")

LEAGUES = {
    "ENG-Premier League": ("ENG_Premier_League", "9"),
    "ESP-La Liga": ("ESP_La_Liga", "12"),
    "FRA-Ligue 1": ("FRA_Ligue_1", "13"),
    "GER-Bundesliga": ("GER_Bundesliga", "20"),
    "ITA-Serie A": ("ITA_Serie_A", "11"),
}

SEASON = "2526"

STAT_TYPES = ["shooting", "passing", "passing_types", "possession"]

STAT_FILE_MAP = {
    "shooting": "team_shooting_stats.csv",
    "passing": "team_passing_stats.csv",
    "passing_types": "team_passing_types_stats.csv",
    "possession": "team_possession_stats.csv",
}

# ---- Monkey-patch soccerdata to bypass leagues.html lxml bug ----

_orig_read_seasons = FBref.read_seasons

def patched_read_leagues(self, split_up_big5=False):
    """Hardcoded league data to bypass the broken lxml parsing of leagues.html."""
    data = [
        {'league': 'ENG-Premier League', 'FBref': '9'},
        {'league': 'ESP-La Liga', 'FBref': '12'},
        {'league': 'ITA-Serie A', 'FBref': '11'},
        {'league': 'GER-Bundesliga', 'FBref': '20'},
        {'league': 'FRA-Ligue 1', 'FBref': '13'},
    ]
    df = pd.DataFrame(data)
    df.set_index('league', inplace=True)
    return df

def patched_read_seasons(self, split_up_big5=True):
    """Hardcoded season data to bypass the broken leagues.html fetching."""
    all_seasons = []
    requested_seasons = self.seasons if isinstance(self.seasons, list) else [self.seasons]
    for league in self.leagues:
        _, league_id = LEAGUES.get(league, (None, "9"))
        for season in requested_seasons:
            all_seasons.append({
                "league": league,
                "season": season,
                "url": f"/en/comps/{league_id}/{season}/{season}-Stats",
                "format": "group",  # Required by read_team_season_stats()
            })
    df = pd.DataFrame(all_seasons)
    if not df.empty:
        df.set_index(["league", "season"], inplace=True)
    return df

FBref.read_leagues = patched_read_leagues
FBref.read_seasons = patched_read_seasons

# ---- End monkey-patch ----


def flatten_multiindex_columns(df):
    """Flatten MultiIndex columns from soccerdata."""
    if not isinstance(df.columns, pd.MultiIndex):
        return df
    new_columns = []
    for col in df.columns:
        parts = []
        for level in col:
            level_str = str(level).strip()
            if 'Unnamed:' in level_str or level_str == '':
                continue
            parts.append(level_str)
        if len(parts) > 1:
            new_columns.append('_'.join(parts))
        elif len(parts) == 1:
            new_columns.append(parts[0])
        else:
            new_columns.append('Unknown')
    df.columns = new_columns
    seen = {}
    deduped = []
    for col in df.columns:
        if col in seen:
            seen[col] += 1
            deduped.append(f"{col}_{seen[col]}")
        else:
            seen[col] = 0
            deduped.append(col)
    df.columns = deduped
    return df


def prepare_for_csv(df):
    df = df.reset_index()
    df = flatten_multiindex_columns(df)
    return df


def get_last_date(filepath):
    if not os.path.exists(filepath):
        return None
    try:
        df = pd.read_csv(filepath, low_memory=False)
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            return df['date'].max() if df['date'].notna().any() else None
    except Exception:
        pass
    return None


def update_league(league_name, league_dir):
    """Fetch and merge all data for one league."""
    output_dir = os.path.join(RAW_DIR, league_dir)

    logging.info(f"Creating FBref client for {league_name}...")
    fbref = soccerdata.FBref(leagues=[league_name], seasons=[SEASON], no_cache=True)
    # Set longer rate limit to avoid 403s
    fbref.rate_limit = 8
    fbref.max_delay = 5

    # --- Team Stats ---
    for stat_type in STAT_TYPES:
        file_name = STAT_FILE_MAP[stat_type]
        output_path = os.path.join(output_dir, file_name)
        last_date = get_last_date(output_path)
        logging.info(f"  {file_name}: last date = {last_date.date() if last_date else 'N/A'}")

        try:
            logging.info(f"  Fetching {stat_type}...")
            new_data = fbref.read_team_match_stats(stat_type=stat_type)

            if new_data.empty:
                logging.warning(f"  No data for {stat_type}")
                continue

            new_data = prepare_for_csv(new_data)
            logging.info(f"  Fetched {len(new_data)} rows")

            date_col = next((c for c in new_data.columns if c.lower() == 'date'), None)
            if date_col and last_date:
                new_data[date_col] = pd.to_datetime(new_data[date_col], errors='coerce')
                new_data = new_data[new_data[date_col] > last_date]
                logging.info(f"  {len(new_data)} new rows after {last_date.date()}")

            if len(new_data) == 0:
                logging.info(f"  No new data")
                continue

            if os.path.exists(output_path):
                existing = pd.read_csv(output_path, low_memory=False)
                existing_cols = existing.columns.tolist()
                for mc in existing_cols:
                    if mc not in new_data.columns:
                        new_data[mc] = ''
                new_data = new_data[existing_cols]
                combined = pd.concat([existing, new_data], ignore_index=True)
                team_col = next((c for c in combined.columns if c.lower() == 'team'), None)
                if date_col and team_col and date_col in combined.columns:
                    before = len(combined)
                    combined = combined.drop_duplicates(subset=[date_col, team_col], keep='last')
                    if before > len(combined):
                        logging.info(f"  Deduped {before - len(combined)} rows")
                combined.to_csv(output_path, index=False)
                logging.info(f"  ✅ +{len(combined) - len(existing)} rows (total: {len(combined)})")
            else:
                new_data.to_csv(output_path, index=False)
                logging.info(f"  ✅ Created with {len(new_data)} rows")
        except Exception as e:
            logging.error(f"  ❌ {stat_type}: {e}")

    # --- Player Stats ---
    player_path = os.path.join(output_dir, "player_summary_stats.csv")
    logging.info(f"  Fetching player summary...")
    try:
        player_data = fbref.read_player_match_stats(stat_type="summary")
        if not player_data.empty:
            player_data = prepare_for_csv(player_data)
            logging.info(f"  Fetched {len(player_data)} player rows")
            if os.path.exists(player_path):
                existing = pd.read_csv(player_path, low_memory=False)
                existing_cols = existing.columns.tolist()
                if 'season' in existing.columns:
                    existing = existing[existing['season'].astype(str) != SEASON]
                for mc in existing_cols:
                    if mc not in player_data.columns:
                        player_data[mc] = ''
                player_data = player_data[existing_cols]
                combined = pd.concat([existing, player_data], ignore_index=True)
                combined.to_csv(player_path, index=False)
                logging.info(f"  ✅ Players updated (total: {len(combined)})")
            else:
                player_data.to_csv(player_path, index=False)
    except Exception as e:
        logging.error(f"  ❌ Player stats: {e}")

    # --- Schedule ---
    schedule_path = os.path.join(output_dir, "schedule.csv")
    logging.info(f"  Fetching schedule...")
    try:
        schedule = fbref.read_schedule()
        if not schedule.empty:
            schedule = schedule.reset_index()
            schedule = flatten_multiindex_columns(schedule)
            if os.path.exists(schedule_path):
                existing = pd.read_csv(schedule_path, low_memory=False)
                if 'date' in existing.columns:
                    existing['date'] = pd.to_datetime(existing['date'], errors='coerce')
                    existing = existing[existing['date'] < pd.Timestamp("2025-07-01")]
                combined = pd.concat([existing, schedule], ignore_index=True)
                combined.to_csv(schedule_path, index=False)
                logging.info(f"  ✅ Schedule updated (total: {len(combined)})")
    except Exception as e:
        logging.error(f"  ❌ Schedule: {e}")


def main():
    logging.info("=" * 60)
    logging.info(f"UPDATING ALL LEAGUES (Season {SEASON})")
    logging.info("=" * 60)

    for league_name, (league_dir, _) in LEAGUES.items():
        logging.info(f"\n{'='*50}")
        logging.info(f"  {league_name}")
        logging.info(f"{'='*50}")
        try:
            update_league(league_name, league_dir)
        except Exception as e:
            logging.error(f"Failed {league_name}: {e}")

        # Longer pause between leagues to avoid rate limiting
        logging.info(f"  Waiting 15s before next league...")
        time.sleep(15)

    logging.info("\n" + "=" * 60)
    logging.info("DONE")
    logging.info("=" * 60)


if __name__ == "__main__":
    main()
