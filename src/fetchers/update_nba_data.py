
import pandas as pd
import time
from datetime import timedelta
import sys
import os
import json

# Add src to path to allow imports
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from fetchers.nba_fetcher import (
    raw_to_game_df, game_df_to_team_stats, calculate_rolling_stats, create_model_data,
    SEASONS, calculate_possessions
)
from nba_api.stats.endpoints import leaguegamelog

DATA_FILE = 'src/data/processed/nba/nba_data.csv'
STATS_FILE = 'src/data/processed/nba/latest_nba_stats.json'

def update_nba_data():
    print("Checking for NBA data updates...")

    # 1. Load existing data
    if not os.path.exists(DATA_FILE):
        print(f"File {DATA_FILE} not found. Please run nba_fetcher.py first to create the initial dataset.")
        return

    existing_df = pd.read_csv(DATA_FILE)
    existing_df['GAME_DATE'] = pd.to_datetime(existing_df['GAME_DATE'])

    # Find last game date
    last_date = existing_df['GAME_DATE'].max()
    print(f"Last game date in database: {last_date.date()}")

    # Determine start date for fetch (last_date + 1 day)
    # Actually, we can just fetch the current season's games and filtering is safer
    # leveraging the API to filter by date is inconsistent sometimes.
    # We will fetch current season.

    current_season = SEASONS[-1] # Assuming SEASONS is ordered and last is current
    print(f"Fetching updates for season: {current_season}")

    try:
        log = leaguegamelog.LeagueGameLog(season=current_season, player_or_team_abbreviation='T', timeout=60)
        new_raw_df = log.get_data_frames()[0]
        new_raw_df['SEASON_ID'] = current_season
        new_raw_df['GAME_DATE'] = pd.to_datetime(new_raw_df['GAME_DATE'])
    except Exception as e:
        print(f"Error fetching data: {e}")
        return

    # Filter for games AFTER last_date
    # We technically only need games > last_date.
    # But to prevent duplicates firmly, we filter by GAME_ID not present in existing.

    existing_game_ids = existing_df['GAME_ID'].unique()
    # Normalize to int for robust comparison
    existing_game_ids = set(existing_game_ids.astype(int))

    # standardize raw
    new_raw_df['GAME_ID'] = new_raw_df['GAME_ID'].astype(int)

    # Filter new games
    new_games_raw = new_raw_df[~new_raw_df['GAME_ID'].isin(existing_game_ids)]

    # Convert back to string/object if needed, or keep as int.
    # nba_fetcher functions might expect int or not care (pandas handles it).
    # ensure GAME_ID is consistent.

    if new_games_raw.empty:
        print("No new games found.")
        return

    print(f"Found {len(new_games_raw) // 2} new games (raw rows: {len(new_games_raw)}). processing...")

    # 2. Process New Games (to match schema)
    # We need to process them to get game_df format
    new_game_df = raw_to_game_df(new_games_raw)

    # 3. Combine with History for Rolling Calculation
    # We need to reconstruct the "team stats" stream from existing_df to feed the rolling window.
    # existing_df corresponds to 'game_df' structure (cols: GAME_DATE, HOME_TEAM, HOME_OFF_RTG...)
    # So we can just use game_df_to_team_stats on existing_df

    # Ensure existing_df has necessary columns
    # We need: GAME_DATE, HOME_TEAM, AWAY_TEAM, HOME_OFF_RTG, AWAY_OFF_RTG, PACE, HOME_TOV, AWAY_TOV, HOME_REB, AWAY_REB
    # existing_df has these (HOME_PTS, HOME_POSS, etc... wait)
    # existing_df loaded from CSV has HOME_OFF_RTG etc. yes.
    # Just need to ensure PACE is there.
    # existing_df has 'PACE' (calculated in nba_fetcher as GAME_POSS).
    # wait, 'nba_fetcher' saves 'game_df' merged with rolling stats.
    # Does 'final_df' keep 'PACE'?
    # create_model_data merges:
    # final_df = pd.merge(game_df, h_stats... )
    # It retains keys and left cols?
    # Default merge is inner. Columns with same names get suffixes _x, _y if collision.
    # game_df has PACE. h_stats has HOME_AVG_PACE.
    # So final_df should have PACE.

    # We need to ensure 'existing_df' corresponds to 'game_df' structure perfectly or 'game_df_to_team_stats' might fail?
    # game_df_to_team_stats uses: ['GAME_DATE', 'HOME_TEAM', 'HOME_OFF_RTG', 'HOME_DEF_RTG', 'PACE', 'HOME_TOV', 'HOME_REB']
    # existing_df has these.

    total_game_df = pd.concat([existing_df, new_game_df], ignore_index=True)
    total_game_df['GAME_DATE'] = pd.to_datetime(total_game_df['GAME_DATE'])
    total_game_df = total_game_df.sort_values('GAME_DATE')

    # Convert to team stream
    # Ensure no duplicates in total_game_df before processing (though filter should prevent it)
    total_game_df = total_game_df.drop_duplicates(subset=['GAME_ID'])

    total_team_stats = game_df_to_team_stats(total_game_df)

    # 4. Calculate Rolling Stats
    total_team_stats = calculate_rolling_stats(total_team_stats)

    # 5. Extract ONLY the new games for saving
    # New games are those in new_game_df['GAME_ID']

    # We need to pass the *new_game_df* and *total_team_stats* to create_model_data?
    # create_model_data merges game_df with combined_stats.
    # If we pass new_game_df, and total_team_stats (which has timestamps), it should match correctly mapping the "entering" stats.
    # Yes, create_model_data merges on GAME_DATE and TEAM.

    # We can just filter new_final_df by GAME_ID in new_game_df

    new_final_df = create_model_data(new_game_df, total_team_stats)

    # Sanity check
    if len(new_final_df) != len(new_game_df):
        print(f"Warning: Processed row count mismatch. Input: {len(new_game_df)}, Output: {len(new_final_df)}")
        # Drop duplicates in result if any
        new_final_df = new_final_df.drop_duplicates(subset=['GAME_ID'])

    print(f"Processed {len(new_final_df)} new games for appending.")

    # 6. Append and Save
    # We append to file directly or concat and save all?
    # Concat and save all ensures order and cleanliness.

    updated_full_df = pd.concat([existing_df, new_final_df], ignore_index=True)
    updated_full_df = updated_full_df.sort_values('GAME_DATE')
    # Drop duplicates just in case
    updated_full_df = updated_full_df.drop_duplicates(subset=['GAME_ID'])

    updated_full_df.to_csv(DATA_FILE, index=False)
    print(f"Updated {DATA_FILE}. Total games: {len(updated_full_df)}")

    # 7. Update latest_nba_stats.json
    # We use total_team_stats which includes the very latest games

    latest_stats = {}
    teams = total_team_stats['TEAM'].unique()
    window = 10

    print("Updating latest team stats...")
    for team in teams:
        team_games = total_team_stats[total_team_stats['TEAM'] == team].sort_values('GAME_DATE')
        if len(team_games) < 5:
            continue

        last_window = team_games.tail(window)

        latest_stats[team] = {
            'AVG_OFF_RTG': last_window['OFF_RTG'].mean(),
            'AVG_DEF_RTG': last_window['DEF_RTG'].mean(),
            'AVG_PACE': last_window['PACE'].mean(),
            'AVG_TOV': last_window['TOV'].mean(),
            'AVG_REB': last_window['REB'].mean(),
            'LAST_GAME_DATE': str(team_games.iloc[-1]['GAME_DATE'].date())
        }

    with open(STATS_FILE, 'w') as f:
        json.dump(latest_stats, f, indent=4)
    print(f"Updated {STATS_FILE}")

if __name__ == "__main__":
    update_nba_data()
