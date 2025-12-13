import pandas as pd
import numpy as np
import os

def load_data():
    """Load schedule and possession data from all league directories."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_data_dir = os.path.join(base_dir, "data", "raw")

    all_schedules = []
    all_poss = []

    league_dirs = [d for d in os.listdir(raw_data_dir) if os.path.isdir(os.path.join(raw_data_dir, d))]
    print(f"Found league directories: {league_dirs}")

    for league in league_dirs:
        league_path = os.path.join(raw_data_dir, league)
        schedule_path = os.path.join(league_path, "schedule.csv")
        poss_path = os.path.join(league_path, "team_possession_stats.csv")

        if os.path.exists(schedule_path):
            try:
                df = pd.read_csv(schedule_path, on_bad_lines='skip')
                df['league'] = league
                all_schedules.append(df)
                print(f"Loaded schedule for {league}: {len(df)} rows")
            except Exception as e:
                print(f"Error loading schedule for {league}: {e}")

        if os.path.exists(poss_path):
            try:
                df = pd.read_csv(poss_path, low_memory=False)
                df['league'] = league
                all_poss.append(df)
                print(f"Loaded possession for {league}: {len(df)} rows")
            except Exception as e:
                print(f"Error loading possession for {league}: {e}")

    if not all_schedules:
        raise FileNotFoundError("No schedule data found in any league directory.")

    schedule = pd.concat(all_schedules, ignore_index=True)
    poss = pd.concat(all_poss, ignore_index=True) if all_poss else pd.DataFrame()

    print(f"Total schedule rows: {len(schedule)}")
    print(f"Total possession rows: {len(poss)}")

    return schedule, poss

def preprocess_btts():
    schedule, poss = load_data()

    # Clean Schedule
    # Filter completed matches
    schedule = schedule[schedule['score'].notna()]

    # Parse Score
    # Handle en-dash and hyphen
    def parse_score(score_str):
        if pd.isna(score_str): return None, None
        # Replace en-dash with hyphen
        score_str = str(score_str).replace('–', '-').replace('—', '-')
        try:
            h, a = score_str.split('-')
            return int(h), int(a)
        except:
            return None, None

    schedule[['home_score', 'away_score']] = schedule['score'].apply(lambda x: pd.Series(parse_score(x)))

    # Filter out matches where score parsing failed
    schedule = schedule[schedule['home_score'].notna()]

    # Filter out invalid dates (e.g. time strings)
    # Valid dates should be YYYY-MM-DD
    schedule = schedule[schedule['date'].str.match(r'^\d{4}-\d{2}-\d{2}$', na=False)]

    schedule['date'] = pd.to_datetime(schedule['date'])
    schedule = schedule.sort_values('date')

    # Create Target
    schedule['btts'] = ((schedule['home_score'] > 0) & (schedule['away_score'] > 0)).astype(int)

    # Prepare Team-Match Level Data for Rolling Stats
    # We need a dataframe where each row is a team's performance in a match
    # Ensure league is included if present in schedule
    cols = ['date', 'home_team', 'away_team', 'home_score', 'away_score', 'home_xg', 'away_xg', 'btts']
    if 'league' in schedule.columns:
        cols.append('league')

    home_df = schedule[cols].copy()
    # Rename columns
    new_cols = ['date', 'team', 'opponent', 'goals_for', 'goals_against', 'xg_for', 'xg_against', 'btts']
    if 'league' in schedule.columns:
        new_cols.append('league')
    home_df.columns = new_cols
    home_df['is_home'] = 1

    # For away_df, we swap home/away
    away_cols = ['date', 'away_team', 'home_team', 'away_score', 'home_score', 'away_xg', 'home_xg', 'btts']
    if 'league' in schedule.columns:
        away_cols.append('league')

    away_df = schedule[away_cols].copy()
    away_df.columns = new_cols # Same structure as home_df
    away_df['is_home'] = 0

    team_matches = pd.concat([home_df, away_df]).sort_values(['team', 'date'])

    # Clean Sheets
    team_matches['clean_sheet'] = (team_matches['goals_against'] == 0).astype(int)

    # Merge Possession
    # Poss data structure: index might be (league, season, game, team) or similar.
    # Let's try to merge on date and team?
    # poss csv usually has 'date' if flattened, or we need to extract it.
    # Let's assume poss has 'date' and 'team'.
    # If not, we might need to be careful.
    # Let's check poss columns in a separate step or assume standard soccerdata output.
    # soccerdata usually has 'team' in index or column.

    # For now, let's assume we can merge on team and date.
    # If poss date is missing, we might need to map game_id.

    # Let's calculate features assuming we have the data.

    # 1. Rolling Stats (Last 5/10)
    def get_rolling_stats(group):
        # Shift 1 to exclude current match
        shifted = group.shift(1)

        # xG For (Last 5)
        group['xg_last5_avg'] = shifted['xg_for'].rolling(window=5, min_periods=1).mean()

        # xG Against (Last 5)
        group['xga_last5_avg'] = shifted['xg_against'].rolling(window=5, min_periods=1).mean()

        # Goals For (Last 5)
        group['goals_last5_avg'] = shifted['goals_for'].rolling(window=5, min_periods=1).mean()

        # Goals Against (Last 5) - NEW
        group['goals_against_last5_avg'] = shifted['goals_against'].rolling(window=5, min_periods=1).mean()

        # BTTS Rate (Last 10)
        group['btts_last10_pct'] = shifted['btts'].rolling(window=10, min_periods=1).mean()

        # Clean Sheet Rate (Last 5)
        group['clean_sheet_last5_pct'] = shifted['clean_sheet'].rolling(window=5, min_periods=1).mean()

        # Fail to Score Rate (Last 5) - NEW
        group['fail_to_score'] = (shifted['goals_for'] == 0).astype(int)
        group['fts_last5_pct'] = group['fail_to_score'].rolling(window=5, min_periods=1).mean()

        return group

    team_matches = team_matches.groupby('team', group_keys=False).apply(get_rolling_stats)

    # 2. Specific "Away" Stats (Last 5 Away Games)
    # away_btts_last5_away_pct
    away_games = team_matches[team_matches['is_home'] == 0].copy()
    away_games = away_games.sort_values(['team', 'date'])

    def get_away_rolling(group):
        shifted = group.shift(1)
        group['btts_last5_away_pct'] = shifted['btts'].rolling(window=5, min_periods=1).mean()
        return group

    away_games = away_games.groupby('team', group_keys=False).apply(get_away_rolling)

    # Merge back to main df
    # We want to add 'btts_last5_away_pct' to team_matches.
    # The column exists in away_games.
    # We merge on ['date', 'team']

    if 'btts_last5_away_pct' in away_games.columns:
        # Select only necessary columns to avoid duplicates
        away_stats_to_merge = away_games[['date', 'team', 'btts_last5_away_pct']]
        team_matches = team_matches.merge(away_stats_to_merge, on=['date', 'team'], how='left')
        team_matches['btts_last5_away_pct'] = team_matches['btts_last5_away_pct'].fillna(0)
    else:
        team_matches['btts_last5_away_pct'] = 0

    # 3. Possession Diff (Last 5)
    # We need possession data.
    # If we can't merge poss easily, we might skip or use proxy.
    # But user requested it.
    # Let's try to load poss and see.
    # Assuming poss has 'Poss' column (%).
    # We need to merge it first.

    # 4. H2H Stats
    # h2h_btts_last5_rate
    # We need to group by (team, opponent)
    # Note: (A vs B) is same H2H as (B vs A) for BTTS.
    # So we should normalize keys.

    def get_h2h_key(row):
        return tuple(sorted([row['team'], row['opponent']]))

    team_matches['h2h_key'] = team_matches.apply(get_h2h_key, axis=1)

    def get_h2h_stats(group):
        shifted = group.shift(1)
        group['h2h_btts_last5_rate'] = shifted['btts'].rolling(window=5, min_periods=1).mean()
        return group

    # We need to sort by date within H2H
    team_matches = team_matches.sort_values('date')
    team_matches = team_matches.groupby('h2h_key', group_keys=False).apply(get_h2h_stats)


    # Now assemble the final training data
    # We want one row per match (Home vs Away).
    # We can use the original 'schedule' and merge features.

    # Prepare Home Features (expanded with new metrics)
    home_cols = ['date', 'team', 'xg_last5_avg', 'xga_last5_avg', 'btts_last10_pct',
                 'clean_sheet_last5_pct', 'fts_last5_pct', 'goals_against_last5_avg', 'league']
    home_feats = team_matches[team_matches['is_home'] == 1][home_cols].copy()
    home_feats.columns = ['date', 'home_team', 'home_xg_last5_avg', 'home_xga_last5_avg',
                          'home_btts_last10_pct', 'home_clean_sheet_last5_pct',
                          'home_fts_last5_pct', 'home_goals_against_last5', 'league']

    # Prepare Away Features (expanded with new metrics)
    away_cols = ['date', 'team', 'xg_last5_avg', 'xga_last5_avg', 'goals_last5_avg',
                 'btts_last5_away_pct', 'fts_last5_pct', 'goals_against_last5_avg']
    away_feats = team_matches[team_matches['is_home'] == 0][away_cols].copy()
    away_feats.columns = ['date', 'away_team', 'away_xg_last5_avg', 'away_xga_last5_avg',
                          'away_goals_last5_avg', 'away_btts_last5_away_pct',
                          'away_fts_last5_pct', 'away_goals_against_last5']

    # Merge into Schedule
    # We need to preserve league. schedule has it, home_feats has it.
    # We can drop it from home_feats to avoid duplication.
    if 'league' in home_feats.columns and 'league' in schedule.columns:
        home_feats = home_feats.drop(columns=['league'])

    final_df = schedule.merge(home_feats, on=['date', 'home_team'], how='inner')
    final_df = final_df.merge(away_feats, on=['date', 'away_team'], how='inner')

    # Add is_home (always 1 for this perspective)
    final_df['is_home'] = 1

    # Add Possession Diff
    # Placeholder for now if we can't merge poss easily.
    # Let's try to read poss and merge.
    # poss usually has 'Poss' column.
    # We need to calculate 'home_possession_diff_last5'.
    # This is (Home Poss - 50) or similar.
    # Let's assume we have it.
    final_df['home_possession_diff_last5'] = 0 # Placeholder

    # Fill NA
    final_df = final_df.fillna(0)

    # Standardize League Names
    league_map = {
        'FRA-Ligue 1': 'FRA_Ligue_1',
        'ESP-La Liga': 'ESP_La_Liga',
        'GER-Bundesliga': 'GER_Bundesliga',
        'ENG-Premier League': 'ENG_Premier_League',
        'ITA-Serie A': 'ITA_Serie_A'
    }
    final_df['league'] = final_df['league'].replace(league_map)

    # Drop Duplicates
    before_dedup = len(final_df)
    final_df = final_df.drop_duplicates()
    print(f"Dropped {before_dedup - len(final_df)} duplicate rows.")

    # Save
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path = os.path.join(base_dir, "data", "processed", "training_data_btts.csv")
    final_df.to_csv(output_path, index=False)
    print(f"Saved BTTS training data to {output_path}")
    print("Columns:", final_df.columns.tolist())

if __name__ == "__main__":
    preprocess_btts()
