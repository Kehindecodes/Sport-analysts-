import pandas as pd
import numpy as np
import os

def load_data():
    """Load schedule data from all league directories."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_data_dir = os.path.join(base_dir, "data", "raw")

    all_schedules = []
    league_dirs = [d for d in os.listdir(raw_data_dir) if os.path.isdir(os.path.join(raw_data_dir, d))]
    print(f"Found league directories: {league_dirs}")

    for league in league_dirs:
        schedule_path = os.path.join(raw_data_dir, league, "schedule.csv")
        if os.path.exists(schedule_path):
            try:
                df = pd.read_csv(schedule_path, on_bad_lines='skip')
                df['league'] = league
                all_schedules.append(df)
                print(f"Loaded schedule for {league}: {len(df)} rows")
            except Exception as e:
                print(f"Error loading schedule for {league}: {e}")

    if not all_schedules:
        raise FileNotFoundError("No schedule data found in any league directory.")

    schedule = pd.concat(all_schedules, ignore_index=True)
    print(f"Total schedule rows: {len(schedule)}")
    return schedule

def parse_score(score_str):
    if pd.isna(score_str): return None, None
    score_str = str(score_str).replace('–', '-').replace('—', '-')
    try:
        h, a = score_str.split('-')
        return int(h), int(a)
    except:
        return None, None

def add_rolling_features_pro(df, window_xg=6, window_goals=5):
    df = df.sort_values('date').reset_index(drop=True)

    # Create team history view (one row per team per match)
    # Create team history view (one row per team per match)
    # Ensure league is preserved if present
    cols = ['date','home_team','home_xg','away_xg','home_score','away_score']
    if 'league' in df.columns: cols.append('league')

    home = df[cols].copy()
    away = df[[c.replace('home','temp').replace('away','home').replace('temp','away') if 'home' in c or 'away' in c else c for c in cols]].copy()
    # Fix column names for away manually to be safe
    away_cols = ['date','away_team','away_xg','home_xg','away_score','home_score']
    if 'league' in df.columns: away_cols.append('league')
    away = df[away_cols].copy()

    home.rename(columns={'home_team':'team', 'home_xg':'team_xg', 'away_xg':'opp_xg',
                         'home_score':'team_goals', 'away_score':'opp_goals'}, inplace=True)
    away.rename(columns={'away_team':'team', 'away_xg':'team_xg', 'home_xg':'opp_xg',
                         'away_score':'team_goals', 'home_score':'opp_goals'}, inplace=True)

    team_history = pd.concat([home, away]).sort_values(['team', 'date'])

    # Rolling averages per team
    rolling = team_history.groupby('team')[['team_xg', 'opp_xg', 'team_goals', 'opp_goals']].transform(
        lambda x: x.rolling(window_xg if 'xg' in x.name else window_goals, min_periods=1).mean()
    )

    # Clean Sheets (Last 5)
    # Clean sheet is when opp_goals == 0
    team_history['clean_sheet'] = (team_history['opp_goals'] == 0).astype(int)
    rolling_cs = team_history.groupby('team')['clean_sheet'].transform(
        lambda x: x.rolling(5, min_periods=1).sum() # Sum of clean sheets in last 5
    )
    rolling['clean_sheets_last5'] = rolling_cs

    # Add index to merge back
    rolling['match_idx'] = team_history.index // 2  # each match appears twice
    df['match_idx'] = df.index

    # Merge home team rolling stats
    # We want the stats BEFORE the match, so we shift?
    # The user's code uses `transform` which includes the current row in the window if centered=False (default).
    # But usually for prediction we want stats from PREVIOUS matches.
    # The user's code: `x.rolling(...).mean()`. This includes the current value.
    # We MUST shift to avoid data leakage.
    # The user's code didn't shift explicitly in the transform, but maybe they shifted later?
    # Wait, the user's code:
    # `rolling = team_history.groupby('team')...transform(...)`
    # Then merge back.
    # If I use this for training, I am using the current match's xG to predict the current match's goals?
    # That would be leakage.
    # I should shift the rolling stats by 1.

    # Let's modify to shift.

    team_history_shifted = team_history.groupby('team').shift(1)
    # We need to put back the 'team' column for grouping? No, shift keeps index.
    # Actually, easier to compute rolling then shift.

    # Re-implementing with shift logic for safety

    # Group by team
    def get_rolling(group):
        # Shift first to exclude current match
        shifted = group.shift(1)

        # Calculate rolling on shifted data
        # window_xg=6, window_goals=5

        res = pd.DataFrame(index=group.index)
        res['team_xg_last'] = shifted['team_xg'].rolling(window=window_xg, min_periods=1).mean()
        res['opp_xg_last'] = shifted['opp_xg'].rolling(window=window_xg, min_periods=1).mean()
        res['team_goals_last'] = shifted['team_goals'].rolling(window=window_goals, min_periods=1).mean()
        res['opp_goals_last'] = shifted['opp_goals'].rolling(window=window_goals, min_periods=1).mean()
        res['clean_sheets_last5'] = (shifted['opp_goals'] == 0).astype(int).rolling(window=5, min_periods=1).sum()

        # NEW: Goals volatility (standard deviation of goals scored)
        res['team_goals_std'] = shifted['team_goals'].rolling(window=window_goals, min_periods=2).std().fillna(0)

        return res

    rolling_stats = team_history.groupby('team', group_keys=False).apply(get_rolling)

    # Now we have rolling stats aligned with team_history index.
    # We need to map back to the original df (home and away).

    # team_history was created by concat([home, away]).
    # home indices are 0 to N-1. away indices are 0 to N-1.
    # This is problematic for merging back if indices are duplicated.
    # Let's use the original index from df to track.

    home['match_id'] = df.index
    home['is_home'] = 1
    away['match_id'] = df.index
    away['is_home'] = 0

    team_history = pd.concat([home, away]).sort_values(['team', 'date']).reset_index(drop=True)

    # Apply rolling
    rolling_stats = team_history.groupby('team', group_keys=False).apply(get_rolling)

    # Join rolling stats to team_history
    team_history = team_history.join(rolling_stats)

    # Now split back to home and away
    home_stats = team_history[team_history['is_home'] == 1].set_index('match_id')
    away_stats = team_history[team_history['is_home'] == 0].set_index('match_id')

    # Merge into df
    df = df.join(home_stats[['team_xg_last', 'opp_xg_last', 'team_goals_last', 'clean_sheets_last5', 'team_goals_std']].rename(columns={
        'team_xg_last': 'home_xg_last',
        'opp_xg_last': 'home_xga_last',
        'team_goals_last': 'home_goals_last',
        'clean_sheets_last5': 'home_clean_sheets_last5',
        'team_goals_std': 'home_goals_std'
    }))

    df = df.join(away_stats[['team_xg_last', 'opp_xg_last', 'team_goals_last', 'clean_sheets_last5', 'team_goals_std']].rename(columns={
        'team_xg_last': 'away_xg_last',
        'opp_xg_last': 'away_xga_last',
        'team_goals_last': 'away_goals_last',
        'clean_sheets_last5': 'away_clean_sheets_last5',
        'team_goals_std': 'away_goals_std'
    }))

    # Fill NA
    df = df.fillna(0) # Or fill with mean? User used fillna(1.5) for goals/xg.
    # Let's use user's fillna logic if possible, or reasonable defaults.
    # User: .fillna(method='bfill').fillna(1.5)
    # I'll use 1.5 for xG/Goals as a neutral average.
    cols_to_fill = ['home_xg_last', 'home_xga_last', 'home_goals_last', 'away_xg_last', 'away_xga_last', 'away_goals_last']
    df[cols_to_fill] = df[cols_to_fill].replace(0, np.nan).fillna(1.5) # Assuming 0 means missing here due to shift

    return df

def preprocess_goals():
    df = load_data()

    # Parse scores
    df = df[df['score'].notna()]
    df[['home_score', 'away_score']] = df['score'].apply(lambda x: pd.Series(parse_score(x)))
    df = df[df['home_score'].notna()]

    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')

    # Total Goals
    df['total_goals'] = df['home_score'] + df['away_score']

    # Rolling Features
    df = add_rolling_features_pro(df)

    # Referee Stats
    # referee_avg_goals
    # Calculate cumulative average of goals per referee
    # We need to shift this too to avoid leakage

    # Group by referee and calculate expanding mean of total_goals
    # Shift 1
    def get_ref_stats(group):
        shifted = group.shift(1)
        return shifted['total_goals'].expanding().mean()

    if 'referee' in df.columns:
        df['referee_avg_goals'] = df.groupby('referee', group_keys=False).apply(get_ref_stats)
        # Fill missing ref stats with global average
        global_avg = df['total_goals'].mean()
        df['referee_avg_goals'] = df['referee_avg_goals'].fillna(global_avg)
    else:
        df['referee_avg_goals'] = df['total_goals'].mean()

    # Combined Features
    df['combined_xg'] = df['home_xg_last'] + df['away_xg_last']
    df['combined_xga'] = df['home_xga_last'] + df['away_xga_last']
    df['combined_clean_sheets_last5'] = df['home_clean_sheets_last5'] + df['away_clean_sheets_last5']

    # H2H Total Goals Last 5
    # (Home vs Away)
    def get_h2h_key(row):
        return tuple(sorted([row['home_team'], row['away_team']]))

    df['h2h_key'] = df.apply(get_h2h_key, axis=1)

    def get_h2h_stats(group):
        shifted = group.shift(1)
        return shifted['total_goals'].rolling(window=5, min_periods=1).mean()

    df['total_goals_h2h_last5'] = df.groupby('h2h_key', group_keys=False).apply(get_h2h_stats)
    df['total_goals_h2h_last5'] = df['total_goals_h2h_last5'].fillna(df['total_goals'].mean())

    # NEW: Match Volatility (sum of both teams' goal std)
    df['match_volatility'] = df['home_goals_std'].fillna(0) + df['away_goals_std'].fillna(0)

    # NEW: Efficiency (goals / xG) - how well teams convert chances
    df['home_efficiency'] = df['home_goals_last'] / df['home_xg_last'].clip(lower=0.1)
    df['away_efficiency'] = df['away_goals_last'] / df['away_xg_last'].clip(lower=0.1)

    # Is Home (always 1 for this dataset structure)
    df['is_home'] = 1

    # Standardize League Names
    league_map = {
        'FRA-Ligue 1': 'FRA_Ligue_1',
        'ESP-La Liga': 'ESP_La_Liga',
        'GER-Bundesliga': 'GER_Bundesliga',
        'ENG-Premier League': 'ENG_Premier_League',
        'ITA-Serie A': 'ITA_Serie_A'
    }
    if 'league' in df.columns:
        df['league'] = df['league'].replace(league_map)

    # Drop Duplicates
    before_dedup = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {before_dedup - len(df)} duplicate rows.")

    # Save
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path = os.path.join(base_dir, "data", "processed", "training_data_goals.csv")
    df.to_csv(output_path, index=False)
    print(f"Saved Total Goals training data to {output_path}")
    print("Columns:", df.columns.tolist())

if __name__ == "__main__":
    preprocess_goals()
