import pandas as pd
import numpy as np
import os

def load_data():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_data_dir = os.path.join(base_dir, "data", "raw")

    schedule_path = os.path.join(raw_data_dir, "schedule.csv")
    shooting_path = os.path.join(raw_data_dir, "team_shooting_stats.csv")
    passing_types_path = os.path.join(raw_data_dir, "team_passing_types_stats.csv")
    poss_path = os.path.join(raw_data_dir, "team_possession_stats.csv")

    schedule = pd.read_csv(schedule_path)

    if os.path.exists(shooting_path):
        shooting = pd.read_csv(shooting_path, low_memory=False)
        # Clean Shooting
        # Unnamed: 2 -> team, Standard.4 -> SoT
        if 'Standard.4' in shooting.columns:
            shooting = shooting.rename(columns={'Unnamed: 2': 'team', 'Standard.4': 'SoT'})
        # Filter garbage rows
        if 'team' in shooting.columns:
            shooting = shooting[shooting['team'] != 'team']
            shooting = shooting.dropna(subset=['team'])
    else:
        shooting = pd.DataFrame()

    if os.path.exists(passing_types_path):
        passing_types = pd.read_csv(passing_types_path, low_memory=False)
        # Clean Passing Types
        rename_map = {'Unnamed: 2': 'team'}
        if 'Pass Types.5' in passing_types.columns: rename_map['Pass Types.5'] = 'Crs'
        if 'Pass Types.7' in passing_types.columns: rename_map['Pass Types.7'] = 'CK'

        passing_types = passing_types.rename(columns=rename_map)

        # Filter garbage rows
        if 'team' in passing_types.columns:
            passing_types = passing_types[passing_types['team'] != 'team']
            passing_types = passing_types.dropna(subset=['team'])
    else:
        passing_types = pd.DataFrame()

    if os.path.exists(poss_path):
        poss = pd.read_csv(poss_path, low_memory=False)
        # Clean Possession
        # Unnamed: 2 -> team, Possession -> Poss
        if 'Possession' in poss.columns:
            poss = poss.rename(columns={'Unnamed: 2': 'team', 'Possession': 'Poss'})
        elif 'Unnamed: 2' in poss.columns:
             poss = poss.rename(columns={'Unnamed: 2': 'team'})
             # Find Poss column?
             # Usually Poss is the first column under Possession group?
             # If headers are messed up, maybe it's Unnamed: X?
             pass

        # Filter garbage rows
        if 'team' in poss.columns:
            poss = poss[poss['team'] != 'team']
            poss = poss.dropna(subset=['team'])
    else:
        poss = pd.DataFrame()

    return schedule, shooting, passing_types, poss

def preprocess_corners():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    schedule, shooting, passing_types, poss = load_data()

    if shooting.empty or passing_types.empty:
        print("Warning: Shooting or Passing Types data missing. Cannot proceed with full feature engineering.")
        # We might proceed with partial data if available, but for now let's return
        # Actually, let's try to run with what we have or wait.
        # But for dev, we might not have data yet.
        return

    # Clean Schedule
    schedule = schedule[schedule['score'].notna()]
    schedule['date'] = pd.to_datetime(schedule['date'], errors='coerce')
    schedule = schedule.dropna(subset=['date'])

    # Parse Score
    # Score is like "1–1" or "2-0"
    if 'home_score' not in schedule.columns or 'away_score' not in schedule.columns:
        schedule[['home_score', 'away_score']] = schedule['score'].str.split('–', expand=True)
        # Handle cases with regular hyphen if en-dash not found
        mask = schedule['home_score'].isna() | (schedule['home_score'] == schedule['score'])
        if mask.any():
             schedule.loc[mask, ['home_score', 'away_score']] = schedule.loc[mask, 'score'].str.split('-', expand=True)

        schedule['home_score'] = pd.to_numeric(schedule['home_score'], errors='coerce')
        schedule['away_score'] = pd.to_numeric(schedule['away_score'], errors='coerce')

    schedule = schedule.dropna(subset=['home_score', 'away_score'])
    schedule = schedule.sort_values('date')

    # Prepare Team-Match Level Data
    # We need to merge stats into team-matches

    # 1. Standardize Team Names (Optional, but soccerdata usually consistent)

    # 2. Merge Stats
    # We need to merge shooting (SoT) and passing_types (CK, Crs) onto schedule teams
    # soccerdata stats usually have 'team', 'date', 'opponent' or similar.
    # Let's assume 'team' and 'date' are keys.

    # Helper to merge
    def merge_stats(base_df, stats_df, suffix):
        if stats_df.empty: return base_df
        # Ensure date is datetime
        if 'date' in stats_df.columns:
            stats_df['date'] = pd.to_datetime(stats_df['date'])

        # Merge
        # We merge on team and date
        merged = base_df.merge(stats_df, on=['date', 'team'], how='left', suffixes=('', suffix))
        return merged

    # Create home/away dfs from schedule
    cols = ['date', 'home_team', 'away_team', 'home_score', 'away_score', 'home_xg', 'away_xg', 'league']
    home_df = schedule[cols].copy()
    home_df.columns = ['date', 'team', 'opponent', 'goals_for', 'goals_against', 'xg_for', 'xg_against', 'league']
    home_df['is_home'] = 1

    away_df = schedule[cols].copy()
    away_df = away_df.rename(columns={'home_team': 'opponent', 'away_team': 'team', 'home_score': 'goals_against', 'away_score': 'goals_for', 'home_xg': 'xg_against', 'away_xg': 'xg_for'})
    # Fix columns order
    away_df = away_df[['date', 'team', 'opponent', 'goals_for', 'goals_against', 'xg_for', 'xg_against', 'league']]
    away_df['is_home'] = 0

    team_matches = pd.concat([home_df, away_df]).sort_values(['team', 'date'])

    # Merge Shooting (SoT)
    # shooting cols: 'SoT'
    if 'SoT' in shooting.columns:
        team_matches = merge_stats(team_matches, shooting[['date', 'team', 'SoT']], '_shoot')
    else:
        team_matches['SoT'] = 0 # Default

    # Merge Passing Types (CK, Crs)
    # passing_types cols: 'CK', 'Crs'
    # Note: 'Crs' might be in passing or passing_types. Check both or assume passing_types.
    # soccerdata passing_types has 'CK'. 'Crs' is usually in 'passing'.
    # But user said "passing_types (contains Crs)". Let's check.
    # If not, we use passing.

    pt_cols = ['date', 'team']
    if 'CK' in passing_types.columns: pt_cols.append('CK')
    if 'Crs' in passing_types.columns: pt_cols.append('Crs')

    team_matches = merge_stats(team_matches, passing_types[pt_cols], '_pt')

    # Merge Possession (Poss)
    if 'Poss' in poss.columns:
        team_matches = merge_stats(team_matches, poss[['date', 'team', 'Poss']], '_poss')
    else:
        team_matches['Poss'] = 50 # Default

    # Fill NaNs
    team_matches = team_matches.fillna(0)

    # Rename for clarity
    team_matches = team_matches.rename(columns={'CK': 'corners', 'SoT': 'shots_on_target', 'Crs': 'crosses', 'Poss': 'possession'})

    # Convert to numeric
    cols_to_numeric = ['corners', 'shots_on_target', 'crosses', 'possession', 'goals_for']
    for col in cols_to_numeric:
        if col in team_matches.columns:
            team_matches[col] = pd.to_numeric(team_matches[col], errors='coerce').fillna(0)

    # Feature Engineering
    # Rolling Stats (Last 5)

    def get_rolling_stats(group):
        shifted = group.shift(1)

        # Corners Won (Last 5)
        group['team_corners_last5'] = shifted['corners'].rolling(window=5, min_periods=1).mean()

        # Shots on Target (Last 5)
        group['team_shots_on_target_last5'] = shifted['shots_on_target'].rolling(window=5, min_periods=1).mean()

        # Crosses (Last 5)
        group['team_crosses_last5'] = shifted['crosses'].rolling(window=5, min_periods=1).mean()

        # Possession (Last 5)
        group['team_possession_last5'] = shifted['possession'].rolling(window=5, min_periods=1).mean()

        # Goals Scored (Last 5) - Implied total goals proxy?
        group['team_goals_last5'] = shifted['goals_for'].rolling(window=5, min_periods=1).mean()

        return group

    team_matches = team_matches.groupby('team', group_keys=False).apply(get_rolling_stats)

    # Opponent Stats (Corners Conceded)
    # We need to know how many corners the opponent conceded in their last matches.
    # Corners Conceded = Opponent's Corners Won in that match.
    # So we need to join self with opponent's stats.

    # Let's create a match-level dataset again
    # We want: Home Team Features vs Away Team Features

    # Prepare Home Features
    home_feats = team_matches[team_matches['is_home'] == 1].copy()
    # Rename
    home_feats = home_feats.rename(columns={
        'team_corners_last5': 'home_corners_last5',
        'team_shots_on_target_last5': 'home_sot_last5',
        'team_crosses_last5': 'home_crosses_last5',
        'team_possession_last5': 'home_poss_last5',
        'team_goals_last5': 'home_goals_last5',
        'corners': 'home_corners_actual' # Target
    })

    # Prepare Away Features
    away_feats = team_matches[team_matches['is_home'] == 0].copy()
    away_feats = away_feats.rename(columns={
        'team_corners_last5': 'away_corners_last5',
        'team_shots_on_target_last5': 'away_sot_last5',
        'team_crosses_last5': 'away_crosses_last5',
        'team_possession_last5': 'away_poss_last5',
        'team_goals_last5': 'away_goals_last5',
        'corners': 'away_corners_actual'
    })

    # Merge back
    # We merge on date, home_team (from home_feats) and away_team (from away_feats)
    # Actually, simply merge on [date, team, opponent] logic?
    # Easier: Merge home_feats and away_feats on [date, game_id] if we had game_id.
    # Or [date, home_team] and [date, away_team].

    # Let's use schedule as base
    final_df = schedule[['date', 'home_team', 'away_team', 'league']].copy()

    final_df = final_df.merge(home_feats[['date', 'team', 'home_corners_last5', 'home_sot_last5', 'home_crosses_last5', 'home_poss_last5', 'home_goals_last5', 'home_corners_actual']],
                              left_on=['date', 'home_team'], right_on=['date', 'team'], how='inner')

    final_df = final_df.merge(away_feats[['date', 'team', 'away_corners_last5', 'away_sot_last5', 'away_crosses_last5', 'away_poss_last5', 'away_goals_last5', 'away_corners_actual']],
                              left_on=['date', 'away_team'], right_on=['date', 'team'], how='inner')

    # Calculate "Opponent Corners Conceded"
    # For Home Team: Opponent is Away Team. Opponent Corners Conceded = Away Team's Corners Conceded Avg?
    # No, "opp_corners_conceded" usually means how many corners the opponent *allows*.
    # So for Home Team, we need Away Team's "Corners Conceded Last 5".
    # We haven't calculated "Corners Conceded" per team yet.

    # Let's go back to team_matches and calculate "corners_conceded"
    # Corners Conceded = Opponent's Corners.
    # We need to look up the opponent's corners in the same match.
    # This requires a self-join on match.

    # Let's do it in the final_df, it's easier.
    # Home Team's Opponent is Away Team.
    # Away Team's Corners Conceded = Home Team's Corners (in that match).
    # We want the rolling average of this.

    # Okay, let's calculate "Corners Conceded" in team_matches first.
    # We need to join team_matches with itself on [date, opponent] = [date, team]?
    # Yes.

    opp_stats = team_matches[['date', 'team', 'corners']].rename(columns={'team': 'opponent', 'corners': 'corners_conceded'})
    team_matches = team_matches.merge(opp_stats, on=['date', 'opponent'], how='left')

    # Now calculate rolling corners conceded
    def get_rolling_conceded(group):
        shifted = group.shift(1)
        group['team_corners_conceded_last5'] = shifted['corners_conceded'].rolling(window=5, min_periods=1).mean()
        return group

    team_matches = team_matches.groupby('team', group_keys=False).apply(get_rolling_conceded)

    # Now re-merge features
    # Update home_feats/away_feats with new column
    home_feats = team_matches[team_matches['is_home'] == 1].copy()
    away_feats = team_matches[team_matches['is_home'] == 0].copy()

    # Select cols
    h_cols = ['date', 'team', 'team_corners_last5', 'team_shots_on_target_last5', 'team_crosses_last5', 'team_possession_last5', 'team_goals_last5', 'team_corners_conceded_last5', 'corners']
    a_cols = ['date', 'team', 'team_corners_last5', 'team_shots_on_target_last5', 'team_crosses_last5', 'team_possession_last5', 'team_goals_last5', 'team_corners_conceded_last5', 'corners']

    final_df = schedule[['date', 'home_team', 'away_team', 'league']].copy()

    # Merge Home
    final_df = final_df.merge(home_feats[h_cols], left_on=['date', 'home_team'], right_on=['date', 'team'], how='inner')
    final_df = final_df.rename(columns={
        'team_corners_last5': 'home_corners_last5',
        'team_shots_on_target_last5': 'home_sot_last5',
        'team_crosses_last5': 'home_crosses_last5',
        'team_possession_last5': 'home_poss_last5',
        'team_goals_last5': 'home_goals_last5',
        'team_corners_conceded_last5': 'home_corners_conceded_last5',
        'corners': 'home_corners_actual'
    })

    # Merge Away
    final_df = final_df.merge(away_feats[a_cols], left_on=['date', 'away_team'], right_on=['date', 'team'], how='inner', suffixes=('_home', '_away'))
    final_df = final_df.rename(columns={
        'team_corners_last5': 'away_corners_last5',
        'team_shots_on_target_last5': 'away_sot_last5',
        'team_crosses_last5': 'away_crosses_last5',
        'team_possession_last5': 'away_poss_last5',
        'team_goals_last5': 'away_goals_last5',
        'team_corners_conceded_last5': 'away_corners_conceded_last5',
        'corners': 'away_corners_actual'
    })

    # Derived Features for Model
    # We want to predict "team_corners".
    # We can train two models (one for Home, one for Away) or one model with "is_home" feature.
    # Let's stack them to double training data.

    # Stack Home Perspective
    home_rows = final_df.copy()
    home_rows['team'] = home_rows['home_team']
    home_rows['opponent'] = home_rows['away_team']
    home_rows['is_home'] = 1
    home_rows['team_corners'] = home_rows['home_corners_actual']
    home_rows['team_corners_last5'] = home_rows['home_corners_last5']

    # Features mapping
    home_rows['opp_corners_conceded'] = home_rows['away_corners_conceded_last5'] # Opponent's conceded avg? No, "opp_corners_conceded" feature usually means "Opponent's Avg Corners Conceded".

    home_rows['team_shots_on_target'] = home_rows['home_sot_last5']
    home_rows['implied_total_goals'] = (home_rows['home_goals_last5'] + home_rows['away_goals_last5']) / 2 # Simple proxy
    home_rows['goal_supremacy'] = home_rows['home_goals_last5'] - home_rows['away_goals_last5']
    home_rows['team_possession'] = home_rows['home_poss_last5']
    home_rows['team_crosses'] = home_rows['home_crosses_last5']

    # Stack Away Perspective
    away_rows = final_df.copy()
    away_rows['team'] = away_rows['away_team']
    away_rows['opponent'] = away_rows['home_team']
    away_rows['is_home'] = 0
    away_rows['team_corners'] = away_rows['away_corners_actual']
    away_rows['team_corners_last5'] = away_rows['away_corners_last5']

    away_rows['opp_corners_conceded'] = away_rows['home_corners_conceded_last5']
    away_rows['team_shots_on_target'] = away_rows['away_sot_last5']
    away_rows['implied_total_goals'] = (away_rows['away_goals_last5'] + away_rows['home_goals_last5']) / 2
    away_rows['goal_supremacy'] = away_rows['away_goals_last5'] - away_rows['home_goals_last5']
    away_rows['team_possession'] = away_rows['away_poss_last5']
    away_rows['team_crosses'] = away_rows['away_crosses_last5']

    training_data = pd.concat([home_rows, away_rows])

    # Referee Avg Corners
    # Calculate global avg or per-referee avg
    # We have 'referee' column in schedule?
    # If not, use global avg.
    # schedule usually has 'referee'.
    # Let's calculate referee avg from the data itself.
    if 'referee' in training_data.columns:
        ref_stats = training_data.groupby('referee')['team_corners'].mean().reset_index().rename(columns={'team_corners': 'referee_avg_corners'})
        training_data = training_data.merge(ref_stats, on='referee', how='left')
        training_data['referee_avg_corners'] = training_data['referee_avg_corners'].fillna(training_data['team_corners'].mean())
    else:
        training_data['referee_avg_corners'] = training_data['team_corners'].mean()

    # League Avg Corners
    league_stats = training_data.groupby('league')['team_corners'].mean().reset_index().rename(columns={'team_corners': 'league_avg_corners'})
    training_data = training_data.merge(league_stats, on='league', how='left')

    # Drop NAs
    training_data = training_data.dropna(subset=['team_corners_last5']) # Ensure we have history

    # Standardize League Names
    league_map = {
        'FRA-Ligue 1': 'FRA_Ligue_1',
        'ESP-La Liga': 'ESP_La_Liga',
        'GER-Bundesliga': 'GER_Bundesliga',
        'ENG-Premier League': 'ENG_Premier_League',
        'ITA-Serie A': 'ITA_Serie_A'
    }
    training_data['league'] = training_data['league'].replace(league_map)

    # Drop Duplicates
    before_dedup = len(training_data)
    training_data = training_data.drop_duplicates()
    print(f"Dropped {before_dedup - len(training_data)} duplicate rows.")

    # Save
    output_path = os.path.join(base_dir, "data", "processed", "training_data_corners.csv")
    training_data.to_csv(output_path, index=False)
    print(f"Saved Corners training data to {output_path}")
    print("Columns:", training_data.columns.tolist())

if __name__ == "__main__":
    preprocess_corners()
