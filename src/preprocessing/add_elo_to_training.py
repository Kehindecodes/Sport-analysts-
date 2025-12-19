"""
Preprocessing script to add Elo ratings to match outcome training data.
Reads schedule data from all leagues, calculates Elo, and merges into training data.
"""

import pandas as pd
import numpy as np
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from elo_calculator import calculate_elo_ratings, get_current_elo_ratings


def parse_score(score_str):
    """Parse score string like '4–2' or '4-2' into (home_goals, away_goals)"""
    if pd.isna(score_str) or score_str == '' or '–' not in str(score_str) and '-' not in str(score_str):
        return None, None

    # Handle both en-dash and hyphen
    score_str = str(score_str).replace('–', '-')
    parts = score_str.split('-')

    if len(parts) != 2:
        return None, None

    try:
        return int(parts[0].strip()), int(parts[1].strip())
    except ValueError:
        return None, None


def load_all_schedules():
    """Load schedule data from historical_schedules.csv (all leagues, all seasons)."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # First try historical schedules (comprehensive data)
    historical_path = os.path.join(base_dir, "data", "processed", "historical_schedules.csv")
    if os.path.exists(historical_path):
        print(f"  Loading from {historical_path}")
        combined = pd.read_csv(historical_path)
        print(f"  Loaded {len(combined)} historical matches")
        return combined

    # Fallback to individual schedule files
    print("  Historical schedules not found, loading from individual league files...")
    raw_dir = os.path.join(base_dir, "data", "raw")

    leagues = [
        "ENG_Premier_League",
        "ESP_La_Liga",
        "FRA_Ligue_1",
        "GER_Bundesliga",
        "ITA_Serie_A"
    ]

    all_matches = []

    for league in leagues:
        schedule_path = os.path.join(raw_dir, league, "schedule.csv")
        if os.path.exists(schedule_path):
            df = pd.read_csv(schedule_path)
            df['league'] = league
            all_matches.append(df)
            print(f"  Loaded {len(df)} matches from {league}")

    combined = pd.concat(all_matches, ignore_index=True)
    print(f"\nTotal matches loaded: {len(combined)}")

    return combined


def prepare_elo_data(df):
    """Prepare data for Elo calculation."""
    # Rename columns to match Elo calculator expectations
    df = df.rename(columns={
        'date': 'Date',
        'home_team': 'Home_Team',
        'away_team': 'Away_Team'
    })

    # Parse score into Home_Goals and Away_Goals
    scores = df['score'].apply(parse_score)
    df['Home_Goals'] = scores.apply(lambda x: x[0] if x else None)
    df['Away_Goals'] = scores.apply(lambda x: x[1] if x else None)

    # Determine Result (H/D/A)
    def get_result(row):
        if pd.isna(row['Home_Goals']) or pd.isna(row['Away_Goals']):
            return None
        if row['Home_Goals'] > row['Away_Goals']:
            return 'H'
        elif row['Home_Goals'] < row['Away_Goals']:
            return 'A'
        else:
            return 'D'

    df['Result'] = df.apply(get_result, axis=1)

    # Extract season from date (approximate: Aug-May = season year)
    df['Date'] = pd.to_datetime(df['Date'], format='mixed')
    df['Season'] = df['Date'].apply(lambda x: f"{x.year}-{x.year+1}" if x.month >= 8 else f"{x.year-1}-{x.year}")

    # Remove matches without results (future matches)
    df = df.dropna(subset=['Result', 'Home_Goals', 'Away_Goals'])

    print(f"Matches with results: {len(df)}")

    return df


def add_elo_to_training_data():
    """Main function to add Elo ratings to training data."""
    print("=" * 60)
    print("ADDING ELO RATINGS TO TRAINING DATA")
    print("=" * 60)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Load training data
    training_path = os.path.join(base_dir, "data", "processed", "training_data_match_outcome.csv")
    training_df = pd.read_csv(training_path)
    training_df['date'] = pd.to_datetime(training_df['date'])
    print(f"\nTraining data: {len(training_df)} rows")

    # Drop existing Elo columns if they exist (from previous runs)
    elo_cols_to_drop = ['Home_Elo', 'Away_Elo', 'Elo_Diff']
    existing_elo_cols = [c for c in elo_cols_to_drop if c in training_df.columns]
    if existing_elo_cols:
        print(f"  Dropping existing Elo columns: {existing_elo_cols}")
        training_df = training_df.drop(columns=existing_elo_cols)
def calculate_features(schedule_df):
    # Calculate Rest Days
    print("\nCalculating Rest Days...")
    # Ensure sorted by date
    schedule_df = schedule_df.sort_values('Date')

    # Dictionary to store last match date for each team
    last_match_date = {}

    home_rest = []
    away_rest = []

    for index, row in schedule_df.iterrows():
        match_date = row['Date']
        home = row['Home_Team']
        away = row['Away_Team']

        # Calculate Home Rest
        if home in last_match_date:
            delta = (match_date - last_match_date[home]).days
            h_rest = min(delta, 21) # Cap at 21 days (fresh)
        else:
            h_rest = 7 # Default to 7 days for first match

        # Calculate Away Rest
        if away in last_match_date:
            delta = (match_date - last_match_date[away]).days
            a_rest = min(delta, 21)
        else:
            a_rest = 7

        home_rest.append(h_rest)
        away_rest.append(a_rest)

        # Update last match dates
        last_match_date[home] = match_date
        last_match_date[away] = match_date

    schedule_df['Home_Rest'] = home_rest
    schedule_df['Away_Rest'] = away_rest
    schedule_df['Rest_Diff'] = schedule_df['Home_Rest'] - schedule_df['Away_Rest']

    # Calculate Rolling PPG (Last 5 Games)
    print("\nCalculating Points Per Game (L5)...")

    # Create a team-centric view
    # We need to know the result for every team in every match
    team_results = []

    for idx, row in schedule_df.iterrows():
        # Home Result
        h_points = 3 if row['Result'] == 'H' else (1 if row['Result'] == 'D' else 0)
        team_results.append({
            'Date': row['Date'],
            'Team': row['Home_Team'],
            'Points': h_points
        })

        # Away Result
        a_points = 3 if row['Result'] == 'A' else (1 if row['Result'] == 'D' else 0)
        team_results.append({
            'Date': row['Date'],
            'Team': row['Away_Team'],
            'Points': a_points
        })

    results_df = pd.DataFrame(team_results).sort_values(['Team', 'Date'])

    # Calculate rolling PPG
    results_df['Points_L5'] = results_df.groupby('Team')['Points'].transform(
        lambda x: x.shift(1).rolling(window=5, min_periods=1).mean()
    )

    # Map back to schedule
    # Create lookup dict: (Team, Date) -> PPG_L5
    # Note: Shift(1) ensures we strictly use PAST games, not current game

    ppg_lookup = dict(zip(zip(results_df['Team'], results_df['Date']), results_df['Points_L5']))

    # Add to schedule_df
    schedule_df['Home_PPG_L5'] = schedule_df.apply(lambda r: ppg_lookup.get((r['Home_Team'], r['Date']), 0), axis=1)
    schedule_df['Away_PPG_L5'] = schedule_df.apply(lambda r: ppg_lookup.get((r['Away_Team'], r['Date']), 0), axis=1)

    # Fill NaN with median or 1.0 (neutral form) for first few games
    schedule_df['Home_PPG_L5'] = schedule_df['Home_PPG_L5'].fillna(1.3)
    schedule_df['Away_PPG_L5'] = schedule_df['Away_PPG_L5'].fillna(1.3)

    schedule_df['Points_Per_Game_L5_Diff'] = schedule_df['Home_PPG_L5'] - schedule_df['Away_PPG_L5']

    # Calculate Elo ratings
    print("\nCalculating Elo ratings...")
    schedule_df, elo_dict = calculate_elo_ratings(
        schedule_df,
        k_factor=20,
        start_rating=1500,
        home_advantage=100
    )

    # Show top teams by current Elo
    print("\nTop 10 Teams by Current Elo:")
    top_teams = get_current_elo_ratings(elo_dict)
    print(top_teams.head(10).to_string(index=False))

    return schedule_df, elo_dict, top_teams


def add_elo_to_training_data():
    """Main function to add Elo ratings and Rest Days to training data."""
    print("=" * 60)
    print("ADDING ELO & REST DAYS TO TRAINING DATA")
    print("=" * 60)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Load training data
    training_path = os.path.join(base_dir, "data", "processed", "training_data_match_outcome.csv")
    training_df = pd.read_csv(training_path)
    training_df['date'] = pd.to_datetime(training_df['date'])
    print(f"\nTraining data: {len(training_df)} rows")

    # Drop existing calculated columns if they exist
    cols_to_drop = ['Home_Elo', 'Away_Elo', 'Elo_Diff', 'Home_Rest', 'Away_Rest', 'Rest_Diff', 'Points_Per_Game_L5_Diff']
    existing_cols = [c for c in cols_to_drop if c in training_df.columns]
    if existing_cols:
        print(f"  Dropping existing columns: {existing_cols}")
        training_df = training_df.drop(columns=existing_cols)

    # Load and prepare schedule data
    print("\nLoading schedule data...")
    schedule_df = load_all_schedules()
    schedule_df = prepare_elo_data(schedule_df)

    # Calculate Features (Elo + Rest + PPG)
    schedule_df, elo_dict, top_teams = calculate_features(schedule_df)

    # Merge into training data
    # Create lookup by (date, home_team, away_team)
    schedule_df['merge_key'] = schedule_df['Date'].dt.strftime('%Y-%m-%d') + '_' + schedule_df['Home_Team'] + '_' + schedule_df['Away_Team']
    training_df['merge_key'] = training_df['date'].dt.strftime('%Y-%m-%d') + '_' + training_df['home_team'] + '_' + training_df['away_team']

    feature_lookup = schedule_df[['merge_key', 'Home_Elo', 'Away_Elo', 'Elo_Diff', 'Rest_Diff', 'Points_Per_Game_L5_Diff', 'Result']].drop_duplicates(subset='merge_key')

    # Merge
    merged_df = training_df.merge(feature_lookup, on='merge_key', how='left')

    # OVERWRITE TARGET from Schedule Result (Fixes corrupted labels)
    # Map 'H'->0, 'D'->1, 'A'->2
    print("\nFixing Target labels from schedule data...")
    result_map = {'H': 0, 'D': 1, 'A': 2}

    # Determine Result column name
    result_col = 'Result_y' if 'Result_y' in merged_df.columns else 'Result'

    # Only fix if we have a result from schedule
    if result_col in merged_df.columns:
        mask = merged_df[result_col].notna()
        merged_df.loc[mask, 'Target'] = merged_df.loc[mask, result_col].map(result_map)

        # Drop temp Result column if it's not the original one
        merged_df = merged_df.drop(columns=[result_col])
    else:
        print("WARNING: Result column not found after merge. Targets not updated.")

    elo_matched = merged_df['Elo_Diff'].notna().sum()
    print(f"\nMatched {elo_matched}/{len(merged_df)} training rows ({elo_matched/len(merged_df)*100:.1f}%)")

    # Fill missing values
    merged_df['Home_Elo'] = merged_df['Home_Elo'].fillna(1500)
    merged_df['Away_Elo'] = merged_df['Away_Elo'].fillna(1500)
    merged_df['Elo_Diff'] = merged_df['Elo_Diff'].fillna(0)
    merged_df['Rest_Diff'] = merged_df['Rest_Diff'].fillna(0)
    merged_df['Points_Per_Game_L5_Diff'] = merged_df['Points_Per_Game_L5_Diff'].fillna(0)

    # Drop merge key
    merged_df = merged_df.drop(columns=['merge_key'])

    # Save updated training data
    output_path = os.path.join(base_dir, "data", "processed", "training_data_match_outcome.csv")
    merged_df.to_csv(output_path, index=False)
    print(f"\nSaved updated training data to {output_path}")

    # Also save current Elo ratings for inference
    elo_path = os.path.join(base_dir, "data", "processed", "current_elo_ratings.csv")
    top_teams.to_csv(elo_path, index=False)
    print(f"Saved current Elo ratings to {elo_path}")

    return merged_df


if __name__ == "__main__":
    add_elo_to_training_data()
