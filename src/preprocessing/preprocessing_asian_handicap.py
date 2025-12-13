"""
Preprocessing script for Asian Handicap prediction.
Target: Goal Difference (Home Goals - Away Goals)
Features: xG_Diff, Shot_Volume, Possession, Form metrics
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path


def load_data():
    """Load schedule and team stats from all league directories."""
    base_dir = Path(__file__).parent.parent / "data" / "raw"

    all_schedules = []
    all_shooting = []
    all_possession = []

    league_dirs = [d for d in base_dir.iterdir() if d.is_dir()]
    print(f"Found league directories: {[d.name for d in league_dirs]}")

    for league_dir in league_dirs:
        # Load schedule
        schedule_path = league_dir / "schedule.csv"
        if schedule_path.exists():
            df = pd.read_csv(schedule_path)
            df['league'] = league_dir.name
            all_schedules.append(df)
            print(f"Loaded schedule for {league_dir.name}: {len(df)} rows")

        # Load shooting stats (for shots data)
        shooting_path = league_dir / "team_shooting_stats.csv"
        if shooting_path.exists():
            shooting = pd.read_csv(shooting_path)
            shooting['league'] = league_dir.name
            all_shooting.append(shooting)
            print(f"Loaded shooting for {league_dir.name}: {len(shooting)} rows")

        # Load possession stats
        poss_path = league_dir / "team_possession_stats.csv"
        if poss_path.exists():
            poss = pd.read_csv(poss_path)
            poss['league'] = league_dir.name
            all_possession.append(poss)

    if not all_schedules:
        raise FileNotFoundError("No schedule data found")

    schedule = pd.concat(all_schedules, ignore_index=True)
    shooting = pd.concat(all_shooting, ignore_index=True) if all_shooting else None
    possession = pd.concat(all_possession, ignore_index=True) if all_possession else None

    print(f"Total schedule rows: {len(schedule)}")

    return schedule, shooting, possession


def parse_score(score_str):
    """Parse score string like '2-1' into (home_goals, away_goals)"""
    if pd.isna(score_str):
        return None, None
    score_str = str(score_str).replace('–', '-').replace('—', '-')
    try:
        h, a = score_str.split('-')
        return int(h.strip()), int(a.strip())
    except:
        return None, None


def preprocess_asian_handicap():
    """Preprocess data for Asian Handicap prediction."""

    schedule, shooting, possession = load_data()

    # Filter completed matches
    schedule = schedule[schedule['score'].notna()]

    # Parse scores
    schedule[['home_score', 'away_score']] = schedule['score'].apply(
        lambda x: pd.Series(parse_score(x))
    )
    schedule = schedule[schedule['home_score'].notna()]

    # Filter valid dates
    schedule = schedule[schedule['date'].str.match(r'^\d{4}-\d{2}-\d{2}$', na=False)]
    schedule['date'] = pd.to_datetime(schedule['date'])
    schedule = schedule.sort_values('date')

    # TARGET: Goal Difference (Home - Away)
    schedule['goal_difference'] = schedule['home_score'] - schedule['away_score']

    # Create team-match level data
    home_df = schedule[['date', 'home_team', 'away_team', 'home_score', 'away_score',
                         'home_xg', 'away_xg', 'league']].copy()
    home_df.columns = ['date', 'team', 'opponent', 'goals_for', 'goals_against',
                       'xg_for', 'xg_against', 'league']
    home_df['is_home'] = 1

    away_df = schedule[['date', 'away_team', 'home_team', 'away_score', 'home_score',
                         'away_xg', 'home_xg', 'league']].copy()
    away_df.columns = ['date', 'team', 'opponent', 'goals_for', 'goals_against',
                       'xg_for', 'xg_against', 'league']
    away_df['is_home'] = 0

    team_matches = pd.concat([home_df, away_df]).sort_values(['team', 'date'])

    # Calculate Rolling Stats
    def get_rolling_stats(group):
        # First calculate raw metrics that we need
        group['goal_diff_raw'] = group['goals_for'] - group['goals_against']
        group['xg_diff_raw'] = group['xg_for'] - group['xg_against']

        # Now shift for rolling calculations (exclude current match)
        shifted = group.shift(1)

        # xG metrics (Last 6)
        group['xg_last6'] = shifted['xg_for'].rolling(window=6, min_periods=1).mean()
        group['xga_last6'] = shifted['xg_against'].rolling(window=6, min_periods=1).mean()

        # Goals metrics (Last 5)
        group['goals_last5'] = shifted['goals_for'].rolling(window=5, min_periods=1).mean()
        group['goals_against_last5'] = shifted['goals_against'].rolling(window=5, min_periods=1).mean()

        # Goal Difference Trend (using the raw calc from shifted data)
        group['goal_diff_last5'] = shifted['goal_diff_raw'].rolling(window=5, min_periods=1).mean()

        # xG Difference (Key feature for handicap)
        group['xg_diff_last6'] = shifted['xg_diff_raw'].rolling(window=6, min_periods=1).mean()

        # Volatility (std of goals scored)
        group['goals_std'] = shifted['goals_for'].rolling(window=5, min_periods=2).std().fillna(0)

        # Form: Weighted recent results - average goal diff in last 3
        group['form_last3'] = shifted['goal_diff_raw'].rolling(window=3, min_periods=1).mean()

        return group

    team_matches = team_matches.groupby('team', group_keys=False).apply(get_rolling_stats)

    # Prepare Home Features
    home_cols = ['date', 'team', 'xg_last6', 'xga_last6', 'goals_last5',
                 'goals_against_last5', 'goal_diff_last5', 'xg_diff_last6',
                 'goals_std', 'form_last3', 'league']
    home_feats = team_matches[team_matches['is_home'] == 1][home_cols].copy()
    home_feats.columns = ['date', 'home_team', 'home_xg_last6', 'home_xga_last6',
                          'home_goals_last5', 'home_ga_last5', 'home_goal_diff_last5',
                          'home_xg_diff_last6', 'home_goals_std', 'home_form_last3', 'league']

    # Prepare Away Features
    away_cols = ['date', 'team', 'xg_last6', 'xga_last6', 'goals_last5',
                 'goals_against_last5', 'goal_diff_last5', 'xg_diff_last6',
                 'goals_std', 'form_last3']
    away_feats = team_matches[team_matches['is_home'] == 0][away_cols].copy()
    away_feats.columns = ['date', 'away_team', 'away_xg_last6', 'away_xga_last6',
                          'away_goals_last5', 'away_ga_last5', 'away_goal_diff_last5',
                          'away_xg_diff_last6', 'away_goals_std', 'away_form_last3']

    # Merge into schedule
    if 'league' in home_feats.columns and 'league' in schedule.columns:
        home_feats = home_feats.drop(columns=['league'])

    final_df = schedule.merge(home_feats, on=['date', 'home_team'], how='inner')
    final_df = final_df.merge(away_feats, on=['date', 'away_team'], how='inner')

    # Create DIFFERENCE Features (Home - Away perspective)
    final_df['xg_diff_rolling'] = final_df['home_xg_diff_last6'] - final_df['away_xg_diff_last6']
    final_df['goals_diff_rolling'] = final_df['home_goal_diff_last5'] - final_df['away_goal_diff_last5']
    final_df['form_diff'] = final_df['home_form_last3'] - final_df['away_form_last3']
    final_df['attack_diff'] = final_df['home_goals_last5'] - final_df['away_ga_last5']  # Home attack vs Away defense
    final_df['defense_diff'] = final_df['away_goals_last5'] - final_df['home_ga_last5']  # Away attack vs Home defense
    final_df['volatility_combined'] = final_df['home_goals_std'] + final_df['away_goals_std']

    # Home Advantage Feature
    final_df['is_home'] = 1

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

    # Drop duplicates
    before_dedup = len(final_df)
    final_df = final_df.drop_duplicates()
    print(f"Dropped {before_dedup - len(final_df)} duplicate rows.")

    # Save
    base_dir = Path(__file__).parent.parent
    output_path = base_dir / "data" / "processed" / "training_data_asian_handicap.csv"
    final_df.to_csv(output_path, index=False)
    print(f"Saved Asian Handicap training data to {output_path}")
    print(f"Total rows: {len(final_df)}")
    print(f"Target (goal_difference) distribution:")
    print(final_df['goal_difference'].describe())
    print(f"\nColumns: {final_df.columns.tolist()}")


if __name__ == "__main__":
    preprocess_asian_handicap()
