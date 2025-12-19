"""
Elo Rating Calculator for Football Matches
Implements World Football Elo formula with:
- Home advantage adjustment
- Goal margin multiplier
- Season reset (regression to mean)
"""

import pandas as pd
import numpy as np


def calculate_elo_ratings(df, k_factor=20, start_rating=1500, home_advantage=100):
    """
    Calculate Elo ratings for all teams in the dataset.

    Args:
        df: DataFrame with columns: Date, Home_Team, Away_Team, Result (H/D/A),
            Season (optional), Home_Goals, Away_Goals (optional)
        k_factor: Base K-factor for rating updates (default 20)
        start_rating: Initial Elo rating for all teams (default 1500)
        home_advantage: Points added to home team expected score (default 100)

    Returns:
        DataFrame with Home_Elo, Away_Elo, and Elo_Diff columns added
    """
    teams = set(df['Home_Team']).union(set(df['Away_Team']))
    elo_dict = {team: start_rating for team in teams}

    home_elo_vals = []
    away_elo_vals = []

    df = df.sort_values(by='Date').reset_index(drop=True)

    prev_season = None

    for index, row in df.iterrows():
        home = row['Home_Team']
        away = row['Away_Team']

        # Season Reset (Safe Implementation)
        # Check if column exists AND is not null
        if 'Season' in df.columns and pd.notna(row['Season']):
            curr_season = row['Season']
            if prev_season is not None and curr_season != prev_season:
                # Calculate mean only once per reset to save speed
                current_ratings = list(elo_dict.values())
                mean_elo = sum(current_ratings) / len(current_ratings)

                # Regress everyone 33% toward mean
                for team in elo_dict:
                    elo_dict[team] = (elo_dict[team] * 0.67) + (mean_elo * 0.33)
            prev_season = curr_season

        h_rating = elo_dict[home]
        a_rating = elo_dict[away]

        # Save PRE-MATCH ratings (These are your features)
        home_elo_vals.append(h_rating)
        away_elo_vals.append(a_rating)

        # Determine outcome
        if row['Result'] == 'H':
            actual_score = 1.0
        elif row['Result'] == 'D':
            actual_score = 0.5
        else:
            actual_score = 0.0

        # Home Advantage added to Denominator
        # Formula: 1 / (1 + 10^((Away - (Home + Adv)) / 400))
        expected_score = 1 / (1 + 10 ** ((a_rating - (h_rating + home_advantage)) / 400))

        # Goal Margin Multiplier (World Football Elo Formula)
        # 1 goal/Draw = 1.0
        # 2 goals = 1.5
        # 3+ goals = (11 + Diff) / 8
        goal_diff = abs(row.get('Home_Goals', 0) - row.get('Away_Goals', 0))

        if pd.isna(goal_diff) or goal_diff <= 1:
            margin_mult = 1.0  # Base case (Draw or Close Game)
        elif goal_diff == 2:
            margin_mult = 1.5  # Clear Win
        else:
            # For 3+ goals: (11 + Diff) / 8 is the standard WFE formula
            margin_mult = (11 + goal_diff) / 8

        # Cap multiplier to prevent extreme volatility (e.g., 7-0 blowout)
        margin_mult = min(margin_mult, 2.5)  # Cap at 2.5x K-Factor

        effective_k = k_factor * margin_mult

        # Update ratings
        new_h_rating = h_rating + effective_k * (actual_score - expected_score)
        new_a_rating = a_rating + effective_k * ((1 - actual_score) - (1 - expected_score))

        elo_dict[home] = new_h_rating
        elo_dict[away] = new_a_rating

    df['Home_Elo'] = home_elo_vals
    df['Away_Elo'] = away_elo_vals
    df['Elo_Diff'] = df['Home_Elo'] - df['Away_Elo']

    return df, elo_dict


def get_current_elo_ratings(elo_dict):
    """
    Get current Elo ratings as a DataFrame sorted by rating.
    """
    ratings_df = pd.DataFrame([
        {'Team': team, 'Elo': elo}
        for team, elo in elo_dict.items()
    ]).sort_values('Elo', ascending=False)

    return ratings_df


if __name__ == "__main__":
    # Test with sample data
    print("Elo Calculator ready. Import with: from preprocessing.elo_calculator import calculate_elo_ratings")
