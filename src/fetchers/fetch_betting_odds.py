"""
Fetch betting odds data using soccerdata MatchHistory
and merge with training data for match outcome prediction.
"""

import pandas as pd
import numpy as np
import soccerdata as sd
import os
from pathlib import Path

# Leagues and their soccerdata codes
LEAGUE_MAPPING = {
    'ENG_Premier_League': 'ENG-Premier League',
    'ESP_La_Liga': 'ESP-La Liga',
    'GER_Bundesliga': 'GER-Bundesliga',
    'ITA_Serie_A': 'ITA-Serie A',
    'FRA_Ligue_1': 'FRA-Ligue 1'
}

# Season mapping for soccerdata format
SEASONS = ['2122', '2223', '2324', '2425']


def fetch_odds_data():
    """Fetch odds data for all leagues and seasons."""
    print("=" * 60)
    print("FETCHING BETTING ODDS DATA")
    print("=" * 60)

    all_odds = []

    for league_name, sd_league in LEAGUE_MAPPING.items():
        print(f"\nFetching {sd_league}...")

        for season in SEASONS:
            try:
                mh = sd.MatchHistory(leagues=sd_league, seasons=season)
                df = mh.read_games()

                # Reset index to get columns
                df = df.reset_index()

                # Select only the columns we need
                cols_to_keep = [
                    'date', 'home_team', 'away_team',
                    # Average market odds (most reliable)
                    'AvgH', 'AvgD', 'AvgA',
                    # Bet365 odds (backup)
                    'B365H', 'B365D', 'B365A',
                    # Max odds
                    'MaxH', 'MaxD', 'MaxA'
                ]

                # Keep only existing columns
                existing_cols = [c for c in cols_to_keep if c in df.columns]
                df = df[existing_cols].copy()

                # Add league info
                df['league'] = league_name
                df['season'] = season

                all_odds.append(df)
                print(f"  - {season}: {len(df)} matches")

            except Exception as e:
                print(f"  - {season}: Error - {e}")
                continue

    if not all_odds:
        print("No odds data fetched!")
        return None

    # Combine all data
    odds_df = pd.concat(all_odds, ignore_index=True)
    print(f"\nTotal matches with odds: {len(odds_df)}")

    return odds_df


def calculate_implied_probabilities(odds_df):
    """Convert odds to implied probabilities."""
    print("\nCalculating implied probabilities...")

    # Use average market odds (AvgH, AvgD, AvgA)
    # If not available, fall back to Bet365
    odds_df['home_odds'] = odds_df['AvgH'].fillna(odds_df.get('B365H', 2.5))
    odds_df['draw_odds'] = odds_df['AvgD'].fillna(odds_df.get('B365D', 3.5))
    odds_df['away_odds'] = odds_df['AvgA'].fillna(odds_df.get('B365A', 3.0))

    # Convert to implied probabilities (before removing margin)
    odds_df['home_implied'] = 1 / odds_df['home_odds']
    odds_df['draw_implied'] = 1 / odds_df['draw_odds']
    odds_df['away_implied'] = 1 / odds_df['away_odds']

    # Calculate overround (bookmaker margin)
    odds_df['overround'] = odds_df['home_implied'] + odds_df['draw_implied'] + odds_df['away_implied']

    # Normalize to true probabilities
    odds_df['home_prob'] = odds_df['home_implied'] / odds_df['overround']
    odds_df['draw_prob'] = odds_df['draw_implied'] / odds_df['overround']
    odds_df['away_prob'] = odds_df['away_implied'] / odds_df['overround']

    # Calculate derived features
    # 1. Favorite strength (how much favorite is favored)
    odds_df['favorite_prob'] = odds_df[['home_prob', 'draw_prob', 'away_prob']].max(axis=1)

    # 2. Home advantage implied by odds
    odds_df['odds_home_edge'] = odds_df['home_prob'] - odds_df['away_prob']

    return odds_df


def save_odds_data(odds_df, output_path):
    """Save the odds data."""
    # Select final columns
    final_cols = [
        'date', 'home_team', 'away_team', 'league',
        'home_prob', 'draw_prob', 'away_prob',
        'favorite_prob', 'odds_home_edge'
    ]

    output_df = odds_df[final_cols].copy()
    output_df.to_csv(output_path, index=False)
    print(f"\nSaved odds data to {output_path}")
    print(f"Columns: {output_df.columns.tolist()}")
    return output_df


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path = os.path.join(base_dir, "data", "processed", "betting_odds.csv")

    # Fetch odds
    odds_df = fetch_odds_data()

    if odds_df is not None:
        # Calculate implied probabilities
        odds_df = calculate_implied_probabilities(odds_df)

        # Save
        save_odds_data(odds_df, output_path)
