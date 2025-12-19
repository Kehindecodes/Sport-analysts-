"""
Asian Handicap Preprocessing - With Poisson Expected Margin
Uses historical_schedules.csv (8K+ matches) with advanced features.
Target: Goal Difference (Home - Away)
"""

import pandas as pd
import numpy as np
import os

def load_data():
    """Load schedule and Elo ratings."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processed_dir = os.path.join(base_dir, "data", "processed")

    # Load historical schedules
    historical_path = os.path.join(processed_dir, "historical_schedules.csv")
    if os.path.exists(historical_path):
        print(f"Loading from {historical_path}...")
        schedule = pd.read_csv(historical_path)
        if 'Home_Team' in schedule.columns:
            schedule = schedule.rename(columns={'Home_Team': 'home_team', 'Away_Team': 'away_team'})
        print(f"Loaded {len(schedule)} historical matches")
    else:
        raise FileNotFoundError(f"Historical schedules not found at {historical_path}")

    # Load Elo ratings
    elo_path = os.path.join(processed_dir, "current_elo_ratings.csv")
    elo_df = pd.DataFrame()
    if os.path.exists(elo_path):
        elo_df = pd.read_csv(elo_path)
        print(f"Loaded {len(elo_df)} Elo ratings")

    return schedule, elo_df


def calculate_poisson_margin(df):
    """
    Calculate Poisson-based expected margin using attack/defense ratings.
    Expected Margin = Exp_Home_Goals - Exp_Away_Goals
    """
    print("\nCalculating Poisson Expected Margin...")

    df = df.copy()

    # 1. Calculate League Averages per season
    df['season_league'] = df['league'].astype(str) + '_' + df['season'].astype(str)

    league_stats = df.groupby('season_league').agg({
        'home_score': 'mean',
        'away_score': 'mean'
    }).rename(columns={'home_score': 'League_Avg_Home_Goals', 'away_score': 'League_Avg_Away_Goals'})

    df = df.merge(league_stats, on='season_league', how='left')

    # Fill with overall average if missing
    df['League_Avg_Home_Goals'] = df['League_Avg_Home_Goals'].fillna(df['home_score'].mean())
    df['League_Avg_Away_Goals'] = df['League_Avg_Away_Goals'].fillna(df['away_score'].mean())

    # League average margin (home advantage baseline)
    df['league_avg_margin'] = df['League_Avg_Home_Goals'] - df['League_Avg_Away_Goals']

    # 2. Calculate Team Strengths (Season-to-Date Expanding Window)
    df = df.sort_values('date')

    # Home team's home form
    home_stats = df.groupby(['season_league', 'home_team']).apply(
        lambda x: x[['home_score', 'away_score']].expanding().mean().shift(1),
        include_groups=False
    ).reset_index(level=[0,1], drop=True)
    df['Home_Avg_GF_Home'] = home_stats['home_score']
    df['Home_Avg_GA_Home'] = home_stats['away_score']

    # Away team's away form
    away_stats = df.groupby(['season_league', 'away_team']).apply(
        lambda x: x[['away_score', 'home_score']].expanding().mean().shift(1),
        include_groups=False
    ).reset_index(level=[0,1], drop=True)
    df['Away_Avg_GF_Away'] = away_stats['away_score']
    df['Away_Avg_GA_Away'] = away_stats['home_score']

    # Fill NaNs with league average
    df['Home_Avg_GF_Home'] = df['Home_Avg_GF_Home'].fillna(df['League_Avg_Home_Goals'])
    df['Home_Avg_GA_Home'] = df['Home_Avg_GA_Home'].fillna(df['League_Avg_Away_Goals'])
    df['Away_Avg_GF_Away'] = df['Away_Avg_GF_Away'].fillna(df['League_Avg_Away_Goals'])
    df['Away_Avg_GA_Away'] = df['Away_Avg_GA_Away'].fillna(df['League_Avg_Home_Goals'])

    # 3. Calculate Attack & Defense Ratings
    df['Home_Att_Strength'] = np.where(
        df['League_Avg_Home_Goals'] > 0,
        df['Home_Avg_GF_Home'] / df['League_Avg_Home_Goals'],
        1.0
    )
    df['Away_Def_Strength'] = np.where(
        df['League_Avg_Home_Goals'] > 0,
        df['Away_Avg_GA_Away'] / df['League_Avg_Home_Goals'],
        1.0
    )
    df['Away_Att_Strength'] = np.where(
        df['League_Avg_Away_Goals'] > 0,
        df['Away_Avg_GF_Away'] / df['League_Avg_Away_Goals'],
        1.0
    )
    df['Home_Def_Strength'] = np.where(
        df['League_Avg_Away_Goals'] > 0,
        df['Home_Avg_GA_Home'] / df['League_Avg_Away_Goals'],
        1.0
    )

    # 4. Calculate Poisson Expected Goals
    df['Exp_Home_Goals'] = df['League_Avg_Home_Goals'] * df['Home_Att_Strength'] * df['Away_Def_Strength']
    df['Exp_Away_Goals'] = df['League_Avg_Away_Goals'] * df['Away_Att_Strength'] * df['Home_Def_Strength']

    # Clip extreme values
    df['Exp_Home_Goals'] = df['Exp_Home_Goals'].clip(0.3, 4.0)
    df['Exp_Away_Goals'] = df['Exp_Away_Goals'].clip(0.3, 4.0)

    # 5. POISSON EXPECTED MARGIN (Home - Away)
    df['poisson_margin'] = df['Exp_Home_Goals'] - df['Exp_Away_Goals']

    print(f"  Poisson Margin: mean={df['poisson_margin'].mean():.3f}, std={df['poisson_margin'].std():.3f}")

    return df


def preprocess_asian_handicap():
    schedule, elo_df = load_data()

    # Clean Schedule
    schedule = schedule[schedule['score'].notna()]

    def parse_score(score_str):
        if pd.isna(score_str): return None, None
        score_str = str(score_str).replace('–', '-').replace('—', '-')
        try:
            h, a = score_str.split('-')
            return int(h), int(a)
        except:
            return None, None

    schedule[['home_score', 'away_score']] = schedule['score'].apply(lambda x: pd.Series(parse_score(x)))
    schedule = schedule[schedule['home_score'].notna()]
    schedule['date'] = pd.to_datetime(schedule['date'], format='mixed', errors='coerce')
    schedule = schedule[schedule['date'].notna()]
    schedule = schedule.sort_values('date')

    # Target: Goal Difference (Home - Away)
    schedule['goal_difference'] = schedule['home_score'] - schedule['away_score']

    print(f"Total completed matches: {len(schedule)}")
    print(f"Avg Goal Difference: {schedule['goal_difference'].mean():.2f}")

    # === POISSON EXPECTED MARGIN ===
    schedule = calculate_poisson_margin(schedule)

    # === TEAM-LEVEL ROLLING STATS ===
    home_df = schedule[['date', 'home_team', 'away_team', 'home_score', 'away_score',
                        'home_xg', 'away_xg', 'goal_difference', 'league']].copy()
    home_df.columns = ['date', 'team', 'opponent', 'goals_for', 'goals_against',
                       'xg_for', 'xg_against', 'goal_diff', 'league']
    home_df['is_home'] = 1

    away_df = schedule[['date', 'away_team', 'home_team', 'away_score', 'home_score',
                        'away_xg', 'home_xg', 'goal_difference', 'league']].copy()
    away_df.columns = ['date', 'team', 'opponent', 'goals_for', 'goals_against',
                       'xg_for', 'xg_against', 'goal_diff', 'league']
    away_df['goal_diff'] = -away_df['goal_diff']  # Flip for away team perspective
    away_df['is_home'] = 0

    team_matches = pd.concat([home_df, away_df]).sort_values(['team', 'date'])

    # Rolling Stats
    def get_rolling_stats(group):
        shifted = group.shift(1)
        # xG stats
        group['xg_last5'] = shifted['xg_for'].rolling(window=5, min_periods=1).mean()
        group['xga_last5'] = shifted['xg_against'].rolling(window=5, min_periods=1).mean()
        group['xg_diff_last5'] = group['xg_last5'] - group['xga_last5']
        # Goals stats
        group['goals_for_last5'] = shifted['goals_for'].rolling(window=5, min_periods=1).mean()
        group['goals_against_last5'] = shifted['goals_against'].rolling(window=5, min_periods=1).mean()
        group['goal_diff_last5'] = shifted['goal_diff'].rolling(window=5, min_periods=1).mean()
        # Volatility
        group['goals_volatility'] = shifted['goal_diff'].rolling(window=5, min_periods=2).std()
        # Form (points-like)
        group['form_last3'] = shifted['goal_diff'].clip(-1, 1).rolling(window=3, min_periods=1).sum()
        return group

    team_matches = team_matches.groupby('team', group_keys=False).apply(get_rolling_stats)

    # === ASSEMBLE FINAL FEATURES ===
    home_feats = team_matches[team_matches['is_home'] == 1][[
        'date', 'team', 'xg_last5', 'xga_last5', 'xg_diff_last5', 'goals_for_last5',
        'goals_against_last5', 'goal_diff_last5', 'goals_volatility', 'form_last3', 'league'
    ]].copy()
    home_feats.columns = ['date', 'home_team', 'home_xg_L5', 'home_xga_L5', 'home_xg_diff_L5',
                          'home_gf_L5', 'home_ga_L5', 'home_gd_L5', 'home_volatility',
                          'home_form', 'league']

    away_feats = team_matches[team_matches['is_home'] == 0][[
        'date', 'team', 'xg_last5', 'xga_last5', 'xg_diff_last5', 'goals_for_last5',
        'goals_against_last5', 'goal_diff_last5', 'goals_volatility', 'form_last3'
    ]].copy()
    away_feats.columns = ['date', 'away_team', 'away_xg_L5', 'away_xga_L5', 'away_xg_diff_L5',
                          'away_gf_L5', 'away_ga_L5', 'away_gd_L5', 'away_volatility',
                          'away_form']

    # Merge into schedule (which has Poisson features)
    final_df = schedule.merge(home_feats.drop(columns=['league']), on=['date', 'home_team'], how='inner')
    final_df = final_df.merge(away_feats, on=['date', 'away_team'], how='inner')

    # === CREATE FEATURES ===

    # 1. Poisson Expected Margin (THE KEY FEATURE)
    final_df['poisson_margin'] = final_df['poisson_margin'].fillna(0)

    # 2. League average margin (home advantage baseline)
    final_df['league_avg_margin'] = final_df['league_avg_margin'].fillna(0.3)

    # 3. xG Difference (home xG_diff - away xG_diff)
    final_df['xg_diff_combined'] = final_df['home_xg_diff_L5'].fillna(0) - final_df['away_xg_diff_L5'].fillna(0)

    # 4. Goal Diff combined
    final_df['gd_combined'] = final_df['home_gd_L5'].fillna(0) - final_df['away_gd_L5'].fillna(0)

    # 5. Form difference
    final_df['form_diff'] = final_df['home_form'].fillna(0) - final_df['away_form'].fillna(0)

    # 6. Attack difference (home attack vs away attack)
    final_df['attack_diff'] = final_df['home_gf_L5'].fillna(0) - final_df['away_gf_L5'].fillna(0)

    # 7. Defense difference (home defense vs away defense - inverted)
    final_df['defense_diff'] = final_df['away_ga_L5'].fillna(0) - final_df['home_ga_L5'].fillna(0)

    # 8. Combined volatility
    final_df['combined_volatility'] = (final_df['home_volatility'].fillna(0) +
                                       final_df['away_volatility'].fillna(0)) / 2

    # 9. Elo features (CRITICAL for handicap)
    if len(elo_df) > 0:
        elo_dict = dict(zip(elo_df['Team'], elo_df['Elo']))
        final_df['home_elo'] = final_df['home_team'].map(elo_dict).fillna(1500)
        final_df['away_elo'] = final_df['away_team'].map(elo_dict).fillna(1500)
        final_df['elo_diff'] = final_df['home_elo'] - final_df['away_elo']
        # Convert Elo diff to expected margin (Elo diff / 400 ~ win prob, convert to margin)
        final_df['elo_expected_margin'] = final_df['elo_diff'] / 400 * 1.5  # Approximate
    else:
        final_df['elo_diff'] = 0
        final_df['elo_expected_margin'] = 0

    # Fill NAs
    final_df = final_df.fillna(0)

    # Drop duplicates
    final_df = final_df.drop_duplicates(subset=['date', 'home_team', 'away_team'], keep='last')

    print(f"\nFinal training data: {len(final_df)} matches")

    # Save
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path = os.path.join(base_dir, "data", "processed", "training_data_asian_handicap.csv")
    final_df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")

    # Print feature summary
    print("\n=== FEATURE SUMMARY ===")
    features = ['poisson_margin', 'elo_diff', 'elo_expected_margin', 'xg_diff_combined',
                'gd_combined', 'form_diff', 'attack_diff', 'defense_diff',
                'combined_volatility', 'league_avg_margin']
    for f in features:
        if f in final_df.columns:
            print(f"  {f}: mean={final_df[f].mean():.3f}, std={final_df[f].std():.3f}")

if __name__ == "__main__":
    preprocess_asian_handicap()
