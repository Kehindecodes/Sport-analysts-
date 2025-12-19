"""
Goals Preprocessing - With Poisson Total Goals Prediction
Uses historical_schedules.csv (8K+ matches) with advanced features.
"""

import pandas as pd
import numpy as np
import math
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


def calculate_poisson_expected_goals(df):
    """
    Calculate Poisson-based expected total goals using attack/defense ratings.
    Similar to BTTS Poisson but for total goals prediction.
    """
    print("\nCalculating Poisson Expected Goals...")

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
    df['League_Avg_Total'] = df['League_Avg_Home_Goals'] + df['League_Avg_Away_Goals']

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

    # 5. POISSON EXPECTED TOTAL GOALS
    df['poisson_total_goals'] = df['Exp_Home_Goals'] + df['Exp_Away_Goals']

    # 6. Over 2.5 Probability (Poisson)
    # P(Over 2.5) = 1 - P(0) - P(1) - P(2)
    def prob_over_25(exp_home, exp_away):
        # P(total <= 2) = sum of P(h,a) where h+a <= 2
        prob_under = 0
        for h in range(3):
            for a in range(3 - h):
                p_h = np.exp(-exp_home) * (exp_home ** h) / math.factorial(h)
                p_a = np.exp(-exp_away) * (exp_away ** a) / math.factorial(a)
                prob_under += p_h * p_a
        return 1 - prob_under

    df['poisson_over25_prob'] = df.apply(
        lambda r: prob_over_25(r['Exp_Home_Goals'], r['Exp_Away_Goals']), axis=1
    )

    print(f"  Poisson Total Goals: mean={df['poisson_total_goals'].mean():.2f}")
    print(f"  Poisson Over 2.5 Prob: mean={df['poisson_over25_prob'].mean():.2%}")

    return df


def preprocess_goals():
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

    # Target: Total Goals
    schedule['total_goals'] = schedule['home_score'] + schedule['away_score']

    print(f"Total completed matches: {len(schedule)}")
    print(f"Avg Total Goals: {schedule['total_goals'].mean():.2f}")

    # === POISSON EXPECTED GOALS ===
    schedule = calculate_poisson_expected_goals(schedule)

    # === TEAM-LEVEL ROLLING STATS ===
    home_df = schedule[['date', 'home_team', 'away_team', 'home_score', 'away_score',
                        'home_xg', 'away_xg', 'total_goals', 'league']].copy()
    home_df.columns = ['date', 'team', 'opponent', 'goals_for', 'goals_against',
                       'xg_for', 'xg_against', 'total_goals', 'league']
    home_df['is_home'] = 1

    away_df = schedule[['date', 'away_team', 'home_team', 'away_score', 'home_score',
                        'away_xg', 'home_xg', 'total_goals', 'league']].copy()
    away_df.columns = ['date', 'team', 'opponent', 'goals_for', 'goals_against',
                       'xg_for', 'xg_against', 'total_goals', 'league']
    away_df['is_home'] = 0

    team_matches = pd.concat([home_df, away_df]).sort_values(['team', 'date'])

    # Rolling Stats
    def get_rolling_stats(group):
        shifted = group.shift(1)
        # xG stats
        group['xg_last5'] = shifted['xg_for'].rolling(window=5, min_periods=1).mean()
        group['xga_last5'] = shifted['xg_against'].rolling(window=5, min_periods=1).mean()
        # Goals stats
        group['goals_for_last5'] = shifted['goals_for'].rolling(window=5, min_periods=1).mean()
        group['goals_against_last5'] = shifted['goals_against'].rolling(window=5, min_periods=1).mean()
        # Total goals involvement
        group['total_goals_last5'] = shifted['total_goals'].rolling(window=5, min_periods=1).mean()
        # Volatility (std of total goals)
        group['goals_volatility'] = shifted['total_goals'].rolling(window=5, min_periods=2).std()
        # Clean sheets
        group['clean_sheet_rate'] = (shifted['goals_against'] == 0).rolling(window=5, min_periods=1).mean()
        return group

    team_matches = team_matches.groupby('team', group_keys=False).apply(get_rolling_stats)

    # === ASSEMBLE FINAL FEATURES ===
    home_feats = team_matches[team_matches['is_home'] == 1][[
        'date', 'team', 'xg_last5', 'xga_last5', 'goals_for_last5', 'goals_against_last5',
        'total_goals_last5', 'goals_volatility', 'clean_sheet_rate', 'league'
    ]].copy()
    home_feats.columns = ['date', 'home_team', 'home_xg_L5', 'home_xga_L5', 'home_gf_L5', 'home_ga_L5',
                          'home_total_L5', 'home_volatility', 'home_cs_rate', 'league']

    away_feats = team_matches[team_matches['is_home'] == 0][[
        'date', 'team', 'xg_last5', 'xga_last5', 'goals_for_last5', 'goals_against_last5',
        'total_goals_last5', 'goals_volatility', 'clean_sheet_rate'
    ]].copy()
    away_feats.columns = ['date', 'away_team', 'away_xg_L5', 'away_xga_L5', 'away_gf_L5', 'away_ga_L5',
                          'away_total_L5', 'away_volatility', 'away_cs_rate']

    # Merge into schedule (which has Poisson features)
    final_df = schedule.merge(home_feats.drop(columns=['league']), on=['date', 'home_team'], how='inner')
    final_df = final_df.merge(away_feats, on=['date', 'away_team'], how='inner')

    # === CREATE FEATURES ===

    # 1. Combined xG (attack power indicator)
    final_df['combined_xg'] = final_df['home_xg_L5'].fillna(0) + final_df['away_xg_L5'].fillna(0)

    # 2. Combined xGA (defense weakness indicator)
    final_df['combined_xga'] = final_df['home_xga_L5'].fillna(0) + final_df['away_xga_L5'].fillna(0)

    # 3. Combined recent total goals (form indicator)
    final_df['combined_total_L5'] = final_df['home_total_L5'].fillna(0) + final_df['away_total_L5'].fillna(0)

    # 4. Combined volatility (unpredictability)
    final_df['combined_volatility'] = (final_df['home_volatility'].fillna(0) +
                                       final_df['away_volatility'].fillna(0)) / 2

    # 5. Combined clean sheet rate (low goals indicator)
    final_df['combined_cs_rate'] = (final_df['home_cs_rate'].fillna(0) +
                                    final_df['away_cs_rate'].fillna(0)) / 2

    # 6. League average total goals
    league_goals = {
        'GER_Bundesliga': 3.2,
        'ENG_Premier_League': 2.8,
        'ITA_Serie_A': 2.7,
        'ESP_La_Liga': 2.6,
        'FRA_Ligue_1': 2.6
    }
    final_df['league_avg_goals'] = final_df['league'].map(league_goals).fillna(2.7)

    # 7. Elo features
    if len(elo_df) > 0:
        elo_dict = dict(zip(elo_df['Team'], elo_df['Elo']))
        final_df['home_elo'] = final_df['home_team'].map(elo_dict).fillna(1500)
        final_df['away_elo'] = final_df['away_team'].map(elo_dict).fillna(1500)
        final_df['elo_diff'] = final_df['home_elo'] - final_df['away_elo']
        final_df['elo_sum'] = final_df['home_elo'] + final_df['away_elo']
    else:
        final_df['elo_diff'] = 0
        final_df['elo_sum'] = 3000

    # 8. poisson_total_goals (already calculated)
    final_df['poisson_total_goals'] = final_df['poisson_total_goals'].fillna(2.7)

    # 9. poisson_over25_prob (already calculated)
    final_df['poisson_over25_prob'] = final_df['poisson_over25_prob'].fillna(0.5)

    # Fill NAs
    final_df = final_df.fillna(0)

    # Drop duplicates
    final_df = final_df.drop_duplicates(subset=['date', 'home_team', 'away_team'], keep='last')

    print(f"\nFinal training data: {len(final_df)} matches")

    # Save
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path = os.path.join(base_dir, "data", "processed", "training_data_goals.csv")
    final_df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")

    # Print feature summary
    print("\n=== FEATURE SUMMARY ===")
    features = ['poisson_total_goals', 'poisson_over25_prob', 'combined_xg', 'combined_xga',
                'combined_total_L5', 'combined_volatility', 'combined_cs_rate',
                'league_avg_goals', 'elo_diff', 'elo_sum']
    for f in features:
        if f in final_df.columns:
            print(f"  {f}: mean={final_df[f].mean():.3f}, std={final_df[f].std():.3f}")

if __name__ == "__main__":
    preprocess_goals()
