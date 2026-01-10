"""
Regulation Sniper 1X2 Model - Preprocessing
Predicts Home Win (0), Draw (1), Away Win (2) using XGBoost multi-class.
Uses historical_schedules.csv with Poisson-based features.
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


def preprocess_1x2():
    """Create training data for 1X2 prediction."""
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

    # === CREATE TARGET: 0=Home Win, 1=Draw, 2=Away Win ===
    conditions = [
        (schedule['home_score'] > schedule['away_score']),
        (schedule['home_score'] == schedule['away_score']),
        (schedule['home_score'] < schedule['away_score'])
    ]
    schedule['target_1x2'] = np.select(conditions, [0, 1, 2])

    print(f"\nTotal completed matches: {len(schedule)}")
    print(f"Target distribution:")
    print(f"  Home Win: {(schedule['target_1x2'] == 0).sum()} ({(schedule['target_1x2'] == 0).mean()*100:.1f}%)")
    print(f"  Draw: {(schedule['target_1x2'] == 1).sum()} ({(schedule['target_1x2'] == 1).mean()*100:.1f}%)")
    print(f"  Away Win: {(schedule['target_1x2'] == 2).sum()} ({(schedule['target_1x2'] == 2).mean()*100:.1f}%)")

    # === TEAM-LEVEL ROLLING STATS ===
    home_df = schedule[['date', 'home_team', 'away_team', 'home_score', 'away_score',
                        'home_xg', 'away_xg', 'target_1x2', 'league']].copy()
    home_df.columns = ['date', 'team', 'opponent', 'goals_for', 'goals_against',
                       'xg_for', 'xg_against', 'result', 'league']
    home_df['is_home'] = 1
    # Convert result to team perspective: 0=Win, 1=Draw, 2=Loss
    home_df['team_result'] = home_df['result'].map({0: 0, 1: 1, 2: 2})

    away_df = schedule[['date', 'away_team', 'home_team', 'away_score', 'home_score',
                        'away_xg', 'home_xg', 'target_1x2', 'league']].copy()
    away_df.columns = ['date', 'team', 'opponent', 'goals_for', 'goals_against',
                       'xg_for', 'xg_against', 'result', 'league']
    away_df['is_home'] = 0
    # Invert result for away team: Home win becomes Away loss, etc.
    away_df['team_result'] = away_df['result'].map({0: 2, 1: 1, 2: 0})

    team_matches = pd.concat([home_df, away_df]).sort_values(['team', 'date'])

    # Rolling Stats
    def get_rolling_stats(group):
        shifted = group.shift(1)

        # xG stats (L10)
        group['xg_for_L10'] = shifted['xg_for'].rolling(window=10, min_periods=3).mean()
        group['xg_against_L10'] = shifted['xg_against'].rolling(window=10, min_periods=3).mean()
        group['xg_diff_L10'] = group['xg_for_L10'] - group['xg_against_L10']

        # Goals stats (L5)
        group['goals_for_L5'] = shifted['goals_for'].rolling(window=5, min_periods=2).mean()
        group['goals_against_L5'] = shifted['goals_against'].rolling(window=5, min_periods=2).mean()
        group['goal_diff_L5'] = group['goals_for_L5'] - group['goals_against_L5']

        # Goal volatility
        group['goals_volatility'] = shifted['goals_for'].rolling(window=5, min_periods=2).std()

        # Win rate (L10) - count where team_result == 0 (win)
        group['win_rate_L10'] = shifted['team_result'].apply(lambda x: 1 if x == 0 else 0).rolling(window=10, min_periods=3).mean()

        # Draw rate (L10)
        group['draw_rate_L10'] = shifted['team_result'].apply(lambda x: 1 if x == 1 else 0).rolling(window=10, min_periods=3).mean()

        # Clean sheet rate (L5)
        group['cs_rate_L5'] = (shifted['goals_against'] == 0).rolling(window=5, min_periods=2).mean()

        # Fail to score rate (L5)
        group['fts_rate_L5'] = (shifted['goals_for'] == 0).rolling(window=5, min_periods=2).mean()

        # Form (points last 5: W=3, D=1, L=0)
        group['points_L5'] = shifted['team_result'].map({0: 3, 1: 1, 2: 0}).rolling(window=5, min_periods=2).sum()

        return group

    print("\nCalculating rolling stats...")
    team_matches = team_matches.groupby('team', group_keys=False).apply(get_rolling_stats)

    # === ASSEMBLE FINAL FEATURES ===
    home_feats = team_matches[team_matches['is_home'] == 1][[
        'date', 'team', 'xg_for_L10', 'xg_against_L10', 'xg_diff_L10',
        'goals_for_L5', 'goals_against_L5', 'goal_diff_L5', 'goals_volatility',
        'win_rate_L10', 'draw_rate_L10', 'cs_rate_L5', 'fts_rate_L5', 'points_L5', 'league'
    ]].copy()
    home_feats.columns = ['date', 'home_team', 'home_xg_L10', 'home_xga_L10', 'home_xg_diff_L10',
                          'home_gf_L5', 'home_ga_L5', 'home_gd_L5', 'home_volatility',
                          'home_win_rate', 'home_draw_rate', 'home_cs_rate', 'home_fts_rate',
                          'home_points_L5', 'league']

    away_feats = team_matches[team_matches['is_home'] == 0][[
        'date', 'team', 'xg_for_L10', 'xg_against_L10', 'xg_diff_L10',
        'goals_for_L5', 'goals_against_L5', 'goal_diff_L5', 'goals_volatility',
        'win_rate_L10', 'draw_rate_L10', 'cs_rate_L5', 'fts_rate_L5', 'points_L5'
    ]].copy()
    away_feats.columns = ['date', 'away_team', 'away_xg_L10', 'away_xga_L10', 'away_xg_diff_L10',
                          'away_gf_L5', 'away_ga_L5', 'away_gd_L5', 'away_volatility',
                          'away_win_rate', 'away_draw_rate', 'away_cs_rate', 'away_fts_rate',
                          'away_points_L5']

    # Merge into schedule
    final_df = schedule[['date', 'home_team', 'away_team', 'home_score', 'away_score',
                         'target_1x2', 'league']].copy()
    final_df = final_df.merge(home_feats.drop(columns=['league']), on=['date', 'home_team'], how='inner')
    final_df = final_df.merge(away_feats, on=['date', 'away_team'], how='inner')

    # === CREATE DIFFERENCE FEATURES ===
    print("\nCreating difference features...")

    # 1. xG Difference (L10) - THE KEY FEATURE
    final_df['xg_diff_combined'] = final_df['home_xg_diff_L10'].fillna(0) - final_df['away_xg_diff_L10'].fillna(0)

    # 2. Form Difference (Points L5)
    final_df['form_diff'] = final_df['home_points_L5'].fillna(7.5) - final_df['away_points_L5'].fillna(7.5)

    # 3. Win Rate Difference
    final_df['win_rate_diff'] = final_df['home_win_rate'].fillna(0.33) - final_df['away_win_rate'].fillna(0.33)

    # 4. Draw Rate Combined (both teams' draw tendency)
    final_df['draw_rate_combined'] = (final_df['home_draw_rate'].fillna(0.25) +
                                       final_df['away_draw_rate'].fillna(0.25)) / 2

    # 5. Goal Diff Difference
    final_df['gd_diff'] = final_df['home_gd_L5'].fillna(0) - final_df['away_gd_L5'].fillna(0)

    # 6. Clean Sheet Rate Combined (defensive strength = more draws)
    final_df['cs_rate_combined'] = (final_df['home_cs_rate'].fillna(0.25) +
                                     final_df['away_cs_rate'].fillna(0.25)) / 2

    # 7. Fail to Score Combined (attacking weakness = more draws)
    final_df['fts_combined'] = (final_df['home_fts_rate'].fillna(0.15) +
                                 final_df['away_fts_rate'].fillna(0.15)) / 2

    # 8. Volatility Combined (unpredictability)
    final_df['volatility_combined'] = (final_df['home_volatility'].fillna(1.0) +
                                        final_df['away_volatility'].fillna(1.0)) / 2

    # === ELO FEATURES ===
    if len(elo_df) > 0:
        elo_dict = dict(zip(elo_df['Team'], elo_df['Elo']))
        final_df['home_elo'] = final_df['home_team'].map(elo_dict).fillna(1500)
        final_df['away_elo'] = final_df['away_team'].map(elo_dict).fillna(1500)
        final_df['elo_diff'] = final_df['home_elo'] - final_df['away_elo']
        # Elo win probability (simplified)
        final_df['elo_win_prob'] = 1 / (1 + 10 ** (-final_df['elo_diff'] / 400))
    else:
        final_df['elo_diff'] = 0
        final_df['elo_win_prob'] = 0.45

    # === POISSON EXPECTED OUTCOME ===
    # Calculate league averages
    league_stats = final_df.groupby('league').agg({
        'home_score': 'mean',
        'away_score': 'mean'
    }).rename(columns={'home_score': 'league_home_avg', 'away_score': 'league_away_avg'})
    final_df = final_df.merge(league_stats, on='league', how='left')
    final_df['league_home_avg'] = final_df['league_home_avg'].fillna(1.55)
    final_df['league_away_avg'] = final_df['league_away_avg'].fillna(1.20)

    # League draw rate
    league_draws = final_df.groupby('league')['target_1x2'].apply(lambda x: (x == 1).mean())
    final_df['league_draw_rate'] = final_df['league'].map(league_draws).fillna(0.25)

    # Fill NAs
    final_df = final_df.fillna(0)

    # Drop duplicates
    final_df = final_df.drop_duplicates(subset=['date', 'home_team', 'away_team'], keep='last')

    print(f"\nFinal training data: {len(final_df)} matches")

    # Save
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path = os.path.join(base_dir, "data", "processed", "training_data_1x2.csv")
    final_df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")

    # Print feature summary
    print("\n=== FEATURE SUMMARY ===")
    features = ['xg_diff_combined', 'form_diff', 'win_rate_diff', 'draw_rate_combined',
                'gd_diff', 'cs_rate_combined', 'fts_combined', 'volatility_combined',
                'elo_diff', 'elo_win_prob', 'league_draw_rate']
    for f in features:
        if f in final_df.columns:
            print(f"  {f}: mean={final_df[f].mean():.3f}, std={final_df[f].std():.3f}")

if __name__ == "__main__":
    preprocess_1x2()
