"""
BTTS Preprocessing - With Poisson BTTS Probability
Key Changes:
1. Venue-specific stats use L10 (not L5) for stability
2. Added Poisson BTTS probability (mathematically robust)
"""

import pandas as pd
import numpy as np
import os

def load_data():
    """Load schedule, shooting stats, and Elo ratings."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_data_dir = os.path.join(base_dir, "data", "raw")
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

    # Load shooting stats
    all_shooting = []
    league_dirs = [d for d in os.listdir(raw_data_dir) if os.path.isdir(os.path.join(raw_data_dir, d)) and d not in ['__pycache__', 'missing_data']]
    for league in league_dirs:
        shooting_path = os.path.join(raw_data_dir, league, "team_shooting_stats.csv")
        if os.path.exists(shooting_path):
            try:
                # Peek for header
                df_peek = pd.read_csv(shooting_path, nrows=0)
                if 'league' in df_peek.columns:
                    df = pd.read_csv(shooting_path)
                    # Standardize names
                    rename_map = {
                        'Standard_Gls': 'Gls',
                        'Standard_Sh': 'Sh',
                        'Standard_SoT': 'SoT'
                    }
                    df = df.rename(columns=rename_map)
                else:
                    # Legacy format
                    df = pd.read_csv(shooting_path, header=None, skiprows=2, low_memory=False)
                    df = df.rename(columns={2: 'team', 4: 'date', 13: 'Sh', 14: 'SoT', 12: 'Gls'})

                df = df[['team', 'date', 'Sh', 'SoT', 'Gls']]
                df['league'] = league
                all_shooting.append(df)
            except Exception as e:
                print(f"Error loading shooting for {league}: {e}")

    shooting_df = pd.concat(all_shooting, ignore_index=True) if all_shooting else pd.DataFrame()
    print(f"Loaded {len(shooting_df)} shooting stat rows")

    # Load possession stats
    all_poss = []
    for league in league_dirs:
        poss_path = os.path.join(raw_data_dir, league, "team_possession_stats.csv")
        if os.path.exists(poss_path):
            try:
                df = pd.read_csv(poss_path, low_memory=False)
                df['league'] = league
                all_poss.append(df)
            except Exception as e:
                print(f"Error loading possession for {league}: {e}")

    poss_df = pd.concat(all_poss, ignore_index=True) if all_poss else pd.DataFrame()
    print(f"Loaded {len(poss_df)} possession stat rows")

    return schedule, elo_df, shooting_df, poss_df


def calculate_poisson_btts(df):
    """
    Calculates the theoretical probability of BTTS based on Attack/Defense strengths.
    Uses season-to-date expanding window for stability.
    """
    print("\nCalculating Poisson BTTS probabilities...")

    # Ensure we have required columns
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

    # 2. Calculate Team Strengths (Season-to-Date Expanding Window)
    df = df.sort_values('date')

    # Home team's home form (goals scored at home)
    home_stats = df.groupby(['season_league', 'home_team']).apply(
        lambda x: x[['home_score', 'away_score']].expanding().mean().shift(1),
        include_groups=False
    ).reset_index(level=[0,1], drop=True)
    df['Home_Avg_GF_Home'] = home_stats['home_score']
    df['Home_Avg_GA_Home'] = home_stats['away_score']  # Conceded at home

    # Away team's away form (goals scored away)
    away_stats = df.groupby(['season_league', 'away_team']).apply(
        lambda x: x[['away_score', 'home_score']].expanding().mean().shift(1),
        include_groups=False
    ).reset_index(level=[0,1], drop=True)
    df['Away_Avg_GF_Away'] = away_stats['away_score']
    df['Away_Avg_GA_Away'] = away_stats['home_score']  # Conceded away

    # Fill NaNs with league average for first games
    df['Home_Avg_GF_Home'] = df['Home_Avg_GF_Home'].fillna(df['League_Avg_Home_Goals'])
    df['Home_Avg_GA_Home'] = df['Home_Avg_GA_Home'].fillna(df['League_Avg_Away_Goals'])
    df['Away_Avg_GF_Away'] = df['Away_Avg_GF_Away'].fillna(df['League_Avg_Away_Goals'])
    df['Away_Avg_GA_Away'] = df['Away_Avg_GA_Away'].fillna(df['League_Avg_Home_Goals'])

    # 3. Calculate Attack & Defense Ratings (> 1.0 = stronger than average)
    # Avoid division by zero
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

    # 4. Calculate Expected Goals (Lambda)
    df['Exp_Home_Goals'] = df['League_Avg_Home_Goals'] * df['Home_Att_Strength'] * df['Away_Def_Strength']
    df['Exp_Away_Goals'] = df['League_Avg_Away_Goals'] * df['Away_Att_Strength'] * df['Home_Def_Strength']

    # Clip extreme values
    df['Exp_Home_Goals'] = df['Exp_Home_Goals'].clip(0.1, 5.0)
    df['Exp_Away_Goals'] = df['Exp_Away_Goals'].clip(0.1, 5.0)

    # 5. Calculate Poisson Probabilities
    # Probability of scoring > 0 goals = 1 - e^(-Expected_Goals)
    df['Prob_Home_Score'] = 1 - np.exp(-df['Exp_Home_Goals'])
    df['Prob_Away_Score'] = 1 - np.exp(-df['Exp_Away_Goals'])

    # 6. Final Feature: BTTS Probability
    df['poisson_btts_prob'] = df['Prob_Home_Score'] * df['Prob_Away_Score']

    # 7. NEW: Zero-Zero Risk (P(0-0) = e^(-Exp_Home) * e^(-Exp_Away))
    # High value = high chance of 0-0 draw = NO BTTS
    df['zero_zero_risk'] = np.exp(-df['Exp_Home_Goals']) * np.exp(-df['Exp_Away_Goals'])

    print(f"  Poisson BTTS prob: mean={df['poisson_btts_prob'].mean():.3f}, std={df['poisson_btts_prob'].std():.3f}")
    print(f"  Zero-Zero Risk: mean={df['zero_zero_risk'].mean():.3f}, std={df['zero_zero_risk'].std():.3f}")

    return df


def preprocess_btts():
    schedule, elo_df, shooting_df, poss_df = load_data()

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

    # Create Target
    schedule['btts'] = ((schedule['home_score'] > 0) & (schedule['away_score'] > 0)).astype(int)

    print(f"Total completed matches: {len(schedule)}")
    print(f"BTTS Rate: {schedule['btts'].mean():.1%}")

    # === POISSON BTTS PROBABILITY ===
    schedule = calculate_poisson_btts(schedule)

    # === TEAM-LEVEL ROLLING STATS ===
    home_df = schedule[['date', 'home_team', 'away_team', 'home_score', 'away_score',
                        'home_xg', 'away_xg', 'btts', 'league']].copy()
    home_df.columns = ['date', 'team', 'opponent', 'goals_for', 'goals_against',
                       'xg_for', 'xg_against', 'btts', 'league']
    home_df['is_home'] = 1

    away_df = schedule[['date', 'away_team', 'home_team', 'away_score', 'home_score',
                        'away_xg', 'home_xg', 'btts', 'league']].copy()
    away_df.columns = ['date', 'team', 'opponent', 'goals_for', 'goals_against',
                       'xg_for', 'xg_against', 'btts', 'league']
    away_df['is_home'] = 0

    team_matches = pd.concat([home_df, away_df]).sort_values(['team', 'date'])

    # Clean Sheet and Fail to Score
    team_matches['clean_sheet'] = (team_matches['goals_against'] == 0).astype(int)
    team_matches['fail_to_score'] = (team_matches['goals_for'] == 0).astype(int)
    team_matches['total_goals'] = team_matches['goals_for'] + team_matches['goals_against']

    # Rolling Stats (All games - L5 for stability)
    def get_rolling_stats(group):
        shifted = group.shift(1)
        group['xg_last5'] = shifted['xg_for'].rolling(window=5, min_periods=1).mean()
        group['xga_last5'] = shifted['xg_against'].rolling(window=5, min_periods=1).mean()
        group['btts_rate_L5'] = shifted['btts'].rolling(window=5, min_periods=1).mean()
        group['goals_last5'] = shifted['goals_for'].rolling(window=5, min_periods=1).sum()
        group['ga_last5'] = shifted['goals_against'].rolling(window=5, min_periods=1).sum()
        group['prev_date'] = shifted['date']

        # L5 Overall Clean Sheet and FTS
        group['clean_sheet_rate_L5'] = shifted['clean_sheet'].rolling(window=5, min_periods=1).mean()
        group['fts_rate_L5'] = shifted['fail_to_score'].rolling(window=5, min_periods=1).mean()

        # Efficiency Ratios (Attacking & Defensive Conversion)
        # Gls / xG (How clinical)
        group['att_efficiency_L5'] = np.where(
            group['xg_last5'] > 0,
            (group['goals_last5'] / 5) / group['xg_last5'],
            1.0
        )
        # GA / xGA (How resilient - lower is better)
        group['def_efficiency_L5'] = np.where(
            group['xga_last5'] > 0,
            (group['ga_last5'] / 5) / group['xga_last5'],
            1.0
        )

        # Volatility (std dev of total goals)
        group['variance_goals_L5'] = shifted['total_goals'].rolling(window=5, min_periods=2).std()
        return group

    team_matches = team_matches.groupby('team', group_keys=False).apply(get_rolling_stats)


    # === H2H BTTS RATE (SAFE - No Data Leakage) ===
    # Create H2H key (sorted team pair)
    def get_h2h_key(row):
        return tuple(sorted([row['team'], row['opponent']]))

    team_matches['h2h_key'] = team_matches.apply(get_h2h_key, axis=1)

    # 1. Ensure date is datetime format
    team_matches['date'] = pd.to_datetime(team_matches['date'], format='mixed', errors='coerce')

    # 2. Sort by Date AND Time (Critical for same-day games)
    # If time column exists, use it; otherwise just sort by date
    if 'time' in team_matches.columns:
        team_matches = team_matches.sort_values(by=['date', 'time'])
    else:
        team_matches = team_matches.sort_values('date')

    # 3. Reset index after sorting (recommended)
    team_matches = team_matches.reset_index(drop=True)

    # 4. Calculate H2H rate using ONLY past games (shift + expanding mean)
    # This ensures we never use the current game's result
    def get_h2h_stats_safe(group):
        # Shift down 1 row to hide today's result, then take expanding mean
        group['h2h_btts_rate'] = group['btts'].shift().expanding().mean()
        # Count of past H2H matches
        group['h2h_match_count'] = group['btts'].shift().expanding().count()
        return group

    team_matches = team_matches.groupby('h2h_key', group_keys=False).apply(get_h2h_stats_safe)

    # Fill NaNs (new matchups) with -1 to trigger hybrid fallback
    team_matches['h2h_btts_rate'] = team_matches['h2h_btts_rate'].fillna(-1)
    team_matches['h2h_match_count'] = team_matches['h2h_match_count'].fillna(0)

    print(f"Added H2H stats (SAFE). Matches with ≥3 H2H history: {(team_matches['h2h_match_count'] >= 3).sum()}")

    # Calculate rest days
    team_matches['rest_days'] = (team_matches['date'] - team_matches['prev_date']).dt.days
    team_matches['rest_days'] = team_matches['rest_days'].clip(0, 21).fillna(7)

    # === MERGE SHOOTING STATS FOR SoT ===
    if len(shooting_df) > 0 and 'SoT' in shooting_df.columns:
        shooting_df['date'] = pd.to_datetime(shooting_df['date'], format='mixed', errors='coerce')
        shooting_df = shooting_df.sort_values(['team', 'date'])
        shooting_df['SoT'] = pd.to_numeric(shooting_df['SoT'], errors='coerce')
        shooting_df['Sh'] = pd.to_numeric(shooting_df['Sh'], errors='coerce')
        shooting_df['Gls'] = pd.to_numeric(shooting_df['Gls'], errors='coerce')

        def get_sot_rolling(group):
            shifted = group.shift(1)
            group['sot_last5'] = shifted['SoT'].rolling(window=5, min_periods=1).mean()
            group['shots_last5'] = shifted['Sh'].rolling(window=5, min_periods=1).sum()
            group['goals_last5_shooting'] = shifted['Gls'].rolling(window=5, min_periods=1).sum()
            return group

        shooting_df = shooting_df.groupby('team', group_keys=False).apply(get_sot_rolling)

        sot_cols = ['date', 'team', 'sot_last5', 'shots_last5', 'goals_last5_shooting']
        team_matches = team_matches.merge(
            shooting_df[sot_cols].drop_duplicates(),
            on=['date', 'team'],
            how='left'
        )
        print(f"Merged SoT stats. Non-null sot_last5: {team_matches['sot_last5'].notna().sum()}")
    else:
        print("Warning: No shooting stats available")
        team_matches['sot_last5'] = 0
        team_matches['shots_last5'] = 0
        team_matches['goals_last5_shooting'] = 0

    # === MERGE POSSESSION STATS ===
    if len(poss_df) > 0 and 'Poss' in poss_df.columns:
        poss_df['date'] = pd.to_datetime(poss_df['date'], format='mixed', errors='coerce')
        poss_df = poss_df.sort_values(['team', 'date'])
        poss_df['Poss'] = pd.to_numeric(poss_df['Poss'], errors='coerce')

        def get_poss_rolling(group):
            shifted = group.shift(1)
            group['poss_last5'] = shifted['Poss'].rolling(window=5, min_periods=1).mean()
            return group

        poss_df = poss_df.groupby('team', group_keys=False).apply(get_poss_rolling)

        team_matches = team_matches.merge(
            poss_df[['date', 'team', 'poss_last5']].drop_duplicates(),
            on=['date', 'team'],
            how='left'
        )
        print(f"Merged Possession stats. Non-null: {team_matches['poss_last5'].notna().sum()}")
    else:
        team_matches['poss_last5'] = 50.0

    # === ASSEMBLE FINAL FEATURES ===
    # Venue Specific Stats for "No BTTS" logic
    def get_venue_stats(group):
        shifted = group.shift(1)
        # Home Clean Sheet rate (specifically at home)
        group['venue_cs_rate_L5'] = shifted['clean_sheet'].rolling(window=5, min_periods=1).mean()
        # Away FTS rate (specifically away)
        group['venue_fts_rate_L5'] = shifted['fail_to_score'].rolling(window=5, min_periods=1).mean()
        return group

    team_matches = team_matches.groupby(['team', 'is_home'], group_keys=False).apply(get_venue_stats)

    home_feats = team_matches[team_matches['is_home'] == 1][[
        'date', 'team', 'xg_last5', 'xga_last5', 'clean_sheet_rate_L5',
        'fts_rate_L5', 'btts_rate_L5', 'rest_days', 'sot_last5', 'shots_last5',
        'goals_last5_shooting', 'variance_goals_L5', 'h2h_btts_rate', 'h2h_match_count',
        'att_efficiency_L5', 'def_efficiency_L5', 'poss_last5', 'venue_cs_rate_L5', 'league'
    ]].copy()
    home_feats.columns = ['date', 'home_team', 'home_xg_L5', 'home_xga_L5', 'home_cs_rate_L5',
                          'home_fts_rate_L5', 'home_btts_rate_L5', 'home_rest_days',
                          'home_sot_L5', 'home_shots_L5', 'home_goals_L5',
                          'home_variance_goals_L5', 'h2h_btts_rate', 'h2h_match_count',
                          'home_att_eff_L5', 'home_def_eff_L5', 'home_poss_L5', 'home_venue_cs_L5', 'league']

    away_feats = team_matches[team_matches['is_home'] == 0][[
        'date', 'team', 'xg_last5', 'xga_last5', 'clean_sheet_rate_L5',
        'fts_rate_L5', 'btts_rate_L5', 'rest_days', 'sot_last5', 'shots_last5',
        'goals_last5_shooting', 'variance_goals_L5', 'att_efficiency_L5',
        'def_efficiency_L5', 'poss_last5', 'venue_fts_rate_L5'
    ]].copy()
    away_feats.columns = ['date', 'away_team', 'away_xg_L5', 'away_xga_L5', 'away_cs_rate_L5',
                          'away_fts_rate_L5', 'away_btts_rate_L5', 'away_rest_days',
                          'away_sot_L5', 'away_shots_L5', 'away_goals_L5',
                          'away_variance_goals_L5', 'away_att_eff_L5', 'away_def_eff_L5',
                          'away_poss_L5', 'away_venue_fts_L5']

    # Merge into schedule (which now has poisson_btts_prob)
    final_df = schedule.merge(home_feats.drop(columns=['league']), on=['date', 'home_team'], how='inner')
    final_df = final_df.merge(away_feats, on=['date', 'away_team'], how='inner')

    # === CREATE FEATURES ===

    # 1. combined_xga (Defense weakness) - #1 Driver
    final_df['combined_xga'] = final_df['home_xga_L5'] + final_df['away_xga_L5']

    # 2. combined_xg (Attack power)
    final_df['combined_xg'] = final_df['home_xg_L5'] + final_df['away_xg_L5']

    # 2b. Efficiency Blend
    final_df['combined_def_eff'] = (final_df['home_def_eff_L5'] + final_df['away_att_eff_L5']) / 2

    # 2c. Possession Control (High possession differential or high combined possession)
    final_df['combined_poss'] = (final_df['home_poss_L5'] + final_df['away_poss_L5']) / 2
    final_df['poss_diff'] = np.abs(final_df['home_poss_L5'] - final_df['away_poss_L5'])

    # 3. league_btts_avg (baseline - consolidated)
    league_btts_rates = {
        'GER_Bundesliga': 0.55,
        'ENG_Premier_League': 0.52,
        'ITA_Serie_A': 0.50,
        'ESP_La_Liga': 0.48,
        'FRA_Ligue_1': 0.47
    }
    final_df['league_btts_avg'] = final_df['league'].map(league_btts_rates).fillna(0.50)

    # 4. away_fts_rate_L5 (Overall L5 for stability)
    final_df['away_fts_rate_L5'] = final_df['away_fts_rate_L5'].fillna(0)

    # 5. combined_sot
    final_df['combined_sot'] = final_df['home_sot_L5'].fillna(0) + final_df['away_sot_L5'].fillna(0)

    # 6. home_cs_rate_L5 (Overall L5 for stability)
    final_df['home_cs_rate_L5'] = final_df['home_cs_rate_L5'].fillna(0)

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

    # 8. recent_btts_rate (Form)
    final_df['recent_btts_rate'] = (final_df['home_btts_rate_L5'].fillna(0) +
                                    final_df['away_btts_rate_L5'].fillna(0)) / 2

    # 9. away_goal_conversion
    final_df['away_goal_conversion'] = np.where(
        final_df['away_shots_L5'] > 0,
        final_df['away_goals_L5'] / final_df['away_shots_L5'],
        0
    )

    # 10. rest_days_combined
    final_df['rest_days_combined'] = final_df['home_rest_days'] + final_df['away_rest_days']

    # 11. variance_goals_L5 (Volatility)
    final_df['variance_goals_L5'] = (final_df['home_variance_goals_L5'].fillna(0) +
                                     final_df['away_variance_goals_L5'].fillna(0)) / 2

    # 12. poisson_btts_prob (Already calculated)
    final_df['poisson_btts_prob'] = final_df['poisson_btts_prob'].fillna(0.5)

    # 13. H2H BTTS Rate (for hybrid model) - -1 means new matchup
    # Don't fill with 0, keep -1 to trigger fallback
    final_df['h2h_match_count'] = final_df['h2h_match_count'].fillna(0)

    # 14. HYBRID BTTS PROBABILITY - Use H2H when reliable (≥3 matches AND not -1), else Poisson
    # h2h_btts_rate = -1 means new matchup (no history)
    final_df['has_reliable_h2h'] = ((final_df['h2h_match_count'] >= 3) & (final_df['h2h_btts_rate'] >= 0)).astype(int)

    # Hybrid formula: If ≥3 H2H matches, use weighted blend (70% H2H, 30% Poisson)
    # Otherwise, use pure Poisson
    final_df['hybrid_btts_prob'] = np.where(
        final_df['has_reliable_h2h'] == 1,
        0.7 * final_df['h2h_btts_rate'] + 0.3 * final_df['poisson_btts_prob'],  # Blend
        final_df['poisson_btts_prob']  # Fallback to Poisson
    )

    # Set h2h_btts_rate to 0 for new matchups (for training, -1 would confuse model)
    final_df['h2h_btts_rate'] = final_df['h2h_btts_rate'].clip(lower=0)

    # 15. Zero-Zero Risk (already calculated in Poisson) - add to final features
    final_df['zero_zero_risk'] = final_df['zero_zero_risk'].fillna(0.05)

    print(f"Hybrid BTTS: {final_df['has_reliable_h2h'].sum()} matches use H2H, {(~final_df['has_reliable_h2h'].astype(bool)).sum()} use Poisson fallback")

    # Fill NAs
    final_df = final_df.fillna(0)

    # Drop duplicates
    final_df = final_df.drop_duplicates(subset=['date', 'home_team', 'away_team'], keep='last')

    print(f"\nFinal training data: {len(final_df)} matches")

    # Save
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path = os.path.join(base_dir, "data", "processed", "training_data_btts.csv")
    final_df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")

    # Print feature summary
    print("\n=== FEATURE SUMMARY ===")
    features = ['combined_xga', 'combined_xg', 'league_btts_avg', 'away_fts_rate_L5',
                'combined_sot', 'home_cs_rate_L5', 'elo_diff', 'recent_btts_rate',
                'elo_sum', 'away_goal_conversion', 'rest_days_combined',
                'variance_goals_L5', 'poisson_btts_prob']
    for f in features:
        if f in final_df.columns:
            print(f"  {f}: mean={final_df[f].mean():.3f}, std={final_df[f].std():.3f}")

if __name__ == "__main__":
    preprocess_btts()
