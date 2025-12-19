import pandas as pd
import numpy as np
import time
from nba_api.stats.endpoints import leaguegamelog
from nba_api.stats.library.parameters import SeasonAll

# Define seasons: Current (2025-26) + Last 3 (2024-25, 2023-24, 2022-23)
# Note: Adjust seasons based on current date Dec 2025. 2025-26 is current.
SEASONS = ['2022-23', '2023-24', '2024-25', '2025-26']

def calculate_possessions(row):
    # Standard possession formula: 0.96 * (FGA + 0.44*FTA - ORB + TOV)
    return 0.96 * (row['FGA'] + 0.44 * row['FTA'] - row['OREB'] + row['TOV'])

def fetch_nba_data():
    print(f"Fetching data for seasons: {SEASONS}")
    all_games = []

    for season in SEASONS:
        print(f"Fetching {season}...")
        try:
            # Fetch regular season games
            log = leaguegamelog.LeagueGameLog(season=season, player_or_team_abbreviation='T', timeout=60)
            df = log.get_data_frames()[0]
            df['SEASON_ID'] = season
            all_games.append(df)
            time.sleep(1) # Be nice to the API
        except Exception as e:
            print(f"Error fetching {season}: {e}")

    if not all_games:
        raise ValueError("No data fetched")

    full_df = pd.concat(all_games, ignore_index=True)

def raw_to_game_df(full_df):
    """
    Takes raw NBA API dataframe and returns game_df with Home/Away columns and basic stats.
    """
    # Preprocessing
    # Convert date
    full_df['GAME_DATE'] = pd.to_datetime(full_df['GAME_DATE'])

    # Sort by date
    full_df = full_df.sort_values('GAME_DATE')

    # Calculate Advanced Stats per team/game
    full_df['POSS'] = full_df.apply(calculate_possessions, axis=1)
    full_df['OFF_RTG'] = 100 * (full_df['PTS'] / full_df['POSS'])

    # Split into Home and Away
    full_df['IS_HOME'] = full_df['MATCHUP'].str.contains('vs.')

    home_df = full_df[full_df['IS_HOME']].copy()
    away_df = full_df[~full_df['IS_HOME']].copy()

    # Rename columns for join
    home_rename = {
        'TEAM_ID': 'HOME_TEAM_ID', 'TEAM_ABBREVIATION': 'HOME_TEAM',
        'PTS': 'HOME_PTS', 'OFF_RTG': 'HOME_OFF_RTG', 'POSS': 'HOME_POSS',
        'TOV': 'HOME_TOV', 'OREB': 'HOME_OREB', 'DREB': 'HOME_DREB', 'REB': 'HOME_REB',
        'FTA': 'HOME_FTA', 'FGA': 'HOME_FGA',
        'FGM': 'HOME_FGM', 'FG3M': 'HOME_FG3M', 'FG3A': 'HOME_FG3A'  # Added FG3A for 3P dependency
    }
    away_rename = {
        'TEAM_ID': 'AWAY_TEAM_ID', 'TEAM_ABBREVIATION': 'AWAY_TEAM',
        'PTS': 'AWAY_PTS', 'OFF_RTG': 'AWAY_OFF_RTG', 'POSS': 'AWAY_POSS',
        'TOV': 'AWAY_TOV', 'OREB': 'AWAY_OREB', 'DREB': 'AWAY_DREB', 'REB': 'AWAY_REB',
        'FTA': 'AWAY_FTA', 'FGA': 'AWAY_FGA',
        'FGM': 'AWAY_FGM', 'FG3M': 'AWAY_FG3M', 'FG3A': 'AWAY_FG3A'  # Added FG3A for 3P dependency
    }

    home_df = home_df.rename(columns=home_rename)
    away_df = away_df.rename(columns=away_rename)

    # Merge on GAME_ID
    cols_to_keep_home = ['GAME_ID', 'GAME_DATE', 'SEASON_ID'] + list(home_rename.values())
    cols_to_keep_away = ['GAME_ID'] + list(away_rename.values())

    game_df = pd.merge(home_df[cols_to_keep_home], away_df[cols_to_keep_away], on='GAME_ID')

    # Calculate Game Features
    game_df['GAME_POSS'] = (game_df['HOME_POSS'] + game_df['AWAY_POSS']) / 2
    game_df['PACE'] = game_df['GAME_POSS']

    # Calculate Ratings based on Game Possessions
    game_df['HOME_DEF_RTG'] = 100 * (game_df['AWAY_PTS'] / game_df['GAME_POSS'])
    game_df['AWAY_DEF_RTG'] = 100 * (game_df['HOME_PTS'] / game_df['GAME_POSS'])

    # Recalculate Off Rtg using Game Poss to be consistent
    game_df['HOME_OFF_RTG'] = 100 * (game_df['HOME_PTS'] / game_df['GAME_POSS'])
    game_df['AWAY_OFF_RTG'] = 100 * (game_df['AWAY_PTS'] / game_df['GAME_POSS'])

    # NEW: Calculate eFG% (Effective Field Goal %) for each team
    # Formula: eFG% = (FGM + 0.5 * FG3M) / FGA
    game_df['HOME_EFG'] = (game_df['HOME_FGM'] + 0.5 * game_df['HOME_FG3M']) / game_df['HOME_FGA']
    game_df['AWAY_EFG'] = (game_df['AWAY_FGM'] + 0.5 * game_df['AWAY_FG3M']) / game_df['AWAY_FGA']

    return game_df

def game_df_to_team_stats(game_df):
    """
    Stacks game_df into team-level rows for rolling calculations.
    Now includes PTS, WIN, MARGIN, FTA, FGA for new features.
    """
    # Stack for team-level analysis
    home_side = game_df[['GAME_DATE', 'HOME_TEAM', 'HOME_OFF_RTG', 'HOME_DEF_RTG', 'PACE', 'HOME_TOV', 'HOME_REB', 'HOME_PTS', 'AWAY_PTS', 'HOME_OREB', 'HOME_DREB', 'HOME_FTA', 'HOME_FGA', 'HOME_EFG']].copy()
    home_side['IS_HOME_SIDE'] = 1
    home_side['IS_HOME_TEAM'] = 1
    home_side['MARGIN'] = home_side['HOME_PTS'] - home_side['AWAY_PTS']
    home_side['WIN'] = (home_side['MARGIN'] > 0).astype(int)
    home_side['PTS'] = home_side['HOME_PTS']
    home_side['OPP_PTS'] = home_side['AWAY_PTS']
    home_side['OREB'] = home_side['HOME_OREB']
    home_side['DREB'] = home_side['HOME_DREB']
    home_side['FTA'] = home_side['HOME_FTA']
    home_side['FGA'] = home_side['HOME_FGA']
    home_side['EFG'] = home_side['HOME_EFG']
    home_side.columns = ['GAME_DATE', 'TEAM', 'OFF_RTG', 'DEF_RTG', 'PACE', 'TOV', 'REB', 'HOME_PTS_RAW', 'AWAY_PTS_RAW', 'OREB_RAW', 'DREB_RAW', 'FTA_RAW', 'FGA_RAW', 'EFG_RAW', 'IS_HOME_SIDE', 'IS_HOME_TEAM', 'MARGIN', 'WIN', 'PTS', 'OPP_PTS', 'OREB', 'DREB', 'FTA', 'FGA', 'EFG']

    away_side = game_df[['GAME_DATE', 'AWAY_TEAM', 'AWAY_OFF_RTG', 'AWAY_DEF_RTG', 'PACE', 'AWAY_TOV', 'AWAY_REB', 'AWAY_PTS', 'HOME_PTS', 'AWAY_OREB', 'AWAY_DREB', 'AWAY_FTA', 'AWAY_FGA', 'AWAY_EFG']].copy()
    away_side['IS_HOME_SIDE'] = 0
    away_side['IS_HOME_TEAM'] = 0
    away_side['MARGIN'] = away_side['AWAY_PTS'] - away_side['HOME_PTS']
    away_side['WIN'] = (away_side['MARGIN'] > 0).astype(int)
    away_side['PTS'] = away_side['AWAY_PTS']
    away_side['OPP_PTS'] = away_side['HOME_PTS']
    away_side['OREB'] = away_side['AWAY_OREB']
    away_side['DREB'] = away_side['AWAY_DREB']
    away_side['FTA'] = away_side['AWAY_FTA']
    away_side['FGA'] = away_side['AWAY_FGA']
    away_side['EFG'] = away_side['AWAY_EFG']
    away_side.columns = ['GAME_DATE', 'TEAM', 'OFF_RTG', 'DEF_RTG', 'PACE', 'TOV', 'REB', 'AWAY_PTS_RAW', 'HOME_PTS_RAW', 'OREB_RAW', 'DREB_RAW', 'FTA_RAW', 'FGA_RAW', 'EFG_RAW', 'IS_HOME_SIDE', 'IS_HOME_TEAM', 'MARGIN', 'WIN', 'PTS', 'OPP_PTS', 'OREB', 'DREB', 'FTA', 'FGA', 'EFG']

    combined_stats = pd.concat([home_side, away_side])

    # Sort by TEAM and GAME_DATE
    combined_stats = combined_stats.sort_values(['TEAM', 'GAME_DATE'])

    return combined_stats

def calculate_rolling_stats(combined_stats, window=10):
    """
    Calculates rolling averages for team stats.
    Shift(1) is used to ensure we predict using only PRE-GAME knowledge.
    Now includes: win streaks, margin averages, volatility metrics, back-to-back flags.
    """
    # Original Rolling Averages
    combined_stats['AVG_OFF_RTG'] = combined_stats.groupby('TEAM')['OFF_RTG'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    combined_stats['AVG_DEF_RTG'] = combined_stats.groupby('TEAM')['DEF_RTG'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    combined_stats['AVG_PACE'] = combined_stats.groupby('TEAM')['PACE'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    combined_stats['AVG_TOV'] = combined_stats.groupby('TEAM')['TOV'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    combined_stats['AVG_REB'] = combined_stats.groupby('TEAM')['REB'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())

    # NEW: Win Streaks (last 10 games)
    combined_stats['WIN_STREAK'] = combined_stats.groupby('TEAM')['WIN'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).sum())

    # NEW: Home/Away specific win streaks
    home_games = combined_stats[combined_stats['IS_HOME_TEAM'] == 1].copy()
    away_games = combined_stats[combined_stats['IS_HOME_TEAM'] == 0].copy()

    home_games['HOME_WIN_STREAK'] = home_games.groupby('TEAM')['WIN'].transform(lambda x: x.shift(1).rolling(5, min_periods=1).sum())
    away_games['AWAY_WIN_STREAK'] = away_games.groupby('TEAM')['WIN'].transform(lambda x: x.shift(1).rolling(5, min_periods=1).sum())

    combined_stats = combined_stats.merge(home_games[['GAME_DATE', 'TEAM', 'HOME_WIN_STREAK']], on=['GAME_DATE', 'TEAM'], how='left')
    combined_stats = combined_stats.merge(away_games[['GAME_DATE', 'TEAM', 'AWAY_WIN_STREAK']], on=['GAME_DATE', 'TEAM'], how='left')

    # Forward fill home/away streaks for their respective game types
    combined_stats['HOME_WIN_STREAK'] = combined_stats.groupby('TEAM')['HOME_WIN_STREAK'].transform(lambda x: x.fillna(method='ffill').fillna(2.5))
    combined_stats['AWAY_WIN_STREAK'] = combined_stats.groupby('TEAM')['AWAY_WIN_STREAK'].transform(lambda x: x.fillna(method='ffill').fillna(2.5))

    # NEW: Margin Averages (10 games)
    combined_stats['AVG_MARGIN'] = combined_stats.groupby('TEAM')['MARGIN'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())

    # NEW: Volatility Metrics (Std Dev)
    combined_stats['OFF_RTG_STD'] = combined_stats.groupby('TEAM')['OFF_RTG'].transform(lambda x: x.shift(1).rolling(window, min_periods=3).std())
    combined_stats['DEF_RTG_STD'] = combined_stats.groupby('TEAM')['DEF_RTG'].transform(lambda x: x.shift(1).rolling(window, min_periods=3).std())
    combined_stats['PACE_STD'] = combined_stats.groupby('TEAM')['PACE'].transform(lambda x: x.shift(1).rolling(window, min_periods=3).std())

    # NEW: Points averages (for totals model)
    combined_stats['AVG_PTS'] = combined_stats.groupby('TEAM')['PTS'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    combined_stats['AVG_OPP_PTS'] = combined_stats.groupby('TEAM')['OPP_PTS'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())

    # NEW: Offensive/Defensive Rebounds
    combined_stats['AVG_OREB'] = combined_stats.groupby('TEAM')['OREB'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    combined_stats['AVG_DREB'] = combined_stats.groupby('TEAM')['DREB'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())

    # NEW: FTA/FGA averages (for FT Rate calculation)
    combined_stats['AVG_FTA'] = combined_stats.groupby('TEAM')['FTA'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    combined_stats['AVG_FGA'] = combined_stats.groupby('TEAM')['FGA'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())

    # NEW: eFG% average (Effective Field Goal %) - key shooting efficiency metric
    combined_stats['AVG_EFG'] = combined_stats.groupby('TEAM')['EFG'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())

    # Rest Days
    combined_stats['PREV_GAME_DATE'] = combined_stats.groupby('TEAM')['GAME_DATE'].shift(1)
    combined_stats['REST_DAYS'] = (combined_stats['GAME_DATE'] - combined_stats['PREV_GAME_DATE']).dt.days
    combined_stats['REST_DAYS'] = combined_stats['REST_DAYS'].fillna(3)
    combined_stats.loc[combined_stats['REST_DAYS'] > 7, 'REST_DAYS'] = 7

    # NEW: Back-to-Back Flag (0 rest days)
    combined_stats['IS_B2B'] = (combined_stats['REST_DAYS'] == 1).astype(int)

    return combined_stats

def create_model_data(game_df, combined_stats):
    """
    Merges rolling stats back to game data and calculates differentials.
    Now includes new features: win streaks, margin avgs, volatility, OREB/DREB, B2B.
    """
    # Columns to merge for home team
    home_cols = ['GAME_DATE', 'HOME_TEAM', 'HOME_AVG_OFF_RTG', 'HOME_AVG_DEF_RTG', 'HOME_AVG_PACE',
                 'HOME_AVG_TOV', 'HOME_AVG_REB', 'HOME_REST', 'HOME_WIN_STREAK', 'HOME_AVG_MARGIN',
                 'HOME_OFF_RTG_STD', 'HOME_DEF_RTG_STD', 'HOME_PACE_STD', 'HOME_AVG_PTS', 'HOME_AVG_OPP_PTS',
                 'HOME_AVG_OREB', 'HOME_AVG_DREB', 'HOME_IS_B2B', 'HOME_AVG_FTA', 'HOME_AVG_FGA', 'HOME_AVG_EFG']

    # Columns to merge for away team
    away_cols = ['GAME_DATE', 'AWAY_TEAM', 'AWAY_AVG_OFF_RTG', 'AWAY_AVG_DEF_RTG', 'AWAY_AVG_PACE',
                 'AWAY_AVG_TOV', 'AWAY_AVG_REB', 'AWAY_REST', 'AWAY_WIN_STREAK', 'AWAY_AVG_MARGIN',
                 'AWAY_OFF_RTG_STD', 'AWAY_DEF_RTG_STD', 'AWAY_PACE_STD', 'AWAY_AVG_PTS', 'AWAY_AVG_OPP_PTS',
                 'AWAY_AVG_OREB', 'AWAY_AVG_DREB', 'AWAY_IS_B2B', 'AWAY_AVG_FTA', 'AWAY_AVG_FGA', 'AWAY_AVG_EFG']

    # Prepare Home Stats for Merge
    h_stats = combined_stats[combined_stats['IS_HOME_TEAM'] == 1].rename(columns={
        'TEAM': 'HOME_TEAM',
        'AVG_OFF_RTG': 'HOME_AVG_OFF_RTG',
        'AVG_DEF_RTG': 'HOME_AVG_DEF_RTG',
        'AVG_PACE': 'HOME_AVG_PACE',
        'AVG_TOV': 'HOME_AVG_TOV',
        'AVG_REB': 'HOME_AVG_REB',
        'REST_DAYS': 'HOME_REST',
        'WIN_STREAK': 'HOME_WIN_STREAK_ALL',
        'HOME_WIN_STREAK': 'HOME_WIN_STREAK',
        'AVG_MARGIN': 'HOME_AVG_MARGIN',
        'OFF_RTG_STD': 'HOME_OFF_RTG_STD',
        'DEF_RTG_STD': 'HOME_DEF_RTG_STD',
        'PACE_STD': 'HOME_PACE_STD',
        'AVG_PTS': 'HOME_AVG_PTS',
        'AVG_OPP_PTS': 'HOME_AVG_OPP_PTS',
        'AVG_OREB': 'HOME_AVG_OREB',
        'AVG_DREB': 'HOME_AVG_DREB',
        'IS_B2B': 'HOME_IS_B2B',
        'AVG_FTA': 'HOME_AVG_FTA',
        'AVG_FGA': 'HOME_AVG_FGA',
        'AVG_EFG': 'HOME_AVG_EFG'
    })

    # Prepare Away Stats for Merge
    a_stats = combined_stats[combined_stats['IS_HOME_TEAM'] == 0].rename(columns={
        'TEAM': 'AWAY_TEAM',
        'AVG_OFF_RTG': 'AWAY_AVG_OFF_RTG',
        'AVG_DEF_RTG': 'AWAY_AVG_DEF_RTG',
        'AVG_PACE': 'AWAY_AVG_PACE',
        'AVG_TOV': 'AWAY_AVG_TOV',
        'AVG_REB': 'AWAY_AVG_REB',
        'REST_DAYS': 'AWAY_REST',
        'WIN_STREAK': 'AWAY_WIN_STREAK_ALL',
        'AWAY_WIN_STREAK': 'AWAY_WIN_STREAK',
        'AVG_MARGIN': 'AWAY_AVG_MARGIN',
        'OFF_RTG_STD': 'AWAY_OFF_RTG_STD',
        'DEF_RTG_STD': 'AWAY_DEF_RTG_STD',
        'PACE_STD': 'AWAY_PACE_STD',
        'AVG_PTS': 'AWAY_AVG_PTS',
        'AVG_OPP_PTS': 'AWAY_AVG_OPP_PTS',
        'AVG_OREB': 'AWAY_AVG_OREB',
        'AVG_DREB': 'AWAY_AVG_DREB',
        'IS_B2B': 'AWAY_IS_B2B',
        'AVG_FTA': 'AWAY_AVG_FTA',
        'AVG_FGA': 'AWAY_AVG_FGA',
        'AVG_EFG': 'AWAY_AVG_EFG'
    })

    # Merge into final dataset
    final_df = pd.merge(game_df, h_stats[home_cols], on=['GAME_DATE', 'HOME_TEAM'])
    final_df = pd.merge(final_df, a_stats[away_cols], on=['GAME_DATE', 'AWAY_TEAM'])

    # Original Diffs
    final_df['Pace_Diff'] = final_df['HOME_AVG_PACE'] - final_df['AWAY_AVG_PACE']
    final_df['Off_Rtg_Diff'] = final_df['HOME_AVG_OFF_RTG'] - final_df['AWAY_AVG_OFF_RTG']
    final_df['Def_Rtg_Diff'] = final_df['HOME_AVG_DEF_RTG'] - final_df['AWAY_AVG_DEF_RTG']
    final_df['Turnover_Diff'] = final_df['HOME_AVG_TOV'] - final_df['AWAY_AVG_TOV']
    final_df['Rebound_Diff'] = final_df['HOME_AVG_REB'] - final_df['AWAY_AVG_REB']
    final_df['Rest_Diff'] = final_df['HOME_REST'] - final_df['AWAY_REST']
    final_df['Home_Bias'] = 1

    # NEW: Additional Diffs for Spread Model
    final_df['Win_Streak_Diff'] = final_df['HOME_WIN_STREAK'] - final_df['AWAY_WIN_STREAK']
    final_df['Margin_Diff'] = final_df['HOME_AVG_MARGIN'] - final_df['AWAY_AVG_MARGIN']
    final_df['Off_RTG_STD_Combined'] = final_df['HOME_OFF_RTG_STD'] + final_df['AWAY_OFF_RTG_STD']
    final_df['Def_RTG_STD_Combined'] = final_df['HOME_DEF_RTG_STD'] + final_df['AWAY_DEF_RTG_STD']
    final_df['OREB_Diff'] = final_df['HOME_AVG_OREB'] - final_df['AWAY_AVG_OREB']
    final_df['DREB_Diff'] = final_df['HOME_AVG_DREB'] - final_df['AWAY_AVG_DREB']
    final_df['B2B_Combined'] = final_df['HOME_IS_B2B'] + final_df['AWAY_IS_B2B']
    final_df['EFG_Diff'] = final_df['HOME_AVG_EFG'] - final_df['AWAY_AVG_EFG']  # Key shooting efficiency metric

    # NEW: FT Rate Diff (FTA/FGA ratio difference) - free throws add efficient points
    home_ft_rate = final_df['HOME_AVG_FTA'] / final_df['HOME_AVG_FGA']
    away_ft_rate = final_df['AWAY_AVG_FTA'] / final_df['AWAY_AVG_FGA']
    final_df['FT_Rate_Diff'] = home_ft_rate - away_ft_rate

    # =========================================================
    # SYNTHETIC ATS (Against The Spread) CALCULATION
    # =========================================================
    # 1. Calculate Expected Margin using pre-game Net Rating difference
    # Net Rating = Off_Rtg - Def_Rtg (per 100 possessions, ~1:1 with margin)
    home_net_rtg = final_df['HOME_AVG_OFF_RTG'] - final_df['HOME_AVG_DEF_RTG']
    away_net_rtg = final_df['AWAY_AVG_OFF_RTG'] - final_df['AWAY_AVG_DEF_RTG']
    final_df['Expected_Margin'] = home_net_rtg - away_net_rtg

    # 2. Calculate Performance vs Expectation (Actual - Expected)
    final_df['Actual_Margin'] = final_df['HOME_PTS'] - final_df['AWAY_PTS']
    final_df['Perf_vs_Expectation'] = final_df['Actual_Margin'] - final_df['Expected_Margin']

    # 3. Define synthetic "Cover" - if team performed better than expected
    final_df['Home_Covered_Synthetic'] = (final_df['Perf_vs_Expectation'] > 0).astype(int)

    # 4. Calculate rolling ATS streak per team (5 game window)
    # Need to calculate separately for home and away teams, then merge back
    # First, create team-level cover tracking
    home_covers = final_df[['GAME_DATE', 'HOME_TEAM', 'Home_Covered_Synthetic']].copy()
    home_covers = home_covers.rename(columns={'HOME_TEAM': 'TEAM', 'Home_Covered_Synthetic': 'COVERED'})

    away_covers = final_df[['GAME_DATE', 'AWAY_TEAM', 'Home_Covered_Synthetic']].copy()
    away_covers['COVERED'] = 1 - away_covers['Home_Covered_Synthetic']  # Away covers when home doesn't
    away_covers = away_covers.rename(columns={'AWAY_TEAM': 'TEAM'})
    away_covers = away_covers.drop(columns=['Home_Covered_Synthetic'])

    all_covers = pd.concat([home_covers, away_covers]).sort_values(['TEAM', 'GAME_DATE'])

    # Rolling 5-game cover streak (shifted to use pre-game knowledge only)
    all_covers['ATS_Streak'] = all_covers.groupby('TEAM')['COVERED'].transform(
        lambda x: x.shift(1).rolling(window=5, min_periods=1).sum()
    )

    # Merge back to final_df
    home_ats = all_covers[['GAME_DATE', 'TEAM', 'ATS_Streak']].drop_duplicates()
    away_ats = all_covers[['GAME_DATE', 'TEAM', 'ATS_Streak']].drop_duplicates()

    final_df = final_df.merge(
        home_ats.rename(columns={'TEAM': 'HOME_TEAM', 'ATS_Streak': 'HOME_ATS_STREAK'}),
        on=['GAME_DATE', 'HOME_TEAM'], how='left'
    )
    final_df = final_df.merge(
        away_ats.rename(columns={'TEAM': 'AWAY_TEAM', 'ATS_Streak': 'AWAY_ATS_STREAK'}),
        on=['GAME_DATE', 'AWAY_TEAM'], how='left'
    )

    # 5. Final ATS_Streak_Diff feature (replaces Win_Streak_Diff)
    final_df['ATS_Streak_Diff'] = final_df['HOME_ATS_STREAK'].fillna(2.5) - final_df['AWAY_ATS_STREAK'].fillna(2.5)
    # NEW: Features for Totals Model
    final_df['Pace_Proj'] = (final_df['HOME_AVG_PACE'] + final_df['AWAY_AVG_PACE']) / 2
    final_df['Off_Eff_Proj'] = final_df['HOME_AVG_OFF_RTG'] + final_df['AWAY_AVG_OFF_RTG']
    final_df['Combined_PTS'] = final_df['HOME_AVG_PTS'] + final_df['AWAY_AVG_PTS']
    final_df['Pace_STD_Combined'] = final_df['HOME_PACE_STD'] + final_df['AWAY_PACE_STD']
    final_df['Combined_Def_RTG'] = final_df['HOME_AVG_DEF_RTG'] + final_df['AWAY_AVG_DEF_RTG']

    # USER REQUESTED FEATURES FOR TOTALS MODEL
    final_df['Combined_TOV'] = final_df['HOME_AVG_TOV'] + final_df['AWAY_AVG_TOV']  # High TOV → Chaos → Over
    final_df['Combined_Rest_Days'] = final_df['HOME_REST'] + final_df['AWAY_REST']  # Continuous (0=both B2B, 6=both rested)
    # FT Rate: FTA / FGA ratio - higher means more free throws = more scoring opportunities
    final_df['Combined_FT_Rate'] = (final_df['HOME_AVG_FTA'] + final_df['AWAY_AVG_FTA']) / (final_df['HOME_AVG_FGA'] + final_df['AWAY_AVG_FGA'])
    final_df['Pace_Clash'] = abs(final_df['HOME_AVG_PACE'] - final_df['AWAY_AVG_PACE'])  # Tempo mismatch

    # Target
    final_df['Home_Margin'] = final_df['HOME_PTS'] - final_df['AWAY_PTS']
    final_df['Total_Points'] = final_df['HOME_PTS'] + final_df['AWAY_PTS']

    # Drop rows with NaN
    final_df = final_df.dropna()

    return final_df

def fetch_nba_data():
    print(f"Fetching data for seasons: {SEASONS}")
    all_games = []

    for season in SEASONS:
        print(f"Fetching {season}...")
        try:
            # Fetch regular season games
            log = leaguegamelog.LeagueGameLog(season=season, player_or_team_abbreviation='T', timeout=60)
            df = log.get_data_frames()[0]
            df['SEASON_ID'] = season
            all_games.append(df)
            time.sleep(1) # Be nice to the API
        except Exception as e:
            print(f"Error fetching {season}: {e}")

    if not all_games:
        raise ValueError("No data fetched")

    full_df = pd.concat(all_games, ignore_index=True)

    # Process Data using modular functions
    game_df = raw_to_game_df(full_df)
    combined_stats = game_df_to_team_stats(game_df)
    combined_stats = calculate_rolling_stats(combined_stats)
    final_df = create_model_data(game_df, combined_stats)

    print(f"Processed {len(final_df)} games.")

    # Save
    final_df.to_csv('data/processed/nba/nba_data.csv', index=False)
    print("Saved to data/processed/nba/nba_data.csv")

    # Extract Latest Stats for each team
    # We want the most recent rolling stats (AVG_OFF_RTG, etc.) before the next game.
    # combined_stats has the rolling stats in 'AVG_...' columns shifted (pre-game).
    # But those are pre-game stats for historical games.
    # We want the stats AFTER the last known game, to predict the NEXT game.

    # Actually, combined_stats 'AVG_...' is what they had entering that game.
    # To get what they have NOW (after the last game), we need to re-calc rolling on the full history including the last game.

    # Let's re-use combined_stats.
    # We need to sort by date and take the last window games to avg.

    latest_stats = {}
    teams = combined_stats['TEAM'].unique()

    print("Calculating latest stats for current predictions...")
    for team in teams:
        team_games = combined_stats[combined_stats['TEAM'] == team].sort_values('GAME_DATE')
        if len(team_games) < 5: # Skip teams with very few games
            continue

        # Get last 10 games
        window_size = 10
        last_window = team_games.tail(window_size)

        # Core stats
        avg_off_rtg = last_window['OFF_RTG'].mean()
        avg_def_rtg = last_window['DEF_RTG'].mean()
        avg_pace = last_window['PACE'].mean()
        avg_tov = last_window['TOV'].mean()
        avg_reb = last_window['REB'].mean()

        # NEW: Additional stats for 10-feature spread model
        avg_efg = last_window['EFG'].mean() if 'EFG' in last_window.columns else 0.52
        avg_oreb = last_window['OREB'].mean() if 'OREB' in last_window.columns else 10
        avg_fta = last_window['FTA'].mean() if 'FTA' in last_window.columns else 20
        avg_fga = last_window['FGA'].mean() if 'FGA' in last_window.columns else 85
        off_rtg_std = last_window['OFF_RTG'].std() if len(last_window) > 1 else 8
        pace_std = last_window['PACE'].std() if len(last_window) > 1 else 4

        last_game_date = team_games.iloc[-1]['GAME_DATE']

        latest_stats[team] = {
            'AVG_OFF_RTG': avg_off_rtg,
            'AVG_DEF_RTG': avg_def_rtg,
            'AVG_PACE': avg_pace,
            'AVG_TOV': avg_tov,
            'AVG_REB': avg_reb,
            'LAST_GAME_DATE': str(last_game_date.date()),
            # NEW fields for spread model
            'AVG_EFG': avg_efg,
            'AVG_OREB': avg_oreb,
            'AVG_FTA': avg_fta,
            'AVG_FGA': avg_fga,
            'OFF_RTG_STD': off_rtg_std,
            'PACE_STD': pace_std,
            'ATS_STREAK': 2.5  # Default neutral, would need historical data to calculate
        }

    import json
    with open('data/processed/nba/latest_nba_stats.json', 'w') as f:
        json.dump(latest_stats, f, indent=4)
    print("Saved latest team stats to data/processed/nba/latest_nba_stats.json")

if __name__ == "__main__":
    fetch_nba_data()
