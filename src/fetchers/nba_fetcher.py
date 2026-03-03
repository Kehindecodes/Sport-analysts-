import pandas as pd
import numpy as np
import time
from nba_api.stats.endpoints import leaguegamelog
from nba_api.stats.library.parameters import SeasonAll

# Define seasons: Current (2025-26) + Last 3 (2024-25, 2023-24, 2022-23)
# Note: Adjust seasons based on current date Dec 2025. 2025-26 is current.
SEASONS = ['2024-25', '2025-26']

def calculate_possessions(row):
    # Standard possession formula: 0.96 * (FGA + 0.44*FTA - ORB + TOV)
    return 0.96 * (row['FGA'] + 0.44 * row['FTA'] - row['OREB'] + row['TOV'])

def fetch_nba_data():
    print(f"Fetching data for seasons: {SEASONS}")
    all_games = []

    for season in SEASONS:
        print(f"Fetching {season}...")
        success = False
        for attempt in range(5):
            try:
                # Fetch regular season games with 180s timeout
                log = leaguegamelog.LeagueGameLog(season=season, player_or_team_abbreviation='T', timeout=180)
                df = log.get_data_frames()[0]
                df['SEASON_ID'] = season
                all_games.append(df)

                # Save raw season data as safety net
                raw_path = f'src/data/processed/nba/raw_games_{season}.csv'
                df.to_csv(raw_path, index=False)
                print(f"  Successfully fetched and saved raw data for {season} to {raw_path}")

                time.sleep(5) # Cooldown
                success = True
                break
            except Exception as e:
                backoff = 10 * (attempt + 1)
                print(f"  Error fetching {season} (Attempt {attempt+1}): {e}. Retrying in {backoff}s...")
                time.sleep(backoff)
        if not success:
            print(f"  FAILED to fetch {season} after 5 attempts. Moving on...")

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

def calculate_rolling_stats(combined_stats, window=10, alpha=0.2):
    """
    Calculates rolling averages and EMAs for team stats.
    Shift(1) is used to ensure we predict using only PRE-GAME knowledge.
    """
    # 1. Simple Moving Averages (Original)
    combined_stats['AVG_OFF_RTG'] = combined_stats.groupby('TEAM')['OFF_RTG'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    combined_stats['AVG_DEF_RTG'] = combined_stats.groupby('TEAM')['DEF_RTG'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    combined_stats['AVG_PACE'] = combined_stats.groupby('TEAM')['PACE'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    combined_stats['AVG_TOV'] = combined_stats.groupby('TEAM')['TOV'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    combined_stats['AVG_REB'] = combined_stats.groupby('TEAM')['REB'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())

    # 2. Exponential Moving Averages (EMA) - BETTER FOR RECENT FORM
    combined_stats['EMA_OFF_RTG'] = combined_stats.groupby('TEAM')['OFF_RTG'].transform(lambda x: x.shift(1).ewm(alpha=alpha, min_periods=1).mean())
    combined_stats['EMA_DEF_RTG'] = combined_stats.groupby('TEAM')['DEF_RTG'].transform(lambda x: x.shift(1).ewm(alpha=alpha, min_periods=1).mean())
    combined_stats['EMA_PACE'] = combined_stats.groupby('TEAM')['PACE'].transform(lambda x: x.shift(1).ewm(alpha=alpha, min_periods=1).mean())

    # 3. Venue-Specific Splits (Home Form at Home / Away Form on Road)
    # We group by Team AND is_home_side
    combined_stats['VENUE_AVG_OFF_RTG'] = combined_stats.groupby(['TEAM', 'IS_HOME_SIDE'])['OFF_RTG'].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    combined_stats['VENUE_AVG_DEF_RTG'] = combined_stats.groupby(['TEAM', 'IS_HOME_SIDE'])['DEF_RTG'].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())

    # 4. Strength of Schedule (SOS) Adjustment Framework
    # First, get season-to-date (cumulative) ratings for EVERY team to use as "strength" reference
    combined_stats['SEASON_OFF_RTG_CUM'] = combined_stats.groupby(['TEAM', 'SEASON_ID' if 'SEASON_ID' in combined_stats.columns else 'TEAM'])['OFF_RTG'].transform(lambda x: x.shift(1).expanding().mean())
    combined_stats['SEASON_DEF_RTG_CUM'] = combined_stats.groupby(['TEAM', 'SEASON_ID' if 'SEASON_ID' in combined_stats.columns else 'TEAM'])['DEF_RTG'].transform(lambda x: x.shift(1).expanding().mean())

    # Fill NaNs for season start
    combined_stats['SEASON_OFF_RTG_CUM'] = combined_stats['SEASON_OFF_RTG_CUM'].fillna(110)
    combined_stats['SEASON_DEF_RTG_CUM'] = combined_stats['SEASON_DEF_RTG_CUM'].fillna(110)

    # 5. Other Metrics
    combined_stats['WIN_STREAK'] = combined_stats.groupby('TEAM')['WIN'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).sum())
    combined_stats['AVG_MARGIN'] = combined_stats.groupby('TEAM')['MARGIN'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())

    # Volatility
    combined_stats['OFF_RTG_STD'] = combined_stats.groupby('TEAM')['OFF_RTG'].transform(lambda x: x.shift(1).rolling(window, min_periods=3).std())
    combined_stats['PACE_STD'] = combined_stats.groupby('TEAM')['PACE'].transform(lambda x: x.shift(1).rolling(window, min_periods=3).std())

    # 5. The "Four Factors" (EMA version)
    combined_stats['EMA_EFG'] = combined_stats.groupby('TEAM')['EFG'].transform(lambda x: x.shift(1).ewm(alpha=alpha, min_periods=1).mean())
    # TOV% proxy: TOV / POSS
    combined_stats['TOV_PROX'] = combined_stats['TOV'] / (combined_stats['PACE'] if 'PACE' in combined_stats.columns else 100)
    combined_stats['EMA_TOV'] = combined_stats.groupby('TEAM')['TOV_PROX'].transform(lambda x: x.shift(1).ewm(alpha=alpha, min_periods=1).mean())
    # ORB% proxy: OREB / (OREB + OPP_DREB) - using simple REB for now if not available
    combined_stats['EMA_REB'] = combined_stats.groupby('TEAM')['REB'].transform(lambda x: x.shift(1).ewm(alpha=alpha, min_periods=1).mean())
    # FT Rate proxy: FTA / FGA
    combined_stats['FT_RATE'] = combined_stats['FTA'] / (combined_stats['FGA'].replace(0, 1))
    combined_stats['EMA_FT_RATE'] = combined_stats.groupby('TEAM')['FT_RATE'].transform(lambda x: x.shift(1).ewm(alpha=alpha, min_periods=1).mean())

    # 6. Basic Averages (Rolling)
    combined_stats['AVG_PTS'] = combined_stats.groupby('TEAM')['PTS'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    combined_stats['AVG_OPP_PTS'] = combined_stats.groupby('TEAM')['OPP_PTS'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())

    # Rest Days
    combined_stats['PREV_GAME_DATE'] = combined_stats.groupby('TEAM')['GAME_DATE'].shift(1)
    combined_stats['REST_DAYS'] = (combined_stats['GAME_DATE'] - combined_stats['PREV_GAME_DATE']).dt.days
    combined_stats['REST_DAYS'] = combined_stats['REST_DAYS'].fillna(3)
    combined_stats.loc[combined_stats['REST_DAYS'] > 7, 'REST_DAYS'] = 7
    combined_stats['IS_B2B'] = (combined_stats['REST_DAYS'] == 1).astype(int)

    return combined_stats

def create_model_data(game_df, combined_stats):
    """
    Merges rolling stats back to game data and calculates differentials.
    Now includes new features: win streaks, margin avgs, volatility, OREB/DREB, B2B.
    """
    # Columns to merge for home team
    home_cols = ['GAME_DATE', 'HOME_TEAM', 'HOME_EMA_OFF_RTG', 'HOME_EMA_DEF_RTG', 'HOME_EMA_PACE', 'HOME_VENUE_OFF_RTG',
                 'HOME_VENUE_DEF_RTG', 'HOME_SEASON_STRENGTH', 'HOME_REST', 'HOME_AVG_MARGIN',
                 'HOME_OFF_RTG_STD', 'HOME_PACE_STD', 'HOME_AVG_PTS', 'HOME_AVG_OPP_PTS',
                 'HOME_EMA_EFG', 'HOME_EMA_TOV', 'HOME_EMA_REB', 'HOME_EMA_FT_RATE',
                 'HOME_IS_B2B']

    # Columns to merge for away team
    away_cols = ['GAME_DATE', 'AWAY_TEAM', 'AWAY_EMA_OFF_RTG', 'AWAY_EMA_DEF_RTG', 'AWAY_EMA_PACE', 'AWAY_VENUE_OFF_RTG',
                 'AWAY_VENUE_DEF_RTG', 'AWAY_SEASON_STRENGTH', 'AWAY_REST', 'AWAY_AVG_MARGIN',
                 'AWAY_OFF_RTG_STD', 'AWAY_PACE_STD', 'AWAY_AVG_PTS', 'AWAY_AVG_OPP_PTS',
                 'AWAY_EMA_EFG', 'AWAY_EMA_TOV', 'AWAY_EMA_REB', 'AWAY_EMA_FT_RATE',
                 'AWAY_IS_B2B']

    # Prepare Home Stats for Merge
    h_stats = combined_stats[combined_stats['IS_HOME_TEAM'] == 1].rename(columns={
        'TEAM': 'HOME_TEAM',
        'EMA_OFF_RTG': 'HOME_EMA_OFF_RTG',
        'EMA_DEF_RTG': 'HOME_EMA_DEF_RTG',
        'EMA_PACE': 'HOME_EMA_PACE',
        'VENUE_AVG_OFF_RTG': 'HOME_VENUE_OFF_RTG',
        'VENUE_AVG_DEF_RTG': 'HOME_VENUE_DEF_RTG',
        'SEASON_OFF_RTG_CUM': 'HOME_SEASON_STRENGTH',
        'REST_DAYS': 'HOME_REST',
        'AVG_MARGIN': 'HOME_AVG_MARGIN',
        'OFF_RTG_STD': 'HOME_OFF_RTG_STD',
        'PACE_STD': 'HOME_PACE_STD',
        'AVG_PTS': 'HOME_AVG_PTS',
        'AVG_OPP_PTS': 'HOME_AVG_OPP_PTS',
        'IS_B2B': 'HOME_IS_B2B',
        'EMA_EFG': 'HOME_EMA_EFG',
        'EMA_TOV': 'HOME_EMA_TOV',
        'EMA_REB': 'HOME_EMA_REB',
        'EMA_FT_RATE': 'HOME_EMA_FT_RATE'
    })

    # Prepare Away Stats for Merge
    a_stats = combined_stats[combined_stats['IS_HOME_TEAM'] == 0].rename(columns={
        'TEAM': 'AWAY_TEAM',
        'EMA_OFF_RTG': 'AWAY_EMA_OFF_RTG',
        'EMA_DEF_RTG': 'AWAY_EMA_DEF_RTG',
        'EMA_PACE': 'AWAY_EMA_PACE',
        'VENUE_AVG_OFF_RTG': 'AWAY_VENUE_OFF_RTG',
        'VENUE_AVG_DEF_RTG': 'AWAY_VENUE_DEF_RTG',
        'SEASON_OFF_RTG_CUM': 'AWAY_SEASON_STRENGTH',
        'REST_DAYS': 'AWAY_REST',
        'AVG_MARGIN': 'AWAY_AVG_MARGIN',
        'OFF_RTG_STD': 'AWAY_OFF_RTG_STD',
        'PACE_STD': 'AWAY_PACE_STD',
        'AVG_PTS': 'AWAY_AVG_PTS',
        'AVG_OPP_PTS': 'AWAY_AVG_OPP_PTS',
        'IS_B2B': 'AWAY_IS_B2B',
        'EMA_EFG': 'AWAY_EMA_EFG',
        'EMA_TOV': 'AWAY_EMA_TOV',
        'EMA_REB': 'AWAY_EMA_REB',
        'EMA_FT_RATE': 'AWAY_EMA_FT_RATE'
    })

    # Whitelist of base match info to keep
    base_cols = ['GAME_ID', 'GAME_DATE', 'SEASON_ID', 'HOME_TEAM_ID', 'HOME_TEAM', 'AWAY_TEAM_ID', 'AWAY_TEAM',
                 'HOME_PTS', 'AWAY_PTS', 'HOME_OFF_RTG', 'AWAY_OFF_RTG', 'HOME_DEF_RTG', 'AWAY_DEF_RTG',
                 'HOME_POSS', 'AWAY_POSS', 'GAME_POSS', 'PACE', 'HOME_EFG', 'AWAY_EFG',
                 'HOME_TOV', 'AWAY_TOV', 'HOME_REB', 'AWAY_REB', 'HOME_OREB', 'AWAY_OREB',
                 'HOME_DREB', 'AWAY_DREB', 'HOME_FTA', 'AWAY_FTA', 'HOME_FGA', 'AWAY_FGA']

    # Drop EVERYTHING else to avoid merge collisions or stale features
    cols_to_drop = [c for c in game_df.columns if c not in base_cols]
    game_df_clean = game_df.drop(columns=cols_to_drop)

    # Merge into final dataset
    final_df = pd.merge(game_df_clean, h_stats[home_cols], on=['GAME_DATE', 'HOME_TEAM'])
    final_df = pd.merge(final_df, a_stats[away_cols], on=['GAME_DATE', 'AWAY_TEAM'])

    # 1. EMA Differentials (Form)
    final_df['EMA_Off_Rtg_Diff'] = final_df['HOME_EMA_OFF_RTG'] - final_df['AWAY_EMA_DEF_RTG']
    final_df['EMA_Def_Rtg_Diff'] = final_df['HOME_EMA_DEF_RTG'] - final_df['AWAY_EMA_OFF_RTG']
    final_df['Net_Form_Diff'] = final_df['EMA_Off_Rtg_Diff'] - final_df['EMA_Def_Rtg_Diff']

    # 2. Venue Adjustments
    final_df['Venue_Off_Rtg_Diff'] = final_df['HOME_VENUE_OFF_RTG'] - final_df['AWAY_VENUE_DEF_RTG']
    final_df['Venue_Def_Rtg_Diff'] = final_df['HOME_VENUE_DEF_RTG'] - final_df['AWAY_VENUE_OFF_RTG']

    # 3. Strength of Schedule (SOS) Adjusted Ratings
    # If Home team is playing a strong Away team, their Off_Rtg is more impressive
    league_avg_rtg = 110 # NBA constant
    final_df['Home_SOS_Adj_Off'] = final_df['HOME_EMA_OFF_RTG'] + (final_df['AWAY_SEASON_STRENGTH'] - league_avg_rtg)
    final_df['Away_SOS_Adj_Off'] = final_df['AWAY_EMA_OFF_RTG'] + (final_df['HOME_SEASON_STRENGTH'] - league_avg_rtg)
    final_df['SOS_Adj_Diff'] = final_df['Home_SOS_Adj_Off'] - final_df['Away_SOS_Adj_Off']

    # 4. Contextual Features
    final_df['Rest_Diff'] = final_df['HOME_REST'] - final_df['AWAY_REST']
    final_df['B2B_Combined'] = final_df['HOME_IS_B2B'] + final_df['AWAY_IS_B2B']
    final_df['EMA_EFG_Diff'] = final_df['HOME_EMA_EFG'] - final_df['AWAY_EMA_EFG']
    final_df['EMA_TOV_Diff'] = final_df['HOME_EMA_TOV'] - final_df['AWAY_EMA_TOV']
    final_df['EMA_REB_Diff'] = final_df['HOME_EMA_REB'] - final_df['AWAY_EMA_REB']
    final_df['EMA_FT_Rate_Diff'] = final_df['HOME_EMA_FT_RATE'] - final_df['AWAY_EMA_FT_RATE']
    final_df['Form_Volatility'] = final_df['HOME_OFF_RTG_STD'] + final_df['AWAY_OFF_RTG_STD']

    # =========================================================
    # SYNTHETIC ATS (Against The Spread) CALCULATION
    # =========================================================
    # 1. Calculate Expected Margin using pre-game Net Rating difference (EMA based)
    final_df['Expected_Margin'] = final_df['Net_Form_Diff']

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
    # 5. Totals Model Features (Improved)
    final_df['Pace_Proj'] = final_df['HOME_EMA_PACE'] if 'HOME_EMA_PACE' in final_df.columns else 100
    final_df['Total_PTS_Proj'] = final_df['HOME_AVG_PTS'] + final_df['AWAY_AVG_PTS']
    final_df['Pace_Volatility'] = final_df['HOME_PACE_STD'] + (final_df['AWAY_PACE_STD'] if 'AWAY_PACE_STD' in final_df.columns else 0)

    # Performance targets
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
    final_df.to_csv('src/data/processed/nba/nba_data.csv', index=False)
    print("Saved to src/data/processed/nba/nba_data.csv")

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

    print("Calculating latest stats with EMA and Venue adjustments...")
    for team in teams:
        team_games = combined_stats[combined_stats['TEAM'] == team].sort_values('GAME_DATE')
        if len(team_games) < 5:
            continue

        # Global form (EMA)
        latest_ema_off = team_games['OFF_RTG'].ewm(alpha=0.2).mean().iloc[-1]
        latest_ema_def = team_games['DEF_RTG'].ewm(alpha=0.2).mean().iloc[-1]

        # Venue-specific form
        home_games = team_games[team_games['IS_HOME_SIDE'] == 1]
        away_games = team_games[team_games['IS_HOME_SIDE'] == 0]

        latest_home_off = home_games['OFF_RTG'].tail(5).mean() if not home_games.empty else latest_ema_off
        latest_away_off = away_games['OFF_RTG'].tail(5).mean() if not away_games.empty else latest_ema_off
        latest_home_def = home_games['DEF_RTG'].tail(5).mean() if not home_games.empty else latest_ema_def
        latest_away_def = away_games['DEF_RTG'].tail(5).mean() if not away_games.empty else latest_ema_def

        # Cumulative season strength
        latest_strength = team_games['OFF_RTG'].mean()

        latest_stats[team] = {
            'EMA_OFF_RTG': latest_ema_off,
            'EMA_DEF_RTG': latest_ema_def,
            'HOME_OFF_RTG': latest_home_off,
            'AWAY_OFF_RTG': latest_away_off,
            'HOME_DEF_RTG': latest_home_def,
            'AWAY_DEF_RTG': latest_away_def,
            'SEASON_STRENGTH': latest_strength,
            'AVG_PTS': team_games['PTS'].tail(10).mean(),
            'AVG_OPP_PTS': team_games['OPP_PTS'].tail(10).mean(),
            'AVG_EFG': team_games['EFG'].tail(10).mean(),
            'OFF_RTG_STD': team_games['OFF_RTG'].tail(10).std(),
            'LAST_GAME_DATE': str(team_games.iloc[-1]['GAME_DATE'].date())
        }

    import json
    with open('src/data/processed/nba/latest_nba_stats.json', 'w') as f:
        json.dump(latest_stats, f, indent=4)
    print("Saved latest team stats to src/data/processed/nba/latest_nba_stats.json")

if __name__ == "__main__":
    fetch_nba_data()
