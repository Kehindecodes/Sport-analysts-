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

    # Preprocessing
    # Convert date
    full_df['GAME_DATE'] = pd.to_datetime(full_df['GAME_DATE'])

    # Sort by date
    full_df = full_df.sort_values('GAME_DATE')

    # Calculate Advanced Stats per team/game
    full_df['POSS'] = full_df.apply(calculate_possessions, axis=1)
    full_df['OFF_RTG'] = 100 * (full_df['PTS'] / full_df['POSS'])

    # We need to pair Home and Away rows to get the Game Context
    # GAME_ID is unique per game, but appears twice (once for Home, once for Away)
    # MATCHUP column contains "vs." for Home and "@" for Away usually

    # Split into Home and Away
    # "vs." usually implies Home team in NBA API conventions for the team in the row
    # e.g. BOS vs. LAL -> BOS is Home. BOS @ LAL -> BOS is Away.

    full_df['IS_HOME'] = full_df['MATCHUP'].str.contains('vs.')

    home_df = full_df[full_df['IS_HOME']].copy()
    away_df = full_df[~full_df['IS_HOME']].copy()

    # Rename columns for join
    home_rename = {
        'TEAM_ID': 'HOME_TEAM_ID', 'TEAM_ABBREVIATION': 'HOME_TEAM',
        'PTS': 'HOME_PTS', 'OFF_RTG': 'HOME_OFF_RTG', 'POSS': 'HOME_POSS',
        'TOV': 'HOME_TOV', 'OREB': 'HOME_OREB', 'DREB': 'HOME_DREB', 'REB': 'HOME_REB'
    }
    away_rename = {
        'TEAM_ID': 'AWAY_TEAM_ID', 'TEAM_ABBREVIATION': 'AWAY_TEAM',
        'PTS': 'AWAY_PTS', 'OFF_RTG': 'AWAY_OFF_RTG', 'POSS': 'AWAY_POSS',
        'TOV': 'AWAY_TOV', 'OREB': 'AWAY_OREB', 'DREB': 'AWAY_DREB', 'REB': 'AWAY_REB'
    }

    home_df = home_df.rename(columns=home_rename)
    away_df = away_df.rename(columns=away_rename)

    # Merge on GAME_ID
    # Also keep Date and Season
    cols_to_keep_home = ['GAME_ID', 'GAME_DATE', 'SEASON_ID'] + list(home_rename.values())
    cols_to_keep_away = ['GAME_ID'] + list(away_rename.values())

    game_df = pd.merge(home_df[cols_to_keep_home], away_df[cols_to_keep_away], on='GAME_ID')

    # Calculate Features

    # Def Rtg for Home is Off Rtg for Away (approx) and vice versa?
    # Actually Def Rtg = 100 * (Opp PTS / POSS)
    # POSS is usually roughly equal for both teams in a game (approx).
    # Let's use game average possessions to be more accurate for Pace
    game_df['GAME_POSS'] = (game_df['HOME_POSS'] + game_df['AWAY_POSS']) / 2
    # Pace = 48 * (Game Possessions / (Minutes/5)). Assuming 48 mins (no OT handling for simplicity or check MIN)
    # We can assume standard 48 min pace for simplicity
    game_df['PACE'] = game_df['GAME_POSS'] # Approx pace per 48 if we assume 48 mins.

    # Calculate Ratings based on Game Possessions
    game_df['HOME_DEF_RTG'] = 100 * (game_df['AWAY_PTS'] / game_df['GAME_POSS'])
    game_df['AWAY_DEF_RTG'] = 100 * (game_df['HOME_PTS'] / game_df['GAME_POSS'])

    # Recalculate Off Rtg using Game Poss to be consistent
    game_df['HOME_OFF_RTG'] = 100 * (game_df['HOME_PTS'] / game_df['GAME_POSS'])
    game_df['AWAY_OFF_RTG'] = 100 * (game_df['AWAY_PTS'] / game_df['GAME_POSS'])

    # Differentials (Rolling averages would be better for prediction, but user script implies instant diffs or maybe pre-game averages)
    # The user script uses 'Pace_Diff', 'Off_Rtg_Diff' as features *for that game*.
    # BUT we can't use the stats FROM the game to predict the game outcome (leakage).
    # We must use stats from *previous* games.

    # So we need to calculate rolling averages for each team entering the match.

    # Let's reconstruct a team-level df for rolling calc
    team_stats = []

    # We need to process rolling stats chronologically
    # Normalize the df back to team-centric for calculation
    # We can use the original full_df but with calculated advanced metrics

    # Re-calculate advanced metrics on full_df correctly with opponent info
    # To do this efficiently, we can use the merged game_df to map opponent stats back

    # Stack home and away back
    # home_side representing the metrics from the perspective of the HOME team
    home_side = game_df[['GAME_DATE', 'HOME_TEAM', 'HOME_OFF_RTG', 'HOME_DEF_RTG', 'PACE', 'HOME_TOV', 'HOME_REB']].copy()
    home_side['IS_HOME_SIDE'] = 1
    home_side['IS_HOME_TEAM'] = 1
    home_side.columns = ['GAME_DATE', 'TEAM', 'OFF_RTG', 'DEF_RTG', 'PACE', 'TOV', 'REB', 'IS_HOME_SIDE', 'IS_HOME_TEAM']

    # away_side representing the metrics from the perspective of the AWAY team
    away_side = game_df[['GAME_DATE', 'AWAY_TEAM', 'AWAY_OFF_RTG', 'AWAY_DEF_RTG', 'PACE', 'AWAY_TOV', 'AWAY_REB']].copy()
    away_side['IS_HOME_SIDE'] = 0 # They are away
    away_side['IS_HOME_TEAM'] = 0
    away_side.columns = ['GAME_DATE', 'TEAM', 'OFF_RTG', 'DEF_RTG', 'PACE', 'TOV', 'REB', 'IS_HOME_SIDE', 'IS_HOME_TEAM']

    combined_stats = pd.concat([home_side, away_side]).sort_values(['TEAM', 'GAME_DATE'])

    # Calculate Rolling Averages (e.g., last 10 games)
    # Shift 1 to ensure we use pre-game stats
    window = 10

    combined_stats['AVG_OFF_RTG'] = combined_stats.groupby('TEAM')['OFF_RTG'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    combined_stats['AVG_DEF_RTG'] = combined_stats.groupby('TEAM')['DEF_RTG'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    combined_stats['AVG_PACE'] = combined_stats.groupby('TEAM')['PACE'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    combined_stats['AVG_TOV'] = combined_stats.groupby('TEAM')['TOV'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    combined_stats['AVG_REB'] = combined_stats.groupby('TEAM')['REB'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())

    # Rest Days
    combined_stats['PREV_GAME_DATE'] = combined_stats.groupby('TEAM')['GAME_DATE'].shift(1)
    combined_stats['REST_DAYS'] = (combined_stats['GAME_DATE'] - combined_stats['PREV_GAME_DATE']).dt.days
    combined_stats['REST_DAYS'] = combined_stats['REST_DAYS'].fillna(3) # Default to 3 days if no prev game
    combined_stats.loc[combined_stats['REST_DAYS'] > 7, 'REST_DAYS'] = 7 # Cap at 7

    # Now merge back to game_df to create differentials
    # We need to keys: GAME_DATE and TEAM.
    # But game_df has HOME_TEAM and AWAY_TEAM.

    # Prepare Home Stats for Merge
    h_stats = combined_stats[combined_stats['IS_HOME_TEAM'] == 1].rename(columns={
        'TEAM': 'HOME_TEAM',
        'AVG_OFF_RTG': 'HOME_AVG_OFF_RTG',
        'AVG_DEF_RTG': 'HOME_AVG_DEF_RTG',
        'AVG_PACE': 'HOME_AVG_PACE',
        'AVG_TOV': 'HOME_AVG_TOV',
        'AVG_REB': 'HOME_AVG_REB',
        'REST_DAYS': 'HOME_REST'
    })

    # Prepare Away Stats for Merge
    a_stats = combined_stats[combined_stats['IS_HOME_TEAM'] == 0].rename(columns={
        'TEAM': 'AWAY_TEAM',
        'AVG_OFF_RTG': 'AWAY_AVG_OFF_RTG',
        'AVG_DEF_RTG': 'AWAY_AVG_DEF_RTG',
        'AVG_PACE': 'AWAY_AVG_PACE',
        'AVG_TOV': 'AWAY_AVG_TOV',
        'AVG_REB': 'AWAY_AVG_REB',
        'REST_DAYS': 'AWAY_REST'
    })

    # Merge into final dataset
    # We join on (GAME_DATE, HOME_TEAM) and (GAME_DATE, AWAY_TEAM)
    final_df = pd.merge(game_df, h_stats[['GAME_DATE', 'HOME_TEAM', 'HOME_AVG_OFF_RTG', 'HOME_AVG_DEF_RTG', 'HOME_AVG_PACE', 'HOME_AVG_TOV', 'HOME_AVG_REB', 'HOME_REST']],
                        on=['GAME_DATE', 'HOME_TEAM'])

    final_df = pd.merge(final_df, a_stats[['GAME_DATE', 'AWAY_TEAM', 'AWAY_AVG_OFF_RTG', 'AWAY_AVG_DEF_RTG', 'AWAY_AVG_PACE', 'AWAY_AVG_TOV', 'AWAY_AVG_REB', 'AWAY_REST']],
                        on=['GAME_DATE', 'AWAY_TEAM'])

    # Calculate Diffs
    final_df['Pace_Diff'] = final_df['HOME_AVG_PACE'] - final_df['AWAY_AVG_PACE']
    # Note: For Off/Def Rtg Diff, we typically match Home Off vs Away Def
    # But user script uses "Off_Rtg_Diff" (Home Off - Away Off?) or (Home Off - Home Def?)
    # User script: "Net_Rtg_Diff' derived from Off and Def (interaction feature)... data['Off_Rtg_Diff'] - data['Def_Rtg_Diff']"
    # This implies input features are relative diffs between teams.
    # Let's assume Off_Rtg_Diff = Home_Off - Away_Off
    # And Def_Rtg_Diff = Home_Def - Away_Def

    final_df['Off_Rtg_Diff'] = final_df['HOME_AVG_OFF_RTG'] - final_df['AWAY_AVG_OFF_RTG']
    final_df['Def_Rtg_Diff'] = final_df['HOME_AVG_DEF_RTG'] - final_df['AWAY_AVG_DEF_RTG']
    final_df['Turnover_Diff'] = final_df['HOME_AVG_TOV'] - final_df['AWAY_AVG_TOV']
    final_df['Rebound_Diff'] = final_df['HOME_AVG_REB'] - final_df['AWAY_AVG_REB']
    final_df['Rest_Diff'] = final_df['HOME_REST'] - final_df['AWAY_REST']
    final_df['Home_Bias'] = 1

    # Target
    final_df['Home_Margin'] = final_df['HOME_PTS'] - final_df['AWAY_PTS']

    # Drop rows with NaN (first few games of season/history)
    final_df = final_df.dropna()

    print(f"Processed {len(final_df)} games.")

    # Save
    final_df.to_csv('data/nba_data.csv', index=False)
    print("Saved to data/nba_data.csv")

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

        # Get last 10 games (or whatever window)
        last_window = team_games.tail(window)

        avg_off_rtg = last_window['OFF_RTG'].mean()
        avg_def_rtg = last_window['DEF_RTG'].mean()
        avg_pace = last_window['PACE'].mean()
        avg_tov = last_window['TOV'].mean()
        avg_reb = last_window['REB'].mean()

        last_game_date = team_games.iloc[-1]['GAME_DATE']

        latest_stats[team] = {
            'AVG_OFF_RTG': avg_off_rtg,
            'AVG_DEF_RTG': avg_def_rtg,
            'AVG_PACE': avg_pace,
            'AVG_TOV': avg_tov,
            'AVG_REB': avg_reb,
            'LAST_GAME_DATE': str(last_game_date.date())
        }

    import json
    with open('data/latest_nba_stats.json', 'w') as f:
        json.dump(latest_stats, f, indent=4)
    print("Saved latest team stats to data/latest_nba_stats.json")

if __name__ == "__main__":
    fetch_nba_data()
