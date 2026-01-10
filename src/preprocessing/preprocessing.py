import pandas as pd
import numpy as np
import os
import re

def load_flattened_data(filepath):
    """
    Loads a CSV with multi-level headers and flattens them.
    Assumes the first 3 rows contain header information.
    """
    try:
        # We'll read with header=[0, 1] to capture the stats hierarchy
        df = pd.read_csv(filepath, header=[0, 1])

        # Let's inspect the columns after loading
        new_columns = []
        for col in df.columns:
            c0, c1 = col
            if "Unnamed" in str(c0):
                c0 = ""
            if "Unnamed" in str(c1):
                c1 = ""

            if c0 and c1:
                new_columns.append(f"{c0}_{c1}")
            elif c1:
                new_columns.append(c1)
            elif c0:
                new_columns.append(c0)
            else:
                new_columns.append("Unknown")

        df.columns = new_columns

        # Check if we found and handled the metadata row
        metadata_found = False
        first_row = df.iloc[0]
        if 'league' in first_row.values or 'season' in first_row.values:
            # Rename columns based on this row for the initial columns
            mapping = {}
            for i, val in enumerate(first_row):
                if isinstance(val, str) and val in ['league', 'season', 'game', 'team', 'player', 'date', 'opponent']:
                    df.columns.values[i] = val

            # Drop the metadata row
            df = df.iloc[1:]
            metadata_found = True

        # Explicitly rename the first 5 columns ONLY if metadata row was not found
        # This handles the 'fixed' player_summary_stats.csv which lost the metadata row
        if not metadata_found and len(df.columns) >= 5:
            # Check if it looks like player stats (has 'player' column implied or 5th column)
            # Or just assume it's the fixed file structure: league, season, game, team, player
            # But team stats has: league, season, team, game, date
            # We can check the 3rd column (index 2). If it looks like a date/game string, it's game. If it looks like a team name, it's team.
            # But that's hard to check on empty/header.
            # Let's check the filename or context? load_flattened_data doesn't know filename.
            # We can pass filename or type.
            # Or we can check if column 4 is 'date' (from header).
            # In team stats, col 4 is 'date'. In player stats, col 4 is 'player' (Unnamed).

            # If col 4 name is "date", then it's likely team stats and we shouldn't rename it to player.
            col4_name = df.columns[4]
            if "date" not in str(col4_name).lower():
                 # This is player stats.
                 # Check if we need to rename ALL columns because they are corrupted
                 # We check if column count matches expected (36 or 37)
                 # Or if any column contains "Performance.1"
                 if len(df.columns) in [36, 37] or any("Performance.1" in str(c) for c in df.columns):
                     # Hardcode correct column names
                     new_cols = [
                         'league', 'season', 'game', 'team', 'player',
                         'jersey_number', 'nation', 'pos', 'age', 'min',
                         'Performance_Gls', 'Performance_Ast', 'Performance_PK', 'Performance_PKatt',
                         'Performance_Sh', 'Performance_SoT', 'Performance_CrdY', 'Performance_CrdR',
                         'Performance_Touches', 'Performance_Tkl', 'Performance_Int', 'Performance_Blocks',
                         'Expected_xG', 'Expected_npxG', 'Expected_xAG',
                         'SCA_SCA', 'SCA_GCA',
                         'Passes_Cmp', 'Passes_Att', 'Passes_Cmp%', 'Passes_PrgP',
                         'Carries_Carries', 'Carries_PrgC',
                         'Take-Ons_Att', 'Take-Ons_Succ',
                         'game_id'
                     ]
                     # Check length
                     if len(df.columns) == len(new_cols):
                         df.columns = new_cols
                     elif len(df.columns) == len(new_cols) + 1:
                         # Maybe extra column?
                         df.columns = new_cols + ['extra']
                     else:
                         # Fallback to just renaming index cols
                         df.columns.values[0] = 'league'
                         df.columns.values[1] = 'season'
                         df.columns.values[2] = 'game'
                         df.columns.values[3] = 'team'
                         df.columns.values[4] = 'player'
                 else:
                     df.columns.values[0] = 'league'
                     df.columns.values[1] = 'season'
                     df.columns.values[2] = 'game'
                     df.columns.values[3] = 'team'
                     df.columns.values[4] = 'player'

        # Clean up column names
        df.columns = [c.strip() for c in df.columns]

        return df
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None

def extract_game_id(url):
    if pd.isna(url):
        return None
    match = re.search(r'/matches/([a-z0-9]+)/', url)
    return match.group(1) if match else None

def preprocess_data():
    print("Loading data...")

    # Determine project root
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(base_dir, "data", "raw")

    def aggregate_csvs(pattern, name):
        import glob
        files = glob.glob(os.path.join(raw_dir, "**", pattern), recursive=True)
        print(f"Found {len(files)} files for {name}: {files}")
        dfs = []
        for f in files:
            df = load_flattened_data(f)
            if df is not None and not df.empty:
                dfs.append(df)
        if not dfs:
            return None
        return pd.concat(dfs, ignore_index=True)

    player_df = aggregate_csvs("player_summary_stats*.csv", "Player Stats")
    team_df = aggregate_csvs("team_possession_stats.csv", "Team Possession")

    if player_df is None or team_df is None:
        print(f"Failed to load data. Player DF: {player_df is None}, Team DF: {team_df is None}")
        return

    print(f"Player Stats Shape: {player_df.shape}")
    print(f"Player Stats Columns: {player_df.columns.tolist()}")
    print(f"Team Stats Shape: {team_df.shape}")

    # --- 1. Data Cleaning & Preparation ---

    # Fix game_id in team_df if missing, extract from match_report
    if 'match_report' in team_df.columns:
        team_df['game_id'] = team_df['match_report'].apply(extract_game_id)

    # Ensure game_id is present in both
    if 'game_id' not in player_df.columns:
        # Try to find it (it was seen in the view_file output at the end)
        # It might be named differently or was the last column
        pass

    # Convert numeric columns
    cols_to_numeric_player = ['min', 'Performance_Sh', 'Performance_Gls', 'Expected_xG', 'Performance_Tkl', 'Performance_Int', 'Performance_Blocks']
    for col in cols_to_numeric_player:
        if col in player_df.columns:
            player_df[col] = pd.to_numeric(player_df[col], errors='coerce').fillna(0)

    cols_to_numeric_team = ['Poss', 'GF', 'GA', 'Touches_Def Pen', 'Touches_Att Pen'] # Add others as needed
    for col in cols_to_numeric_team:
        if col in team_df.columns:
            team_df[col] = pd.to_numeric(team_df[col], errors='coerce').fillna(0)

    # Filter out rows that are just headers repeated (if any)
    player_df = player_df[player_df['player'] != 'player']
    team_df = team_df[team_df['team'] != 'team']

    # Merge Date into Player DF if not present
    if 'date' not in player_df.columns:
        # Try to extract from 'game' column: "2025-08-15 Girona-Rayo Vallecano"
        if 'game' in player_df.columns:
            player_df['date'] = player_df['game'].str.split(' ').str[0]
        elif 'game_id' in player_df.columns and 'game_id' in team_df.columns and 'date' in team_df.columns:
             date_map = team_df[['game_id', 'date']].drop_duplicates().set_index('game_id')['date']
             player_df['date'] = player_df['game_id'].map(date_map)

    # Ensure team_df has date too
    if 'date' not in team_df.columns:
        if 'game' in team_df.columns:
            team_df['date'] = team_df['game'].str.split(' ').str[0]

    player_df['date'] = pd.to_datetime(player_df['date'])
    team_df['date'] = pd.to_datetime(team_df['date'])

    # Sort
    player_df = player_df.sort_values(['player', 'date'])
    team_df = team_df.sort_values(['team', 'date'])

    # --- 2. Feature Engineering ---

    # Feature 1: Average Shots per 90 Minutes (Last 5 Matches)
    player_df['Shots_per_90'] = np.where(player_df['min'] > 0, (player_df['Performance_Sh'] / player_df['min']) * 90, 0)
    # Group by player AND season to isolate stats
    player_df['Avg_Shots_per_90_L5'] = player_df.groupby(['player', 'season'])['Shots_per_90'].transform(lambda x: x.shift(1).rolling(window=5, min_periods=1).mean())

    # Feature 2: Position (Categorical)
    # Already exists as 'pos'

    # Feature 3: Role/Starter (Binary)
    player_df['Is_Starter'] = (player_df['min'] > 45).astype(int) # Proxy for starter

    # Feature 4: Team xG (Recent Average)
    # Calculate Team xG per match first
    team_xg_per_match = player_df.groupby(['team', 'date', 'season'])['Expected_xG'].sum().reset_index()
    team_xg_per_match = team_xg_per_match.sort_values(['team', 'date'])
    team_xg_per_match['Team_xG_Avg_L5'] = team_xg_per_match.groupby(['team', 'season'])['Expected_xG'].transform(lambda x: x.shift(1).rolling(window=5, min_periods=1).mean())

    # Merge back
    player_df = pd.merge(player_df, team_xg_per_match[['team', 'date', 'Team_xG_Avg_L5']], on=['team', 'date'], how='left')

    # Feature 5: Team Possession (Recent Average)
    # Calculate rolling possession for each team
    # Ensure team_df has season column. It should if loaded correctly, but let's check.
    # If not, we merge it from player_df or schedule?
    # Actually, team_df comes from read_team_match_stats which usually has season.
    if 'season' not in team_df.columns:
        # Try to infer from date or merge
        pass # Assuming it's there for now as soccerdata usually provides it.

    if 'season' in team_df.columns:
         team_df['Team_Poss_Avg_L5'] = team_df.groupby(['team', 'season'])['Poss'].transform(lambda x: x.shift(1).rolling(window=5, min_periods=1).mean())
    else:
         # Fallback if season missing in team_df (unlikely with recent fetch)
         team_df['Team_Poss_Avg_L5'] = team_df.groupby('team')['Poss'].transform(lambda x: x.shift(1).rolling(window=5, min_periods=1).mean())

    # Merge back to player_df
    # We need to match on team and date (or game_id)
    # Note: team_df has one row per team per match.
    player_df = pd.merge(player_df, team_df[['team', 'date', 'Team_Poss_Avg_L5', 'opponent', 'venue']], on=['team', 'date'], how='left')

    # Feature 6, 7, 8: Opponent Features
    # We need stats of the *opponent* team.
    # We have 'opponent' column in player_df now (from team_df merge).
    # We need to find the opponent's stats for those matches.

    # Calculate Opponent Stats (Rolling) on the team_df first
    # Opponent Defensive Strength: Goals Conceded (GA)
    if 'season' in team_df.columns:
        team_df['GA_Avg_L5'] = team_df.groupby(['team', 'season'])['GA'].transform(lambda x: x.shift(1).rolling(window=5, min_periods=1).mean())
    else:
        team_df['GA_Avg_L5'] = team_df.groupby('team')['GA'].transform(lambda x: x.shift(1).rolling(window=5, min_periods=1).mean())

    # Opponent Pressing: We need defensive actions from player stats aggregated to team
    # Sum Tkl + Int + Blocks for each team-match
    team_def_actions = player_df.groupby(['team', 'date', 'season'])[['Performance_Tkl', 'Performance_Int', 'Performance_Blocks']].sum().reset_index()
    team_def_actions['Def_Actions'] = team_def_actions['Performance_Tkl'] + team_def_actions['Performance_Int'] + team_def_actions['Performance_Blocks']
    team_def_actions = team_def_actions.sort_values(['team', 'date'])
    team_def_actions['Def_Actions_Avg_L5'] = team_def_actions.groupby(['team', 'season'])['Def_Actions'].transform(lambda x: x.shift(1).rolling(window=5, min_periods=1).mean())

    # Merge Def Actions into a lookup df
    team_stats_lookup = pd.merge(team_df[['team', 'date', 'GA_Avg_L5']], team_def_actions[['team', 'date', 'Def_Actions_Avg_L5']], on=['team', 'date'], how='left')

    # Now merge this into player_df, but matching player_df['opponent'] to team_stats_lookup['team']
    # And we need to match the date.
    # Note: The date is the same for both teams in a match.

    # Rename columns for merging
    team_stats_lookup = team_stats_lookup.rename(columns={
        'team': 'opponent_lookup',
        'GA_Avg_L5': 'Opponent_GA_Avg_L5',
        'Def_Actions_Avg_L5': 'Opponent_Pressing_Avg_L5'
    })

    player_df = pd.merge(player_df, team_stats_lookup, left_on=['opponent', 'date'], right_on=['opponent_lookup', 'date'], how='left')

    # Feature 8: Opponent Home/Away Defensive Record
    # This is complex to calculate strictly as "Opponent's record at this venue".
    # For simplicity, we'll use the 'venue' (Home/Away) of the player as a feature,
    # and the general Opponent GA Avg. The model can learn the interaction.
    player_df['Is_Home'] = (player_df['venue'] == 'Home').astype(int)

    # Feature 9: Is Penalty Taker
    # Check if player has attempted any penalties in the current season up to that point?
    # Or just if they are a penalty taker generally in that season.
    # Let's calculate total PK attempts per player per season.
    player_season_pk = player_df.groupby(['player', 'season'])['Performance_PKatt'].transform('sum')
    # If they have taken at least 1 penalty in the season, mark as penalty taker
    player_df['Is_Penalty_Taker'] = (player_season_pk > 0).astype(int)


    # Feature 9: Official Lineup (Binary) -> Is_Starter (Calculated above)

    # --- 3. Final Cleanup and Saving ---

    # Select final features and target
    features = [
        'Avg_Shots_per_90_L5',
        'pos', # Categorical
        'Is_Starter',
        'Team_xG_Avg_L5',
        'Team_Poss_Avg_L5',
        'Opponent_GA_Avg_L5',
        'Opponent_Pressing_Avg_L5',
        'Opponent_GA_Avg_L5',
        'Opponent_Pressing_Avg_L5',
        'Is_Home',
        'Is_Penalty_Taker',
        'league', # league
        # Target
        'Performance_Sh'
    ]

    # Drop rows with NaN in critical features (due to rolling windows/shift)
    # For the first few matches, these will be NaN. We can drop them or fill them.
    # Dropping is safer for training.
    final_df = player_df.dropna(subset=['Avg_Shots_per_90_L5', 'Team_xG_Avg_L5', 'league'])

    # Save
    output_dir = os.path.join(base_dir, "data", "processed")
    os.makedirs(output_dir, exist_ok=True)
    # Standardize League Names
    league_map = {
        'FRA-Ligue 1': 'FRA_Ligue_1',
        'ESP-La Liga': 'ESP_La_Liga',
        'GER-Bundesliga': 'GER_Bundesliga',
        'ENG-Premier League': 'ENG_Premier_League',
        'ITA-Serie A': 'ITA_Serie_A'
    }
    final_df['league'] = final_df['league'].replace(league_map)

    # Drop Duplicates
    before_dedup = len(final_df)
    final_df = final_df.drop_duplicates()
    print(f"Dropped {before_dedup - len(final_df)} duplicate rows.")

    # Save processed data
    output_path = os.path.join(base_dir, "data", "processed", "training_data.csv")
    final_df.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}. Rows: {len(final_df)}")
    print(f"Columns: {final_df.columns.tolist()}")

if __name__ == "__main__":
    preprocess_data()
