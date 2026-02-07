import pandas as pd
import numpy as np
import os
import re

def load_flattened_data(filepath):
    """
    Loads a CSV with multi-level headers and flattens them.
    """
    try:
        df = pd.read_csv(filepath, header=[0, 1])
        new_columns = []
        for col in df.columns:
            c0, c1 = col
            if "Unnamed" in str(c0): c0 = ""
            if "Unnamed" in str(c1): c1 = ""
            if c0 and c1: new_columns.append(f"{c0}_{c1}")
            elif c1: new_columns.append(c1)
            elif c0: new_columns.append(c0)
            else: new_columns.append("Unknown")
        df.columns = new_columns

        # Handle metadata row if present (row 0 of data)
        metadata_found = False
        if not df.empty:
            first_row = df.iloc[0]
            if 'league' in first_row.values or 'season' in first_row.values:
                mapping = {}
                for i, val in enumerate(first_row):
                    if isinstance(val, str) and val in ['league', 'season', 'game', 'team', 'player', 'date', 'opponent', 'venue']:
                        df.columns.values[i] = val
                df = df.iloc[1:]
                metadata_found = True

        # Explicitly rename ONLY if metadata not found
        if not metadata_found and len(df.columns) >= 5:
             col4_name = df.columns[4]
             if "date" not in str(col4_name).lower():
                 # Player stats
                 if len(df.columns) in [36, 37] or any("Performance.1" in str(c) for c in df.columns):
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
                     if len(df.columns) == len(new_cols):
                         df.columns = new_cols
                     elif len(df.columns) == len(new_cols) + 1:
                         df.columns = new_cols + ['extra']
                     else:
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

        df.columns = [c.strip() for c in df.columns]
        return df
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None

def extract_game_id(url):
    if pd.isna(url): return None
    match = re.search(r'/matches/([a-z0-9]+)/', url)
    return match.group(1) if match else None

def preprocess_passes_data():
    print("Loading data for pass prediction...")
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(base_dir, "data", "raw")

    def aggregate_csvs(pattern, name, keep_cols=None):
        import glob
        files = glob.glob(os.path.join(raw_dir, "**", pattern), recursive=True)
        print(f"Found {len(files)} files for {name}:")
        dfs = []
        for f in files:
            # print(f"  - Loading {f}...") # fast
            df = load_flattened_data(f)
            if df is not None and not df.empty:
                # Filter columns early if specified
                if keep_cols:
                    # Keep cols that exist in df
                    valid_cols = [c for c in keep_cols if c in df.columns]
                    # Also keep essential metadata cols for joining if not in keep_cols
                    essentials = ['league', 'season', 'game', 'team', 'player', 'date', 'opponent', 'venue', 'game_id']
                    valid_cols = list(set(valid_cols + [c for c in essentials if c in df.columns]))
                    df = df[valid_cols]

                dfs.append(df)

        if not dfs:
            print(f"No data found for {name}.")
            return None

        combined = pd.concat(dfs, ignore_index=True)

        # Deduplicate
        before = len(combined)
        # combined = combined.drop_duplicates() # Expensive?
        # Subset dedup might be faster?
        subset_cols = ['team', 'player', 'date'] if 'player' in combined.columns else ['team', 'date']
        subset_cols = [c for c in subset_cols if c in combined.columns]
        combined = combined.drop_duplicates(subset=subset_cols)

        print(f"  - Aggregated {name}: {len(combined)} rows (dropped {before - len(combined)} duplicates)")
        return combined

    # Define minimal columns needed
    player_cols = ['min', 'Passes_Att', 'Performance_Tkl', 'Performance_Int', 'Performance_Blocks', 'pos', 'venue']
    poss_cols = ['Poss']
    pass_cols = ['Short_Att', 'Long_Att', 'Total_Att', 'Short.1_Att', 'Long.1_Att', 'Total.1_Att', 'Medium_Att', 'Medium.1_Att']

    # Load data
    player_df = aggregate_csvs("player_summary_stats*.csv", "Player Stats", player_cols)
    team_poss_df = aggregate_csvs("team_possession_stats.csv", "Team Possession", poss_cols)
    team_pass_df = aggregate_csvs("team_passing_stats.csv", "Team Passing", pass_cols)

    if player_df is None or team_poss_df is None:
        print("Failed to load basic data.")
        return

    if team_pass_df is None:
        print("Failed to load team passing data. Make sure to run data_fetcher.py first.")
        return

    print(f"Player Stats Shape: {player_df.shape}")
    print(f"Team Poss Stats Shape: {team_poss_df.shape}")
    print(f"Team Pass Stats Shape: {team_pass_df.shape}")

    # --- Data Cleaning ---

    # Fix game_id
    if 'match_report' in team_poss_df.columns:
        team_poss_df['game_id'] = team_poss_df['match_report'].apply(extract_game_id)

    # Filter headers (already effectively done by type conversion usually, but good to keep)
    if 'player' in player_df.columns: player_df = player_df[player_df['player'] != 'player']
    if 'team' in team_poss_df.columns: team_poss_df = team_poss_df[team_poss_df['team'] != 'team']
    if 'team' in team_pass_df.columns: team_pass_df = team_pass_df[team_pass_df['team'] != 'team']

    # Dates
    if 'date' not in player_df.columns:
        if 'game' in player_df.columns:
            player_df['date'] = player_df['game'].str.split(' ').str[0]
        elif 'game_id' in player_df.columns and 'game_id' in team_poss_df.columns:
            date_map = team_poss_df[['game_id', 'date']].drop_duplicates().set_index('game_id')['date']
            player_df['date'] = player_df['game_id'].map(date_map)

    if 'date' not in team_poss_df.columns and 'game' in team_poss_df.columns:
        team_poss_df['date'] = team_poss_df['game'].str.split(' ').str[0]

    if 'date' not in team_pass_df.columns and 'game' in team_pass_df.columns:
        team_pass_df['date'] = team_pass_df['game'].str.split(' ').str[0]

    for name, df in [("player", player_df), ("team_poss", team_poss_df), ("team_pass", team_pass_df)]:
        if 'date' in df.columns:
            print(f"Converting date for {name}...")
            try:
                df['date'] = pd.to_datetime(df['date'], errors='coerce', format='mixed')
                # Drop rows with invalid dates
                df = df.dropna(subset=['date'])
            except Exception as e:
                print(f"Error converting date for {name}: {e}")
                print(f"First few dates: {df['date'].head().tolist()}")
                # Print rows where date parsing fails?
                # It's hard to catch individual rows with to_datetime unless we iterate.
                # But head() should show if it's "Sun".
                raise e

    # Sort
    player_df = player_df.sort_values(['player', 'date'])
    team_poss_df = team_poss_df.sort_values(['team', 'date'])
    team_pass_df = team_pass_df.sort_values(['team', 'date'])

    # Convert numeric
    cols_player = ['min', 'Passes_Att', 'Performance_Tkl', 'Performance_Int', 'Performance_Blocks']
    for col in cols_player:
        if col in player_df.columns:
            player_df[col] = pd.to_numeric(player_df[col], errors='coerce').fillna(0)

    cols_team_poss = ['Poss']
    for col in cols_team_poss:
        if col in team_poss_df.columns:
            team_poss_df[col] = pd.to_numeric(team_poss_df[col], errors='coerce').fillna(0)

    # Rename columns to standard names if needed
    rename_map = {
        'Long.1_Att': 'Long_Att',
        'Short.1_Att': 'Short_Att',
        'Medium.1_Att': 'Medium_Att',
        'Total.1_Att': 'Total_Att'
    }

    for src, dst in rename_map.items():
        if src in team_pass_df.columns:
            if dst in team_pass_df.columns:
                print(f"Warning: {dst} already exists, replacing with {src}...")
                team_pass_df = team_pass_df.drop(columns=[dst])
            team_pass_df = team_pass_df.rename(columns={src: dst})

    # Team Passing Cols: Short_Att, Long_Att
    # Check columns in team_pass_df
    # Usually: 'Short_Att', 'Long_Att' or similar.
    # We will check dynamically or assume standard.
    # Standard FBref: 'Short_Att', 'Long_Att'
    cols_team_pass = ['Short_Att', 'Long_Att', 'Total_Att']
    for col in cols_team_pass:
        if col in team_pass_df.columns:
            # Ensure it's not a duplicate column (DataFrame)
            if isinstance(team_pass_df[col], pd.DataFrame):
                 print(f"Error: {col} is duplicated in columns: {team_pass_df.columns.tolist()}")
                 # Use the first one
                 team_pass_df = team_pass_df.loc[:, ~team_pass_df.columns.duplicated()]

            team_pass_df[col] = pd.to_numeric(team_pass_df[col], errors='coerce').fillna(0)

    # --- Feature Engineering ---

    # 1. avg_passes_last5_per90
    player_df['Passes_per_90'] = np.where(player_df['min'] > 0, (player_df['Passes_Att'] / player_df['min']) * 90, 0)
    player_df['avg_passes_last5_per90'] = player_df.groupby(['player', 'season'])['Passes_per_90'].transform(lambda x: x.shift(1).rolling(window=5, min_periods=1).mean())

    # 2. expected_mins (Use 'min' for training)
    player_df['expected_mins'] = player_df['min']

    # 3. team_possession_last5
    # From team_poss_df
    if 'season' in team_poss_df.columns:
        team_poss_df['team_possession_last5'] = team_poss_df.groupby(['team', 'season'])['Poss'].transform(lambda x: x.shift(1).rolling(window=5, min_periods=1).mean())
    else:
        team_poss_df['team_possession_last5'] = team_poss_df.groupby('team')['Poss'].transform(lambda x: x.shift(1).rolling(window=5, min_periods=1).mean())

    # Merge into player_df
    player_df = pd.merge(player_df, team_poss_df[['team', 'date', 'team_possession_last5', 'opponent', 'venue']], on=['team', 'date'], how='left')

    # 4. team_short_long_ratio
    # From team_pass_df
    # Calculate ratio per match first
    team_pass_df['short_long_ratio'] = np.where(team_pass_df['Long_Att'] > 0, team_pass_df['Short_Att'] / team_pass_df['Long_Att'], 0)
    # Rolling average
    if 'season' in team_pass_df.columns:
        team_pass_df['team_short_long_ratio'] = team_pass_df.groupby(['team', 'season'])['short_long_ratio'].transform(lambda x: x.shift(1).rolling(window=5, min_periods=1).mean())
    else:
        team_pass_df['team_short_long_ratio'] = team_pass_df.groupby('team')['short_long_ratio'].transform(lambda x: x.shift(1).rolling(window=5, min_periods=1).mean())

    # Merge into player_df
    player_df = pd.merge(player_df, team_pass_df[['team', 'date', 'team_short_long_ratio']], on=['team', 'date'], how='left')

    # 5. opp_ppda_last5
    # PPDA = Opponent Passes Allowed / Defensive Actions
    # We need to aggregate player def actions to team level first
    team_def_actions = player_df.groupby(['team', 'date', 'season'])[['Performance_Tkl', 'Performance_Int', 'Performance_Blocks']].sum().reset_index()
    team_def_actions['Def_Actions'] = team_def_actions['Performance_Tkl'] + team_def_actions['Performance_Int'] + team_def_actions['Performance_Blocks']

    # We need Opponent Passes Allowed.
    # This is equal to the 'Total_Att' of the OPPONENT team in that match.
    # We can get this from team_pass_df.
    # We need to join team_def_actions with team_pass_df on the MATCH, but swapping team/opponent?
    # Or simpler:
    # For each match (Team A vs Team B), we have:
    # Team A Def Actions
    # Team B Passes Att (which is Team A's Passes Allowed)

    # Let's create a match-level dataset with both teams.
    # team_pass_df has 'team', 'date', 'Total_Att', 'opponent'
    # team_def_actions has 'team', 'date', 'Def_Actions'

    # Merge def actions into team_pass_df
    match_stats = pd.merge(team_pass_df[['team', 'date', 'Total_Att', 'opponent']], team_def_actions[['team', 'date', 'Def_Actions']], on=['team', 'date'], how='left')

    # Now, for Team A, we need Team B's Total_Att.
    # We can self-join match_stats on date and team=opponent
    # Rename for join
    opponent_stats = match_stats[['team', 'date', 'Total_Att']].rename(columns={'team': 'opponent_lookup', 'Total_Att': 'Opponent_Passes'})

    # We need to join match_stats with opponent_stats where match_stats['opponent'] == opponent_stats['opponent_lookup'] AND date==date
    match_stats = pd.merge(match_stats, opponent_stats, left_on=['opponent', 'date'], right_on=['opponent_lookup', 'date'], how='left')

    # Now calculate PPDA for the team
    # PPDA = Opponent_Passes / Def_Actions
    match_stats['PPDA'] = np.where(match_stats['Def_Actions'] > 0, match_stats['Opponent_Passes'] / match_stats['Def_Actions'], 0)

    # Rolling average
    # We need season info?
    # Let's merge season back or just group by team (and assume sorted by date)
    match_stats['opp_ppda_last5'] = match_stats.groupby('team')['PPDA'].transform(lambda x: x.shift(1).rolling(window=5, min_periods=1).mean())

    # Now merge 'opp_ppda_last5' into player_df based on OPPONENT
    # Because we want the OPPONENT'S PPDA.
    # So if player is in Team A, playing Team B. We want Team B's PPDA.
    # So we look up match_stats where team == Team B.

    ppda_lookup = match_stats[['team', 'date', 'opp_ppda_last5']].rename(columns={'team': 'opponent_lookup', 'opp_ppda_last5': 'opp_ppda_last5'})
    player_df = pd.merge(player_df, ppda_lookup, left_on=['opponent', 'date'], right_on=['opponent_lookup', 'date'], how='left')

    # 6. opp_def_line_height
    # Not available. We will use a placeholder or omit.
    # User requested it. I'll check if I can proxy it.
    # Maybe 'Opponent_Possession'? High line often correlates with high possession.
    # Or 'Opponent_Passes_Att'?
    # Let's set it to 0 for now and add a comment.
    player_df['opp_def_line_height'] = 0 # Placeholder

    # 7. home_game
    player_df['home_game'] = (player_df['venue'] == 'Home').astype(int)

    # 8. is_playmaker
    # Define playmakers as Midfielders or Forwards who are not pure strikers?
    # Let's use position.
    # 'pos' column values: 'DF', 'MF', 'FW', 'GK', 'DF,MF', etc.
    # We'll consider MF and FW as potential playmakers? Or just MF?
    # "Playmaker" usually implies MF or AM.
    # Let's check unique positions if possible.
    # Generally: MF, MF,FW, FW,MF.
    player_df['is_playmaker'] = player_df['pos'].apply(lambda x: 1 if 'MF' in str(x) else 0)

    # 9. position
    # We will use 'pos' column directly (categorical).

    # --- Final Selection ---
    features = [
        'avg_passes_last5_per90',
        'expected_mins',
        'team_possession_last5',
        'team_short_long_ratio',
        'opp_ppda_last5',
        'opp_def_line_height',
        'home_game',
        'is_playmaker',
        'pos', # position
        'league', # league
        'Passes_Att', # Target
        'date',
        'player',
        'team',
        'opponent',
        'season'
    ]

    final_df = player_df.copy() # Start with a copy of player_df

    # Fill missing team stats with defaults
    final_df['team_possession_last5'] = final_df['team_possession_last5'].fillna(50.0)
    final_df['team_short_long_ratio'] = final_df['team_short_long_ratio'].fillna(1.0) # Equal split default
    final_df['opp_ppda_last5'] = final_df['opp_ppda_last5'].fillna(10.0) # Average PPDA default

    print(f"Shape before dropna: {final_df.shape}")
    print("NAs count:")
    print(final_df.isna().sum())
    print("League distribution:")
    print(final_df['league'].value_counts(dropna=False))

    # final_df = final_df.dropna(subset=['avg_passes_last5_per90'])
    # Don't drop - fill with 0 for players with no history
    final_df['avg_passes_last5_per90'] = final_df['avg_passes_last5_per90'].fillna(0)
    print(f"Shape after fillna: {final_df.shape}")

    # Select only the required features
    final_df = final_df[features]

    # Save
    output_dir = os.path.join(base_dir, "data", "processed")
    os.makedirs(output_dir, exist_ok=True)    # Standardize League Names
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
    output_path = os.path.join(base_dir, "data", "processed", "training_data_passes.csv")
    final_df.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}. Rows: {len(final_df)}")
    print("Columns:", final_df.columns.tolist())

if __name__ == "__main__":
    preprocess_passes_data()
