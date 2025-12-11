import pandas as pd
import numpy as np
import os

def load_data():
    """Loads schedule and team shooting stats from all league directories."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(base_dir, "data", "raw")

    all_schedules = []
    all_team_stats = []

    # List of known league directories
    league_dirs = [d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d)) and d not in ['missing_data', '__pycache__']]

    print(f"Found league directories: {league_dirs}")

    for league in league_dirs:
        league_path = os.path.join(raw_dir, league)
        schedule_path = os.path.join(league_path, "schedule.csv")
        team_stats_path = os.path.join(league_path, "team_shooting_stats.csv")

        if os.path.exists(schedule_path):
            try:
                # Use on_bad_lines='skip' to handle malformed rows (e.g. in Serie A)
                df = pd.read_csv(schedule_path, on_bad_lines='skip')
                df['league'] = league # Ensure league column is correct
                all_schedules.append(df)
            except Exception as e:
                print(f"Error reading schedule for {league}: {e}")
        else:
            print(f"Schedule not found for {league}")

        if os.path.exists(team_stats_path):
            try:
                # Read with multi-level header
                df = pd.read_csv(team_stats_path, header=[0, 1])

                # Check if the header is malformed (i.e. second row is data)
                # Heuristic: Check if 'season' column has a numeric string in level 1 (e.g. '2122')
                # or if 'team' column has a known team name in level 1
                is_malformed = False
                try:
                    # Check first few columns
                    for col in df.columns[:5]:
                        if isinstance(col, tuple) and len(col) > 1:
                            val = str(col[1])
                            # Check if it looks like a season (4 digits) or if level 0 is 'season'
                            if col[0] == 'season' and val.isdigit() and len(val) == 4:
                                is_malformed = True
                                break
                            # Check if level 0 is 'team' and level 1 is not empty/Unnamed
                            if col[0] == 'team' and val and not val.startswith('Unnamed'):
                                is_malformed = True
                                break
                except:
                    pass

                if is_malformed:
                    print(f"Detected malformed header for {league}, reloading with header=0")
                    df = pd.read_csv(team_stats_path, header=0)

                # Flatten columns if MultiIndex
                if isinstance(df.columns, pd.MultiIndex):
                    new_columns = []
                    for col in df.columns:
                        c0, c1 = col
                        if "Unnamed" in str(c0): c0 = ""
                        if "Unnamed" in str(c1): c1 = ""

                        col_name = ""
                        if c0 and c1: col_name = f"{c0}_{c1}"
                        elif c1: col_name = c1
                        elif c0: col_name = c0
                        else: col_name = "Unknown"
                        new_columns.append(col_name)
                else:
                    # Already single level (reloaded)
                    new_columns = df.columns.tolist()


                # Deduplicate columns
                seen = {}
                deduped_columns = []
                for col in new_columns:
                    if col in seen:
                        seen[col] += 1
                        deduped_columns.append(f"{col}_{seen[col]}")
                    else:
                        seen[col] = 0
                        deduped_columns.append(col)

                df.columns = deduped_columns

                # Fix the first 4 columns which are often Unknown/Unnamed
                # Based on inspection: 0=league, 1=season, 2=team, 3=game
                rename_map = {}
                if df.columns[0].startswith('Unknown') or df.columns[0].startswith('Unnamed'): rename_map[df.columns[0]] = 'league'
                if df.columns[1].startswith('Unknown') or df.columns[1].startswith('Unnamed'): rename_map[df.columns[1]] = 'season'
                if df.columns[2].startswith('Unknown') or df.columns[2].startswith('Unnamed'): rename_map[df.columns[2]] = 'team'
                if df.columns[3].startswith('Unknown') or df.columns[3].startswith('Unnamed'): rename_map[df.columns[3]] = 'game'

                df = df.rename(columns=rename_map)

                # Filter out metadata rows (where team='team')
                df = df[df['team'] != 'team']

                # Rename standard columns
                col_map = {
                    'Standard_Sh': 'Sh',
                    'Standard_SoT': 'SoT',
                    'Standard_Gls': 'GF_Stats',
                }

                # Check for 'team' column variations
                if 'team' in df.columns:
                    pass
                elif 'Unnamed: 0_level_0_team' in df.columns:
                     col_map['Unnamed: 0_level_0_team'] = 'team'
                elif 'Unknown_team' in df.columns:
                     col_map['Unknown_team'] = 'team'

                df = df.rename(columns=col_map)

                # Handle case where headers are missing (e.g. La Liga) and we have multiple "Standard" columns
                if 'Sh' not in df.columns:
                    # Check if we have duplicate "Standard" columns (which pandas might rename to Standard, Standard.1, etc.)
                    # OR if we just have columns by index.
                    # In La Liga file: league,season,team,game,date,round,day,venue,result,GF,GA,opponent,Standard,Standard...
                    # Pandas read_csv with header=0 might dedup them to Standard, Standard.1, Standard.2...

                    # Expected order from EPL:
                    # 12: Gls (Standard)
                    # 13: Sh (Standard)
                    # 14: SoT (Standard)

                    # Let's check the columns at these positions
                    if len(df.columns) > 14:
                        # We assume the first 12 cols are metadata + basic stats
                        # 0:league, 1:season, 2:team, 3:game, 4:date, 5:round, 6:day, 7:venue, 8:result, 9:GF, 10:GA, 11:opponent

                        # Verify some known columns
                        if df.columns[11] == 'opponent':
                             # Rename by index
                             df.rename(columns={
                                 df.columns[12]: 'GF_Stats',
                                 df.columns[13]: 'Sh',
                                 df.columns[14]: 'SoT'
                             }, inplace=True)

                             # Rename xG (Expected_xG) - usually index 22
                             if len(df.columns) > 22:
                                 df.rename(columns={df.columns[22]: 'xG'}, inplace=True)

                             print(f"Renamed columns by index for {league}")

                # Ensure team column exists
                if 'team' not in df.columns:
                    print(f"Warning: 'team' column not found in {league}. Columns: {df.columns.tolist()}")

                # Explicitly set league from directory name if missing or empty
                df['league'] = league

                # Rename Expected_xG to xG if present (for standard files)
                if 'Expected_xG' in df.columns:
                    df = df.rename(columns={'Expected_xG': 'xG'})

                all_team_stats.append(df)
            except Exception as e:
                print(f"Error reading team stats for {league}: {e}")

        # Load possession stats
        possession_path = os.path.join(league_path, "team_possession_stats.csv")
        if os.path.exists(possession_path):
            try:
                df_poss = pd.read_csv(possession_path, header=[0, 1])

                # Flatten columns
                new_cols_poss = []
                for col in df_poss.columns:
                    c0, c1 = col
                    if "Unnamed" in str(c0): c0 = ""
                    if "Unnamed" in str(c1): c1 = ""
                    col_name = f"{c0}_{c1}" if c0 and c1 else (c1 or c0 or "Unknown")
                    new_cols_poss.append(col_name)

                df_poss.columns = new_cols_poss

                # Rename metadata columns by index
                # We assume the structure is consistent: 0=league, 1=season, 2=team, 3=game
                cols = list(df_poss.columns)
                if len(cols) > 4:
                    cols[0] = 'league'
                    cols[1] = 'season'
                    cols[2] = 'team'
                    cols[3] = 'game'
                    df_poss.columns = cols

                df_poss = df_poss[df_poss['team'] != 'team']
                df_poss['league'] = league

                # We only need 'Poss' column (and keys)
                # 'Poss' is usually just 'Poss' after flattening if subheader was empty, or 'Unnamed: ..._Poss'
                # Let's find the column that contains 'Poss'
                poss_col = next((c for c in df_poss.columns if 'Poss' in c), None)

                if poss_col:
                    df_poss = df_poss[['league', 'season', 'team', 'date', poss_col]].rename(columns={poss_col: 'Poss'})
                    # Ensure date is datetime for merging
                    df_poss['date'] = pd.to_datetime(df_poss['date'], errors='coerce').dt.normalize()

                    # Store in a list to concat later? Or just merge into team_stats immediately?
                    # Better to return separate dataframe
                    # But load_data returns tuple.
                    # Let's append to a list and concat at end.
                    pass
                else:
                    print(f"Warning: 'Poss' column not found in possession stats for {league}")
                    df_poss = pd.DataFrame() # Empty

            except Exception as e:
                print(f"Error reading possession stats for {league}: {e}")
                df_poss = pd.DataFrame()
        else:
            df_poss = pd.DataFrame()

        # We need to attach possession to team_stats.
        # Since we are iterating leagues, we can merge here if we want, but all_team_stats is a list of DFs.
        # Let's attach possession to the current df before appending to all_team_stats.

        if not df_poss.empty and 'date' in df.columns and 'team' in df.columns:
             # Ensure date in df is datetime
             df['date'] = pd.to_datetime(df['date'], errors='coerce').dt.normalize()

             # Merge
             # Note: df_poss has league, season, team, date, Poss
             # df has league, season, team, date, ...

             # We merge on team and date.
             df = pd.merge(df, df_poss[['team', 'date', 'Poss']], on=['team', 'date'], how='left')

             # Update the df in all_team_stats (we just appended it, so pop and append new one? Or just modify df before appending)
             # Wait, I already appended df to all_team_stats in line 159.
             # I should move the append to AFTER this block.
             all_team_stats[-1] = df # Update the last element

    if not all_schedules or not all_team_stats:
        raise FileNotFoundError("No data found in league directories.")

    schedule_df = pd.concat(all_schedules, ignore_index=True)
    team_stats_df = pd.concat(all_team_stats, ignore_index=True)

    # Deduplicate
    print(f"Schedule rows before dedup: {len(schedule_df)}")
    schedule_df = schedule_df.drop_duplicates()
    print(f"Schedule rows after dedup: {len(schedule_df)}")

    print(f"Team stats rows before dedup: {len(team_stats_df)}")
    team_stats_df = team_stats_df.drop_duplicates()
    print(f"Team stats rows after dedup: {len(team_stats_df)}")

    return schedule_df, team_stats_df

def calculate_h2h_features(schedule_df):
    """Calculates Head-to-Head features for each match."""
    # We need to compute H2H stats *before* the current match.
    # Sort by date
    schedule_df = schedule_df.sort_values('date')

    h2h_home_wins = []
    h2h_away_wins = []
    h2h_draws = []

    # This can be slow if iterated. Let's try to optimize or use a simple loop for now as dataset isn't huge.
    # A dictionary to store history between pairs.
    # Key: tuple(sorted(team_a, team_b)) -> list of results (from perspective of team_a)

    history = {}

    for idx, row in schedule_df.iterrows():
        home = row['home_team']
        away = row['away_team']
        date = row['date']

        # Key for the pair
        pair_key = tuple(sorted([home, away]))

        if pair_key not in history:
            history[pair_key] = []

        # Get last 5 matches
        past_matches = history[pair_key][-5:]

        # Calculate stats
        # We need to know who won in those past matches relative to the CURRENT home team.
        # past_matches stores: (winner_team, is_draw)

        wins = 0
        losses = 0
        draws = 0

        for result in past_matches:
            winner, is_draw = result
            if is_draw:
                draws += 1
            elif winner == home:
                wins += 1
            else:
                losses += 1

        h2h_home_wins.append(wins)
        h2h_away_wins.append(losses) # If home lost, away won
        h2h_draws.append(draws)

        # Update history with CURRENT match result
        # We need the actual result of this match to update history for NEXT matches.
        # Target: 2=Home, 1=Draw, 0=Away
        target = row['Target']
        if target == 1:
            history[pair_key].append((None, True))
        elif target == 2:
            history[pair_key].append((home, False))
        elif target == 0:
            history[pair_key].append((away, False))

    schedule_df['H2H_Home_Wins_L5'] = h2h_home_wins
    schedule_df['H2H_Away_Wins_L5'] = h2h_away_wins
    schedule_df['H2H_Draws_L5'] = h2h_draws

    return schedule_df

def preprocess_match_outcome_data():
    print("Loading data...")
    # We only need team stats now, as it contains historical match results
    _, team_stats_df = load_data()

    # --- 1. Clean Team Stats Data ---
    print("Cleaning team stats data...")
    # Ensure numeric columns
    cols_to_numeric = ['Sh', 'SoT', 'GF', 'GA']
    for col in cols_to_numeric:
        if col in team_stats_df.columns:
            team_stats_df[col] = pd.to_numeric(team_stats_df[col], errors='coerce').fillna(0)
        else:
            print(f"Warning: Column {col} not found in team_stats_df. Available: {team_stats_df.columns.tolist()}")

    team_stats_df['date'] = pd.to_datetime(team_stats_df['date'], errors='coerce').dt.normalize()
    team_stats_df = team_stats_df.dropna(subset=['date'])

    # --- 2. Calculate Streak ---
    print("Calculating streaks...")
    team_stats_df = team_stats_df.sort_values(['team', 'date'])

    def compute_streak(results):
        streaks = [0] * len(results)
        current_streak = 0
        for i, res in enumerate(results):
            # Record streak BEFORE this match
            streaks[i] = current_streak

            if res == 'W':
                if current_streak > 0:
                    current_streak += 1
                else:
                    current_streak = 1
            elif res == 'L':
                if current_streak < 0:
                    current_streak -= 1
                else:
                    current_streak = -1
            else: # Draw
                current_streak = 0
        return pd.Series(streaks, index=results.index)

    # Apply per team
    # We assume 'result' column exists (W, D, L)
    if 'result' in team_stats_df.columns:
        team_stats_df['Streak'] = team_stats_df.groupby('team')['result'].transform(compute_streak)
        # Venue-specific streak
        team_stats_df['Streak_Venue'] = team_stats_df.groupby(['team', 'venue'])['result'].transform(compute_streak)
    else:
        print("Warning: 'result' column not found, cannot calculate streak.")
        team_stats_df['Streak'] = 0
        team_stats_df['Streak_Venue'] = 0

    # --- 3. Calculate Rolling Averages ---
    print("Calculating rolling averages...")

    team_stats_df = team_stats_df.sort_values(['team', 'date'])
    window = 5
    metrics = ['Sh', 'SoT', 'GF', 'GA', 'xG', 'Poss']
    new_cols = []

    for metric in metrics:
        if metric not in team_stats_df.columns:
            print(f"Warning: Metric {metric} not found in columns.")
            continue

        # Ensure numeric
        team_stats_df[metric] = pd.to_numeric(team_stats_df[metric], errors='coerce').fillna(0)

        # Overall L5
        col_name = f'Avg_{metric}_L5'
        team_stats_df[col_name] = team_stats_df.groupby(['team', 'season'])[metric].transform(lambda x: x.shift(1).rolling(window=window, min_periods=window).mean())
        new_cols.append(col_name)

        # Venue-specific L5
        col_name_venue = f'Avg_{metric}_Venue_L5'
        team_stats_df[col_name_venue] = team_stats_df.groupby(['team', 'season', 'venue'])[metric].transform(lambda x: x.shift(1).rolling(window=window, min_periods=window).mean())
        new_cols.append(col_name_venue)

    # --- 3. Construct Matches DataFrame ---
    print("Constructing matches from team stats...")

    # Filter for Home games to establish the base matches
    # We assume every match has a Home and Away record in the stats file.
    # If not, we might miss some data, but usually stats are symmetric.
    home_matches = team_stats_df[team_stats_df['venue'] == 'Home'].copy()

    # Rename columns for Home team
    home_cols_map = {
        'team': 'home_team',
        'opponent': 'away_team',
        'GF': 'home_goals',
        'GA': 'away_goals',
        'result': 'home_result'
    }
    # Keep rolling stats as Home_Avg...
    for col in new_cols:
        home_cols_map[col] = f'Home_{col}'

    # Add Streak
    home_cols_map['Streak'] = 'Home_Streak'
    home_cols_map['Streak_Venue'] = 'Home_Streak_Venue'

    home_matches = home_matches.rename(columns=home_cols_map)

    # Create Target
    # result: W (Home Win), D (Draw), L (Home Loss)
    # Map to 2 (Home), 1 (Draw), 0 (Away)
    result_map = {'W': 2, 'D': 1, 'L': 0}
    home_matches['Target'] = home_matches['home_result'].map(result_map)

    # Drop rows with invalid results
    home_matches = home_matches.dropna(subset=['Target'])
    home_matches['Target'] = home_matches['Target'].astype(int)

    # --- 4. Join Away Stats ---
    print("Joining away stats...")

    # We need to find the stats for the Away team for the same match.
    # The Away team's record will have: team = away_team, date = date, venue = Away.

    away_stats_source = team_stats_df[team_stats_df['venue'] == 'Away'].copy()

    # Select only necessary columns to merge
    away_cols_needed = ['date', 'team', 'Streak', 'Streak_Venue'] + new_cols
    # Verify all columns exist
    missing_cols = [c for c in away_cols_needed if c not in away_stats_source.columns]
    if missing_cols:
        print(f"Warning: Missing columns for away stats: {missing_cols}")
        away_cols_needed = [c for c in away_cols_needed if c in away_stats_source.columns]
    away_stats_subset = away_stats_source[away_cols_needed].copy()

    # Rename for merge
    away_rename_map = {'team': 'away_team', 'Streak': 'Away_Streak', 'Streak_Venue': 'Away_Streak_Venue'}
    for col in new_cols:
        away_rename_map[col] = f'Away_{col}'

    away_stats_subset = away_stats_subset.rename(columns=away_rename_map)

    # Merge
    # Join on date and away_team
    # Note: 'away_team' in home_matches corresponds to 'team' in away_stats_source

    merged_df = pd.merge(
        home_matches,
        away_stats_subset,
        on=['date', 'away_team'],
        how='inner'
    )

    print(f"Merged matches shape: {merged_df.shape}")

    # --- 6. Calculate H2H Features ---
    print("Calculating H2H features...")
    merged_df = calculate_h2h_features(merged_df)

    # --- 7. Final Cleanup ---
    feature_cols = [f'Home_{col}' for col in new_cols] + [f'Away_{col}' for col in new_cols] + \
                   ['H2H_Home_Wins_L5', 'H2H_Away_Wins_L5', 'H2H_Draws_L5', 'Home_Streak', 'Away_Streak', 'Home_Streak_Venue', 'Away_Streak_Venue']
    print(f"Feature columns: {feature_cols}")
    print(f"Rows before dropna: {len(merged_df)}")
    merged_df = merged_df.dropna(subset=feature_cols)
    print(f"Rows after dropna: {len(merged_df)}")

    final_cols = ['date', 'home_team', 'away_team', 'Target', 'league', 'season'] + feature_cols
    # Add game_id if available, otherwise ignore
    if 'game' in merged_df.columns:
        final_cols.insert(1, 'game')

    final_df = merged_df[final_cols]

    print(f"Processed data shape: {final_df.shape}")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path = os.path.join(base_dir, "data", "processed", "training_data_match_outcome.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    final_df.to_csv(output_path, index=False)
    print(f"Saved processed data to {output_path}")

if __name__ == "__main__":
    preprocess_match_outcome_data()
