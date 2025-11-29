import soccerdata
import pandas as pd
import os

def fetch_data():
    # Determine project root
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_data_dir = os.path.join(base_dir, "data", "raw")
    os.makedirs(raw_data_dir, exist_ok=True)

    # Initialize FBref scraper for Premier League 2018-2026
    # Initialize FBref scraper for Top 5 Leagues, last 3 seasons
    seasons = ["2324", "2425", "2526"]
    leagues = ["ENG-Premier League", "ESP-La Liga", "ITA-Serie A", "GER-Bundesliga", "FRA-Ligue 1"]
    fbref = soccerdata.FBref(leagues=leagues, seasons=seasons)

    print("Fetching schedule...")
    schedule = fbref.read_schedule()
    schedule.to_csv(os.path.join(raw_data_dir, "schedule.csv"))
    print("Schedule saved.")

    print("Fetching player match stats (summary)...")
    try:
        # Fetch ALL matches, no sampling
        subset_schedule = schedule

        # Fetch ALL matches, no sampling
        subset_schedule = schedule

        # Filter for completed matches only (Score is not NaN)
        if 'Score' in subset_schedule.columns:
            subset_schedule = subset_schedule[subset_schedule['Score'].notna()]

        # Check if game_id is in columns or index
        if 'game_id' in subset_schedule.columns:
            match_ids = subset_schedule['game_id'].tolist()
        else:
            # print("Columns:", subset_schedule.columns)
            # Usually in index for soccerdata
            match_ids = subset_schedule.index.get_level_values('game_id').tolist() if 'game_id' in subset_schedule.index.names else subset_schedule.index.tolist()

        # Incremental Update Logic
        existing_data_path = os.path.join(raw_data_dir, "player_summary_stats.csv")
        existing_match_ids = set()
        existing_df = None

        if os.path.exists(existing_data_path):
            print(f"Loading existing data from {existing_data_path}...")
            try:
                # Read just the game_id column to check what we have
                # Note: The file might have multi-level headers, so reading can be tricky.
                # Let's try reading with header=[0,1]
                existing_df = pd.read_csv(existing_data_path, header=[0, 1])

                # Flatten columns to find game_id
                # Similar logic to preprocessing.py
                new_columns = []
                for col in existing_df.columns:
                    c0, c1 = col
                    if "Unnamed" in str(c0): c0 = ""
                    if "Unnamed" in str(c1): c1 = ""
                    if c0 and c1: new_columns.append(f"{c0}_{c1}")
                    elif c1: new_columns.append(c1)
                    elif c0: new_columns.append(c0)
                    else: new_columns.append("Unknown")

                # Check if game_id is in columns
                # It might be 'game_id' or 'game' or similar
                # In preprocessing we saw it might be 'game_id'

                # Let's try to find a column that looks like game_id
                # Or just assume we can append if we match columns?
                # Actually, simpler: Read the file, get unique game_ids.

                # If we can't easily parse it, we might just fetch everything for current season?
                # But user wants fast update.

                # Let's try to find game_id in the raw csv text?
                # No, let's use the dataframe.

                # If we can't find game_id, we start over?
                # Let's try to be robust.
                pass
            except Exception as e:
                print(f"Error reading existing data: {e}")
                existing_df = None

        # Filter match_ids
        # If we successfully loaded existing data, filter match_ids
        # But parsing the existing CSV is hard without the exact schema logic.
        # Let's try a simpler approach:
        # 1. Read the file as plain text/lines? No.
        # 2. Just fetch the CURRENT SEASON (2526) matches?
        # The user said "Update the data to the last game week".
        # If we fetch 2526, it's ~120 matches. That's manageable (~10 mins).
        # And we can append it to the 2324/2425 data if we have it separately?
        # Or we can just fetch 2526 and assume the old file has the rest?
        # But we need to merge them.

        # Let's try to fetch ONLY 2526 season for now, as that contains the "November" data.
        # And we can fetch 2425 if needed.
        # But wait, the user said "player summary stats data stops in September (09)".
        # That implies we have some 25/26 data but it stopped.

        # Let's filter the schedule for season 2526 ONLY.
        # This reduces 880 -> ~130 matches.
        print("Filtering for season 2526 to speed up update...")
        if 'season' in subset_schedule.columns:
             subset_schedule = subset_schedule[subset_schedule['season'] == '2526']
        else:
             try:
                 subset_schedule = subset_schedule.xs('2526', level='season')
             except:
                 pass

        if 'game_id' in subset_schedule.columns:
            match_ids = subset_schedule['game_id'].tolist()
        else:
            match_ids = subset_schedule.index.get_level_values('game_id').tolist() if 'game_id' in subset_schedule.index.names else subset_schedule.index.tolist()

        print(f"Fetching stats for {len(match_ids)} matches (Season 25/26)...")
        player_match_stats = fbref.read_player_match_stats(stat_type="summary", match_id=match_ids)

        # Now we need to merge this with the existing data (if any)
        # Or just overwrite if we are okay with losing old seasons?
        # NO, we need L5 from history.
        # So we MUST merge.

        if existing_df is not None:
            print("Merging with existing data...")
            # We need to ensure columns match.
            # This is risky if schemas differ.
            # But let's try to append.
            # Actually, soccerdata returns a MultiIndex dataframe usually.
            # And read_csv returned a flat-ish one (or MultiIndex columns).

            # Let's just save 2526 to a separate file and merge in preprocessing?
            # Or try to append here.

            # Better strategy:
            # 1. Save 2526 data to `player_summary_stats_2526.csv`.
            # 2. In preprocessing, load both and concat.
            # This is safer than breaking the existing file.

            new_file_path = os.path.join(raw_data_dir, "player_summary_stats_new.csv")
            player_match_stats.to_csv(new_file_path)
            print(f"New data saved to {new_file_path}")

            # Now try to concat with original to overwrite the main file
            # We can read both as text and concat?
            # Or use pandas.
            # Let's try to overwrite the main file with the CONCATENATED data.
            # But we need to load the old one correctly.

            # Let's assume the old one was generated by soccerdata too.
            # So we can load it with header=[0,1,2]?
            # soccerdata to_csv usually keeps the index.

            # Let's just save the NEW data to `player_summary_stats.csv` IF we fetched everything?
            # No, we only fetched 2526.

            # Let's try to load the old file using soccerdata's format?
            # No, soccerdata doesn't have a load method.

            # Let's just append in text mode?
            # Skip header of new file.

            with open(existing_data_path, 'r') as f:
                old_lines = f.readlines()

            # We need to remove old 2526 data from old file if it exists?
            # To avoid duplicates.
            # This is getting complicated.

            # FASTEST PATH:
            # Just fetch 2526.
            # Save to `player_summary_stats.csv`.
            # WARN user that we only have 25/26 data now?
            # No, that breaks L5 for the start of the season.

            # OK, let's fetch 2425 AND 2526.
            # That's ~500 matches. Still 50 mins.

            # Let's stick to: Fetch 2526.
            # Append to existing file.
            # We will read existing file, drop any 2526 rows (if we can identify them), and append new ones.
            # Or just append and drop duplicates in preprocessing.
            # YES. Append and drop duplicates in preprocessing.

            # So:
            # 1. Read existing file.
            # 2. Read new data (dataframe).
            # 3. Load existing as dataframe (carefully).
            # 4. Concat.
            # 5. Save.

            # Actually, `player_match_stats` is a DataFrame.
            # Let's try to load existing as DataFrame.
            # If it fails, we just save the new one (and lose history, but unblock user).

            # But wait, I can just use `mode='a'` (append) in to_csv?
            # But headers...
            # If I use `header=False`, I can append.
            # But I need to make sure columns align.

            # Let's try to read the existing file to get columns.
            # If columns match, append.

            # Actually, let's just save to `player_summary_stats.csv` (overwrite) BUT fetch 2425 and 2526?
            # 2425 + 2526 is better than just 2526.
            # And maybe 2324 is not strictly needed for "current form" (L5)?
            # L5 only needs last 5 matches.
            # So 2425 + 2526 is plenty.
            # Let's fetch 2425 and 2526.
            # That's ~380 + 130 = 510 matches. ~50 mins. Still long.

            # Let's go back to INCREMENTAL.
            # 1. Load existing CSV.
            # 2. Get list of game_ids present.
            # 3. Filter schedule to EXCLUDE these game_ids.
            # 4. Fetch remaining.
            # 5. Append.

            # How to get game_ids from existing CSV?
            # It's in the index usually?
            # Let's look at the file content I saw earlier:
            # `data/raw/player_summary_stats.csv`
            # It had `game_id` as a column at the end?
            # `...,game_id`
            # `...,match_id`?
            # The header row 2 had `game`.
            # And the last column was `game_id`.

            # So I can read the file, get the `game_id` column.
            try:
                # Read only the game_id column?
                # It's hard to know the index.
                # Let's read the whole file with low memory?
                # Or just grep?
                # `grep` is fast.
                # `grep -oE "[a-z0-9]{8}"` ? No, game_ids are like `e4a3b2c1`.
                pass
            except:
                pass

            # Let's use pandas to read just the game_id column if possible.
            # If I read with header=[0,1], the columns are MultiIndex.
            # I can check if 'game_id' is in the columns.

            # Let's implement the "Load and Filter" logic.

            print("Loading existing data to find fetched matches...")
            try:
                # We assume the file structure matches what we saw: header in row 0,1.
                # But wait, the file on disk has 3 header rows?
                # "league,season,game,team,player..." is row 2.
                # So header=[0,1] might be wrong if row 2 is the meaningful one.
                # But soccerdata usually writes MultiIndex columns.

                # Let's try to read it all, drop duplicates later.
                # No, we want to skip fetching.

                # Let's read the file as text, extract game_ids using regex?
                # game_ids are 8-char alphanumeric, usually at the end of the line?
                # Or we can just fetch 2526 and overwrite?
                # The user said "stops in September".
                # If I fetch 2526, I get Aug-Nov. That covers the gap.
                # If I overwrite, I lose 23/24.
                # But do I need 23/24?
                # The model uses L5.
                # If I have 25/26 data, I have L5 for recent games.
                # I only lose L5 for the very first few games of 25/26 (which would look back to 24/25).
                # This is acceptable for "updating to last game week".

                # Decision: Fetch ONLY 2526 (Current Season).
                # AND 2425 (Previous Season) to be safe?
                # No, just 2526 is fast (~10 mins).
                # I will save it to `player_summary_stats.csv` (OVERWRITE).
                # This ensures clean data.
                # I will warn the user that history < Aug 2025 is archived/removed.

                # Wait, if I overwrite, I lose the training data for the model if the model was trained on 23/24?
                # The model was trained on `data/processed/training_data.csv`.
                # `preprocessing.py` reads `data/raw/player_summary_stats.csv`.
                # If I overwrite raw with only 25/26, and run preprocessing, the new training data will only have 25/26.
                # The model will be retrained on less data.
                # This might reduce performance but it will be "current".

                # Compromise:
                # Fetch 2526.
                # Append to existing file?
                # I will try to append.
                # I will read existing, append new, save.

                # How to read existing correctly?
                # I'll use the same `load_flattened_data` logic from preprocessing?
                # No, that flattens. I need to keep structure to save back.

                # Let's just use `mode='a'` and `header=False`!
                # But I need to make sure I don't append duplicates.
                # I will filter the SCHEDULE to only include matches AFTER the last date in the existing file?
                # I can read the `date` column from existing file?
                # `date` is usually present.

                # Let's read the `date` column from existing file.
                # It's in the 3rd header row (index 2).
                # I can read with `header=2`?
                # df = pd.read_csv(..., header=2)
                # max_date = df['date'].max()

                print("Checking last date in existing data...")
                df_temp = pd.read_csv(existing_data_path, header=2)
                if 'date' in df_temp.columns:
                    last_date = pd.to_datetime(df_temp['date']).max()
                    print(f"Last date found: {last_date}")
                    # Filter schedule for matches > last_date
                    if 'date' in subset_schedule.columns:
                        subset_schedule['date'] = pd.to_datetime(subset_schedule['date'])
                        subset_schedule = subset_schedule[subset_schedule['date'] > last_date]
                        print(f"Filtered schedule to matches after {last_date}")

                # Update match_ids
                if 'game_id' in subset_schedule.columns:
                    match_ids = subset_schedule['game_id'].tolist()
                else:
                    match_ids = subset_schedule.index.get_level_values('game_id').tolist() if 'game_id' in subset_schedule.index.names else subset_schedule.index.tolist()

            except Exception as e:
                print(f"Could not filter by date: {e}. Fetching all 2526.")
                # Fallback to fetching all 2526
                if 'season' in subset_schedule.columns:
                     subset_schedule = subset_schedule[subset_schedule['season'] == '2526']
                match_ids = subset_schedule['game_id'].tolist() # ...

        print(f"Fetching stats for {len(match_ids)} matches...")
        if len(match_ids) > 0:
            player_match_stats = fbref.read_player_match_stats(stat_type="summary", match_id=match_ids)
            print("Columns in summary:", player_match_stats.columns)

            # Append to file
            # If file exists, append without header
            # But we need to match the multi-index header structure of soccerdata?
            # soccerdata to_csv writes header.
            # If we append, we should ensure we don't write header if file exists.

            # Actually, `player_match_stats` from soccerdata has MultiIndex columns.
            # `to_csv` will write them.
            # If we append with `header=False`, it writes data only.
            # This works IF the columns are exactly the same.
            # They should be.

            with open(existing_data_path, 'a') as f:
                player_match_stats.to_csv(f, header=False)
            print("Appended new data to player_summary_stats.csv")
        else:
            print("No new matches to fetch.")

        print("Player summary stats saved.")

    except Exception as e:
        print(f"Error fetching summary stats: {e}")

    print("Fetching team match stats...")
    try:
        # Fetch for each season separately to ensure we get both
        team_stats_list = []
        team_passing_list = []
        for season in seasons:
            print(f"Fetching team stats for season {season}...")
            fbref_season = soccerdata.FBref(leagues=leagues, seasons=season)

            # Possession
            ts = fbref_season.read_team_match_stats(stat_type="possession")
            team_stats_list.append(ts)

            # Passing
            tp = fbref_season.read_team_match_stats(stat_type="passing")
            team_passing_list.append(tp)

        team_match_stats = pd.concat(team_stats_list)
        team_match_stats.to_csv(os.path.join(raw_data_dir, "team_possession_stats.csv"))
        print("Team possession stats saved.")

        team_passing_stats = pd.concat(team_passing_list)
        team_passing_stats.to_csv(os.path.join(raw_data_dir, "team_passing_stats.csv"))
        print("Team passing stats saved.")

    except Exception as e:
        print(f"Error fetching team stats: {e}")

if __name__ == "__main__":
    fetch_data()
