import pandas as pd
import os
import re

def extract_team(row):
    # match_report: /en/matches/d5c51de9/Strasbourg-Angers-August-8-2021-Ligue-1
    # venue: Away -> Team is Angers (2nd)
    # venue: Home -> Team is Strasbourg (1st)
    # Format: Home-Away-Date...
    try:
        url = row['match_report']
        venue = row['venue']
        if pd.isna(url) or pd.isna(venue):
            return None

        # Extract "Strasbourg-Angers" part
        # It's between last / and -August (or -Month)
        # Actually, it's the part before the date.
        # Let's split by '/' and take the last part
        slug = url.split('/')[-1]
        # slug: Strasbourg-Angers-August-8-2021-Ligue-1

        # Find the date part to split?
        # Date is in row['date'] e.g. 2021-08-08
        # But slug uses "August-8-2021".
        # Regex to find Month-Day-Year
        match = re.search(r'-(January|February|March|April|May|June|July|August|September|October|November|December)-\d{1,2}-\d{4}', slug)
        if match:
            teams_part = slug[:match.start()]
            # teams_part: Strasbourg-Angers
            # But teams can have hyphens! "West-Ham"
            # This is tricky.
            # But we have 'opponent' column!
            # row['opponent'] = Strasbourg
            # If venue is Away, we are the Away team. Opponent is Home team.
            # So Home Team = Opponent.
            # Away Team = ?
            # We need to find the string that is NOT the opponent in teams_part?
            # Or simpler:
            # If Venue=Away, Opponent=Home. We are Away.
            # If Venue=Home, Opponent=Away. We are Home.
            # But we don't know our name!
            # But we know the match is Home vs Away.
            # And we know Opponent.
            # So if Venue=Away, Match is Opponent vs Us.
            # If Venue=Home, Match is Us vs Opponent.
            pass

        # Alternative: Use the 'opponent' column and the match slug.
        # But team names in slug might differ from 'opponent' column (e.g. accents).

        # Let's try to use the 'opponent' column.
        # If Venue=Home, we are playing Opponent (Away).
        # If Venue=Away, we are playing Opponent (Home).
        # This doesn't tell us OUR name.

        # Wait, the file has 'Unnamed: 0' ... 'Unnamed: 3' at the end.
        # Maybe one of them IS the team?
        # Inspecting head: they were empty.

        # Is there any other way?
        # Maybe 'game' column?
        # The file doesn't have 'game' column. It has 'date', 'round'...

        # What about 'match_report' slug?
        # It contains both teams.
        # If we remove 'opponent' from the teams string, the remainder is 'team'.
        # But matching names is hard.

        # Let's look at the slug again.
        # Strasbourg-Angers...
        # Opponent = Strasbourg.
        # Venue = Away.
        # So Match is Opponent-Us.
        # So Us is Angers.
        # We can try to strip Opponent from the start of teams_part.
        # But casing/hyphens might differ.

        return None
    except:
        return None

def fix_team_passing():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base_dir, "data", "raw", "team_passing_stats.csv")

    print(f"Reading {path}...")
    # Read with header=0
    df = pd.read_csv(path, header=0, low_memory=False)

    # Check if it's the broken format (date at col 0)
    if 'date' in df.columns and 'team' not in df.columns:
        print("Detected broken format. Attempting to fix...")

        # We need to reconstruct 'team'.
        # This is hard.
        # BUT, wait. 'Unnamed: 0' at the end.
        # Maybe the index columns are there but misaligned?
        # Let's check the tail of the file?
        # Or check unique values of 'Unnamed: 0'?
        # If they are all NaN, then they are useless.

        # Let's try to match with team_possession_stats.csv!
        # team_possession_stats.csv has 'team', 'date', 'opponent', 'match_report'.
        # We can join on 'match_report' (or date+opponent)!
        # team_passing_stats has 'match_report'.

        poss_path = os.path.join(base_dir, "data", "raw", "team_possession_stats.csv")
        if os.path.exists(poss_path):
            print("Loading team_possession_stats for lookup...")
            # We need to load it carefully as it might be MultiIndex or flattened
            # Let's try reading with header=0 and see if 'match_report' and 'team' exist.
            # We know team_possession_stats.csv has 'team' (Index 2) and 'match_report' (Index -2).
            # But we need to handle the header structure.
            # Let's read with header=[0,1] to be safe, or header=0 and rename.

            poss_df = pd.read_csv(poss_path, header=0, low_memory=False)
            # poss_df columns might be Unnamed: 0...
            # We know column 2 is 'team', column -2 is 'match_report'.
            # (Based on previous inspection: Unnamed: 0, Unnamed: 1, Unnamed: 2 (team)... match_report, league)

            # Let's extract lookup
            lookup = poss_df.iloc[:, [2, -2]].copy()
            lookup.columns = ['team', 'match_report']

            # Filter garbage
            lookup = lookup[lookup['team'] != 'team']
            lookup = lookup.dropna(subset=['match_report'])

            # Drop duplicates
            lookup = lookup.drop_duplicates(subset=['match_report'])

            print(f"Lookup table size: {len(lookup)}")

            # Merge into passing df
            # passing df has 'match_report'
            df = pd.merge(df, lookup, on='match_report', how='left')

            print(f"Merged team column. Missing teams: {df['team'].isna().sum()}")

            # Now we have 'team'.
            # We also need 'league', 'season', 'game'.
            # 'league' is in 'league' column (at end).
            # 'season' can be inferred from date.
            # 'game' can be constructed from date + teams? Or just use match_report?
            # Standard 'game' format: YYYY-MM-DD Home-Away
            # We can construct it.

            # Construct game
            # We need Home and Away teams.
            # If Venue=Home, Home=Team, Away=Opponent.
            # If Venue=Away, Home=Opponent, Away=Team.

            def construct_game(row):
                if pd.isna(row['team']) or pd.isna(row['opponent']) or pd.isna(row['date']):
                    return None
                if row['venue'] == 'Home':
                    return f"{row['date']} {row['team']}-{row['opponent']}"
                else:
                    return f"{row['date']} {row['opponent']}-{row['team']}"

            df['game'] = df.apply(construct_game, axis=1)

            # Construct season
            # Simple logic: Aug-Dec -> Year/Year+1. Jan-Jul -> Year-1/Year.
            # e.g. 2021-08 -> 2122. 2022-05 -> 2122.
            def get_season(date_str):
                try:
                    dt = pd.to_datetime(date_str)
                    year = dt.year
                    month = dt.month
                    if month >= 8:
                        return int(f"{str(year)[-2:]}{str(year+1)[-2:]}")
                    else:
                        return int(f"{str(year-1)[-2:]}{str(year)[-2:]}")
                except:
                    return None

            df['season'] = df['date'].apply(get_season)

            # Reorder columns to standard
            # league, season, team, game, date...
            # We need to ensure all columns are present.

            cols = ['league', 'season', 'team', 'game', 'date']
            remaining = [c for c in df.columns if c not in cols]
            df = df[cols + remaining]

            # Save
            print(f"Saving fixed file to {path}...")
            df.to_csv(path, index=False)
            print("Done.")

        else:
            print("team_possession_stats.csv not found. Cannot fix.")
    else:
        print("File format looks correct or 'team' column exists.")

if __name__ == "__main__":
    fix_team_passing()
