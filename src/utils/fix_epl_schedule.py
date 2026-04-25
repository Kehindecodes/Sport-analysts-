import pandas as pd
import os

def fix_epl_schedule():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Adjustment for being in src/utils/
    base_dir = os.path.dirname(base_dir) 
    
    file_path = os.path.join(base_dir, "src", "data", "raw", "ENG_Premier_League", "schedule.csv")
    
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    print(f"Reading {file_path}...")
    df = pd.read_csv(file_path, low_memory=False)
    
    # 1. Identify shifted rows
    # In shifted rows, the 'away_team' often contains venue-like names
    # and the real away team is in the 'score' column.
    # The 'score' column usually has X-Y format for completed matches.
    # For future matches, it might be empty or contain the team name if shifted.
    
    stadium_keywords = ['Stadium', 'Park', 'Ground', 'Trafford', 'Anfield', 'Bridge', 'Cottage', 'Meadow', 'Road', 'Lane']
    
    def needs_fix(row):
        away = str(row['away_team'])
        # If away team looks like a stadium and score is not a score pattern
        if any(kw in away for kw in stadium_keywords):
            score = str(row['score'])
            if score and '–' not in score and '-' not in score:
                return True
        return False

    shifted_mask = df.apply(needs_fix, axis=1)
    shifted_count = shifted_mask.sum()
    
    if shifted_count == 0:
        print("No shifted rows detected.")
        return

    print(f"Found {shifted_count} shifted rows. Fixing...")
    
    # Header: week,day,date,time,home_team,home_xg,score,away_xg,away_team,attendance,venue,referee,match_report,notes,game_id,league,season,game
    # Shifted future match rows seem to have:
    # home_team = Home Team
    # home_xg = NaN
    # score = Away Team
    # away_xg = NaN
    # away_team = Venue
    
    # We want to move 'score' to 'away_team', and 'away_team' to 'venue'
    # Actually, if we look at the raw data:
    # Tottenham,1.0,1–0,1.8,Manchester City,58262.0,Tottenham Hotspur Stadium
    # vs
    # Manchester Utd,,Nottingham Forest,,Old Trafford,,,,
    
    # In the second case:
    # home_team = Manchester Utd
    # home_xg = NaN
    # score = Nottingham Forest
    # away_xg = NaN
    # away_team = Old Trafford
    
    for idx in df[shifted_mask].index:
        away_team_fixed = df.at[idx, 'score']
        venue_fixed = df.at[idx, 'away_team']
        
        df.at[idx, 'away_team'] = away_team_fixed
        df.at[idx, 'venue'] = venue_fixed
        df.at[idx, 'score'] = None
        
    # Save back
    df.to_csv(file_path, index=False)
    print(f"Fixed {shifted_count} rows and saved to {file_path}")

if __name__ == "__main__":
    fix_epl_schedule()
