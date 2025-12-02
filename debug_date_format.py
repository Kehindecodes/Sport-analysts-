import soccerdata
import pandas as pd

leagues = ["ENG-Premier League", "ESP-La Liga", "ITA-Serie A", "GER-Bundesliga", "FRA-Ligue 1"]

for league in leagues:
    print(f"Checking {league}...")
    try:
        fbref = soccerdata.FBref(leagues=[league], seasons=["2526"])
        schedule = fbref.read_schedule()
        print(f"Columns: {schedule.columns}")
        if 'date' in schedule.columns:
            print("First 5 dates:")
            print(schedule['date'].head())
            print("Unique value types in date column:")
            print(schedule['date'].apply(type).unique())

            # Try parsing
            try:
                pd.to_datetime(schedule['date'])
                print("pd.to_datetime(schedule['date']) successful")
            except Exception as e:
                print(f"pd.to_datetime failed: {e}")

                # Check for "21:00"
                bad_rows = schedule[schedule['date'].astype(str).str.contains(":")]
                if not bad_rows.empty:
                    print("Found rows with ':' in date:")
                    print(bad_rows['date'].head())
        else:
            print("'date' column not found.")

    except Exception as e:
        print(f"Error checking {league}: {e}")
