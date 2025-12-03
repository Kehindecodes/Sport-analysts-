import pandas as pd
import os

def inspect_data():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    schedule_path = os.path.join(base_dir, "data", "raw", "schedule.csv")
    team_stats_path = os.path.join(base_dir, "data", "raw", "team_shooting_stats.csv")

    schedule_df = pd.read_csv(schedule_path)
    # Read team stats with header handling to get date and team
    team_stats_df = pd.read_csv(team_stats_path, header=[0, 1])

    # Flatten columns for team stats
    new_columns = []
    for col in team_stats_df.columns:
        c0, c1 = col
        if "Unnamed" in str(c0): c0 = ""
        if "Unnamed" in str(c1): c1 = ""
        if c0 and c1: new_columns.append(f"{c0}_{c1}")
        elif c1: new_columns.append(c1)
        elif c0: new_columns.append(c0)
        else: new_columns.append("Unknown")
    team_stats_df.columns = new_columns

    # Dates
    schedule_df['date'] = pd.to_datetime(schedule_df['date'], errors='coerce')
    team_stats_df['date'] = pd.to_datetime(team_stats_df['date'], errors='coerce')

    schedule_df = schedule_df.dropna(subset=['date'])
    team_stats_df = team_stats_df.dropna(subset=['date'])

    print("Schedule Date Range:", schedule_df['date'].min(), "to", schedule_df['date'].max())
    print("Team Stats Date Range:", team_stats_df['date'].min(), "to", team_stats_df['date'].max())

    # Teams
    schedule_teams = set(schedule_df['home_team'].unique())
    stats_teams = set(team_stats_df['team'].unique())

    print(f"Schedule Teams: {len(schedule_teams)}")
    print(f"Stats Teams: {len(stats_teams)}")

    common_teams = schedule_teams.intersection(stats_teams)
    print(f"Common Teams: {len(common_teams)}")

    if len(common_teams) < 10:
        print("Few common teams. Examples from Schedule:", list(schedule_teams)[:5])
        print("Examples from Stats:", list(stats_teams)[:5])

if __name__ == "__main__":
    inspect_data()
