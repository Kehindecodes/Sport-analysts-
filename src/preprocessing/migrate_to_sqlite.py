import pandas as pd
import sqlite3
import os
import glob

def migrate_to_sqlite():
    print("=" * 60)
    print("MIGRATING CSV DATA TO SQLITE")
    print("=" * 60)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data", "processed")
    db_path = os.path.join(base_dir, "data", "football_data.db")

    # Connect to (or create) the database
    conn = sqlite3.connect(db_path)

    # List of files and their target table names
    migration_tasks = [
        ("training_data.csv", "player_shots"),
        ("training_data_passes.csv", "player_passes"),
        ("training_data_btts.csv", "match_history"), # This serves as the main schedule/result table
        ("training_data_goals.csv", "goals_lookups"),
        ("training_data_asian_handicap.csv", "handicap_lookups"),
        ("training_data_match_outcome.csv", "outcome_lookups"),
        ("current_elo_ratings.csv", "elo_ratings")
    ]

    for csv_file, table_name in migration_tasks:
        file_path = os.path.join(data_dir, csv_file)
        if not os.path.exists(file_path):
            print(f"Skipping {csv_file} (Not found)")
            continue

        print(f"Migrating {csv_file} to table '{table_name}'...")

        # Load in chunks to be memory-efficient during migration itself
        chunk_it = pd.read_csv(file_path, chunksize=10000)

        # Clear table first
        conn.execute(f"DROP TABLE IF EXISTS {table_name}")

        for i, chunk in enumerate(chunk_it):
            # Normalize dates if column exists
            if 'date' in chunk.columns:
                chunk['date'] = pd.to_datetime(chunk['date']).dt.strftime('%Y-%m-%d')

            chunk.to_sql(table_name, conn, if_exists='append', index=False)
            if i == 0:
                print(f"  - Created table with {len(chunk.columns)} columns")

        print(f"  - Migration of {table_name} complete.")

    # Create Indices for performance
    print("\nCreating indices...")
    indices = [
        "CREATE INDEX IF NOT EXISTS idx_shots_player ON player_shots (player, date)",
        "CREATE INDEX IF NOT EXISTS idx_shots_team ON player_shots (team, date)",
        "CREATE INDEX IF NOT EXISTS idx_passes_player ON player_passes (player, date)",
        "CREATE INDEX IF NOT EXISTS idx_history_teams ON match_history (home_team, away_team, date)",
        "CREATE INDEX IF NOT EXISTS idx_history_date ON match_history (date)",
        "CREATE INDEX IF NOT EXISTS idx_elo_team ON elo_ratings (Team)"
    ]

    for sql in indices:
        try:
            conn.execute(sql)
            print(f"  - Ran: {sql[:40]}...")
        except Exception as e:
            print(f"  - Error creating index: {e}")

    conn.commit()
    conn.close()
    print("\n" + "=" * 60)
    print("SQLITE MIGRATION SUCCESSFUL")
    print("=" * 60)
    print(f"Database location: {db_path}")

if __name__ == "__main__":
    migrate_to_sqlite()
