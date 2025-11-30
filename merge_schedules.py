import pandas as pd
import os
import glob

base_dir = os.path.dirname(os.path.abspath(__file__))
raw_dir = os.path.join(base_dir, "data", "raw")

all_files = glob.glob(os.path.join(raw_dir, "*", "schedule.csv"))

import io

dfs = []
for filename in all_files:
    print(f"Reading {filename}")
    try:
        with open(filename, 'r') as f:
            lines = f.readlines()

        if not lines:
            continue

        header = lines[0].strip().split(',')
        expected_cols = len(header)

        processed_lines = [lines[0]] # Keep header

        for i, line in enumerate(lines[1:], start=2):
            parts = line.strip().split(',')
            # Handle quoted fields (simple approximation, might need csv module for robust handling)
            # But here the issue is likely just an extra column at start

            if len(parts) == expected_cols + 1:
                # Assume first column is extra (League name)
                # Reconstruct line without first column
                # Warning: this is risky if fields contain commas.
                # Better to use csv module.
                pass

        # Let's use csv module for robustness
        import csv

        processed_rows = []
        with open(filename, 'r') as f:
            reader = csv.reader(f)
            header = next(reader)
            processed_rows.append(header)
            expected_cols = len(header)

            for row in reader:
                if len(row) == expected_cols + 1:
                    # Drop first column
                    processed_rows.append(row[1:])
                else:
                    processed_rows.append(row)

        # Create DF
        df = pd.DataFrame(processed_rows[1:], columns=processed_rows[0])

        # Add League Column
        league_name = os.path.basename(os.path.dirname(filename))
        df['league'] = league_name

        dfs.append(df)

    except Exception as e:
        print(f"Error reading {filename}: {e}")

if dfs:
    combined_df = pd.concat(dfs, ignore_index=True)
    output_path = os.path.join(raw_dir, "schedule.csv")
    combined_df.to_csv(output_path, index=False)
    print(f"Saved combined schedule to {output_path}. Total rows: {len(combined_df)}")
else:
    print("No schedule files found!")
