
import pandas as pd
import os

data_path = 'data/processed/training_data.csv'

if not os.path.exists(data_path):
    print(f"File not found: {data_path}")
    exit(1)

df = pd.read_csv(data_path)

target_name = "Martín Zubimendi"
print(f"Checking for player: '{target_name}'")

# Check exact match
if target_name in df['player'].values:
    print(f"Found exact match for '{target_name}'")
else:
    print(f"Exact match NOT found for '{target_name}'")

# Check for partial matches or encoding issues
print("\nSearching for 'Zubimendi' in player column:")
matches = df[df['player'].str.contains("Zubimendi", na=False)]
if not matches.empty:
    print("Found matches:")
    for name in matches['player'].unique():
        print(f" - '{name}' (Repr: {repr(name)})")
else:
    print("No matches found for 'Zubimendi'")

# Check for 'Martin' matches to see if accent is missing
print("\nSearching for 'Martin' in player column:")
matches_martin = df[df['player'].str.contains("Martin", na=False)]
if not matches_martin.empty:
    print("Found matches containing 'Martin':")
    for name in matches_martin['player'].unique():
        if "Zubimendi" in name: # Filter to relevant ones
             print(f" - '{name}' (Repr: {repr(name)})")
else:
    print("No matches found for 'Martin'")
