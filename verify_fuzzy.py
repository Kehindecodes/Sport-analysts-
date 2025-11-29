import sys
sys.path.append('src')
from inference import ShotPredictor
import pandas as pd
import numpy as np

p = ShotPredictor()

# Test cases: (Input Name, Expected Match in Opponent Column)
test_cases = [
    ("Manchester United", "Manchester Utd"),
    ("Wolverhampton Wanderers", "Wolves"),
    ("Wolves", "Wolves"),
    ("West Ham United", "West Ham"),
    ("West Ham", "West Ham"),
    ("Brighton & Hove Albion", "Brighton"),
    ("Brighton", "Brighton"),
    ("Newcastle United", "Newcastle Utd"),
    ("Tottenham Hotspur", "Tottenham"),
    ("Spurs", "Tottenham"),
    ("Nottingham Forest", "Nott'ham Forest"),
    ("Sheffield United", "Sheffield Utd")
]

print("\n--- Testing Fuzzy Matching (Opponent Column) ---")
unique_opponents = p.data['opponent'].unique().astype(str)
# print(f"Unique opponents sample: {sorted(unique_opponents)}")

for input_name, expected_match in test_cases:
    match = p._find_best_match(input_name, unique_opponents)

    if match == expected_match:
        print(f"✅ '{input_name}' -> '{match}' (Expected)")
    else:
        print(f"❌ '{input_name}' -> '{match}' (Expected: '{expected_match}')")
