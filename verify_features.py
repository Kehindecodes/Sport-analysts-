import sys
sys.path.append('src')
from inference import ShotPredictor

p = ShotPredictor()

# Test case: Bruno Fernandes (Man Utd) vs Man City
# Date: 2025-11-29 (Assuming 25/26 season)
# We test with is_home=1 and is_home=0 to see difference
# We check if Is_Penalty_Taker is correctly inferred (Bruno is usually a penalty taker)
# We check if Is_Starter is inferred (Bruno usually starts)

print("\n--- Testing New Features ---")

print("\nPrediction (Home):")
pred_home = p.predict("Bruno Fernandes", "Manchester United", "Manchester City", "2025-11-29", is_home=1)
print(f"Shots: {pred_home:.2f}")

print("\nPrediction (Away):")
pred_away = p.predict("Bruno Fernandes", "Manchester United", "Manchester City", "2025-11-29", is_home=0)
print(f"Shots: {pred_away:.2f}")

if pred_home != pred_away:
    print("✅ Is_Home parameter affects prediction.")
else:
    print("❌ Is_Home parameter did NOT affect prediction (might be low importance or bug).")

# To verify Is_Penalty_Taker and Is_Starter, we'd need to inspect the internal dataframe in get_latest_stats
# Let's call get_latest_stats directly
print("\n--- Inspecting Internal Features ---")
df = p.get_latest_stats("Bruno Fernandes", "Manchester United", "Manchester City", "2025-11-29", is_home=1)
if df is not None:
    print("Features:")
    print(df.iloc[0])

    if 'Is_Penalty_Taker' in df.columns:
        print(f"✅ Is_Penalty_Taker present: {df.iloc[0]['Is_Penalty_Taker']}")
    else:
        print("❌ Is_Penalty_Taker MISSING")

    if 'Is_Starter' in df.columns:
        print(f"✅ Is_Starter present: {df.iloc[0]['Is_Starter']}")
    else:
        print("❌ Is_Starter MISSING")
else:
    print("❌ Could not get stats for Bruno Fernandes")
