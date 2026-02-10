import pandas as pd
import os

TEAM_MAPPING = {
    # Premier League
    'Man City': 'Manchester City',
    'Man United': 'Manchester Utd',
    'Newcastle': 'Newcastle Utd',
    'Sheffield United': 'Sheffield Utd',
    'Ipswich': 'Ipswich Town',
    'Leeds': 'Leeds United',
    'Leicester': 'Leicester City',
    'Luton': 'Luton Town',
    'Norwich': 'Norwich City',
    "Nott'm Forest": "Nott'ham Forest",
    'Bournemouth': 'Bournemouth', # Ensure consistent
    'Tottenham': 'Tottenham',
    'Wolves': 'Wolves',

    # La Liga
    'Alaves': 'Alavés',
    'Almeria': 'Almería',
    'Ath Bilbao': 'Athletic Club',
    'Ath Madrid': 'Atlético Madrid',
    'Cadiz': 'Cádiz',
    'Leganes': 'Leganés',
    'Malaga': 'Málaga',
    'Espanol': 'Espanyol',
    'Girona': 'Girona',
    'Osasuna': 'Osasuna',
    'Real Sociedad': 'Real Sociedad',
    'Sociedad': 'Real Sociedad',
    'Vallecano': 'Rayo Vallecano',

    # Bundesliga
    'Bielefeld': 'Arminia',
    'Darmstadt': 'Darmstadt 98',
    'Ein Frankfurt': 'Eintracht Frankfurt',
    'FC Koln': 'Köln',
    'Mainz': 'Mainz 05',
    "M'gladbach": "M" + "Gladbach", # Handle quote
    'RB Leipzig': 'RB Leipzig',
    'Greuther Furth': 'Greuther Fürth',
    'Hertha': 'Hertha BSC',
    'Leverkusen': 'Leverkusen',
    'Schalke 04': 'Schalke 04',
    'Union Berlin': 'Union Berlin',
    'Werder Bremen': 'Werder Bremen',

    # Ligue 1
    'St Etienne': 'Saint-Étienne',
    'Clermont': 'Clermont Foot',
    'Paris SG': 'Paris S-G',
}

def reconcile_odds():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    odds_path = os.path.join(base_dir, "data", "processed", "betting_odds.csv")

    if not os.path.exists(odds_path):
        print(f"Error: {odds_path} not found.")
        return

    df = pd.read_csv(odds_path)
    print(f"Loaded {len(df)} odds entries.")

    # Apply mapping
    df['home_team'] = df['home_team'].replace(TEAM_MAPPING)
    df['away_team'] = df['away_team'].replace(TEAM_MAPPING)

    # Save back
    df.to_csv(odds_path, index=False)
    print(f"Successfully reconciled team names in {odds_path}")

if __name__ == "__main__":
    reconcile_odds()
