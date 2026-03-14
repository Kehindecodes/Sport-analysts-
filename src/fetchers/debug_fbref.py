
import logging
import os
import sys

# Ensure we can import from src
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if base_dir not in sys.path:
    sys.path.append(base_dir)


from src.fetchers.selenium_fbref import SeleniumFBref


logging.basicConfig(level=logging.INFO)

def test_fetch():
    league = "ENG-Premier League"
    season = "2526"
    print(f"Testing {league} for season {season}")
    
    try:
        fbref = SeleniumFBref(leagues=[league], seasons=[season], headless=False, no_cache=True)

        print("Initialization successful")
        
        print("Fetching failing URL...")
        url = "https://fbref.com/en/squads/18bb7c10/2025-2026/matchlogs/all_comps/shooting"
        html_content = fbref._download_and_save(url)
        with open("fbref_debug.html", "w", encoding="utf-8") as f:
            f.write(html_content.read().decode("utf-8"))
        print("Raw HTML saved to fbref_debug.html")
        
        fbref.quit()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_fetch()
