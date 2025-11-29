import pandas as pd
import requests
import time

url = "https://fbref.com/en/comps/9/schedule/Premier-League-Scores-and-Fixtures"

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.9',
    'Accept-Encoding': 'gzip, deflate, br',
    'Connection': 'keep-alive',
    'Upgrade-Insecure-Requests': '1',
    'Sec-Fetch-Dest': 'document',
    'Sec-Fetch-Mode': 'navigate',
    'Sec-Fetch-Site': 'none',
    'Sec-Fetch-User': '?1'
}

print(f"Fetching schedule from {url}...")
try:
    session = requests.Session()
    response = session.get(url, headers=headers)

    print(f"Status Code: {response.status_code}")

    if response.status_code == 200:
        print("Success! Parsing table...")
        dfs = pd.read_html(response.content, flavor='html5lib')
        print(f"Found {len(dfs)} tables.")
        print(dfs[0].head())
    else:
        print("Failed.")

except Exception as e:
    print(f"Error: {e}")
