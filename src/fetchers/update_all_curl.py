#!/usr/bin/env python3
"""
Update all league data using ImprovedSeleniumFBref to bypass Cloudflare.
Run with: .venv_scraper/bin/python3 src/fetchers/update_all_curl.py

Fetches current season (2526) data for all 5 leagues and merges with existing CSVs.
"""

import sys
import os
import time
import logging
from datetime import date
import pandas as pd

# Add src directory to path so we can import from fetchers
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from curl_cffi_fbref import CurlFBref

# --- Monkey-patch soccerdata's _parse_table to fix lxml getparent() bug ---
def _patched_parse_table(html_table):
    from lxml import etree as lxml_etree
    import pandas as pd
    from lxml import html as _html

    # remove icons — use RELATIVE xpath (.//span) and check parent exists
    for elem in html_table.xpath(".//span[contains(@class, 'f-i')]"):
        parent = elem.getparent()
        if parent is not None:
            lxml_etree.strip_elements(parent, "span", with_tail=False)
    # remove sep rows
    for elem in html_table.xpath(".//tbody/tr[contains(@class, 'spacer')]"):
        parent = elem.getparent()
        if parent is not None:
            parent.remove(elem)
    # remove thead rows in the table body
    for elem in html_table.xpath(".//tbody/tr[contains(@class, 'thead')]"):
        parent = elem.getparent()
        if parent is not None:
            parent.remove(elem)
    # parse HTML to dataframe
    try:
        (df_table,) = pd.read_html(_html.tostring(html_table), flavor="lxml")
        return df_table.convert_dtypes()
    except Exception:
        return pd.DataFrame()

# Apply the monkey-patch
import soccerdata.fbref as _fbref_mod
_fbref_mod._parse_table = _patched_parse_table

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")

LEAGUES = {
    "ENG-Premier League": "ENG_Premier_League",
    "ESP-La Liga": "ESP_La_Liga",
    "FRA-Ligue 1": "FRA_Ligue_1",
    "GER-Bundesliga": "GER_Bundesliga",
    "ITA-Serie A": "ITA_Serie_A",
}

SEASON = "2526"

# Only include data from game days BEFORE today
TODAY_CUTOFF = pd.Timestamp(date.today())

STAT_TYPES = ["shooting", "passing", "passing_types", "possession"]

STAT_FILE_MAP = {
    "shooting": "team_shooting_stats.csv",
    "passing": "team_passing_stats.csv",
    "passing_types": "team_passing_types_stats.csv",
    "possession": "team_possession_stats.csv",
}


def flatten_multiindex_columns(df):
    """Flatten MultiIndex columns from soccerdata."""
    if not isinstance(df.columns, pd.MultiIndex):
        return df
    new_columns = []
    for col in df.columns:
        parts = []
        for level in col:
            level_str = str(level).strip()
            if 'Unnamed:' in level_str or level_str == '':
                continue
            parts.append(level_str)
        if len(parts) > 1:
            new_columns.append('_'.join(parts))
        elif len(parts) == 1:
            new_columns.append(parts[0])
        else:
            new_columns.append('Unknown')
    df.columns = new_columns
    seen = {}
    deduped = []
    for col in df.columns:
        if col in seen:
            seen[col] += 1
            deduped.append(f"{col}_{seen[col]}")
        else:
            seen[col] = 0
            deduped.append(col)
    df.columns = deduped
    return df


def prepare_for_csv(df):
    """Reset index, flatten columns, and drop empty rows."""
    df = df.reset_index()
    df = flatten_multiindex_columns(df)
    df = df.dropna(how='all')
    return df


def get_last_date(filepath):
    """Get the last date from a CSV."""
    if not os.path.exists(filepath):
        return None
    try:
        df = pd.read_csv(filepath, low_memory=False)
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            last = df['date'].max()
            if pd.notna(last):
                return last
    except Exception as e:
        logging.error(f"Error reading {filepath}: {e}")
    return None


def update_league(fbref, league_name, league_dir):
    """Fetch and merge team stats + player stats + schedule for one league."""
    output_dir = os.path.join(RAW_DIR, league_dir)
    os.makedirs(output_dir, exist_ok=True)

    # --- Team Stats ---
    for stat_type in STAT_TYPES:
        file_name = STAT_FILE_MAP[stat_type]
        output_path = os.path.join(output_dir, file_name)
        last_date = get_last_date(output_path)
        logging.info(f"  {file_name}: last date = {last_date.date() if last_date else 'N/A'}")

        # Determine if we should skip team stats (but we might still want schedule)
        # Removed hardcoded date skip to ensure full update
        skip_team_stats = False

        if skip_team_stats:
            logging.info(f"  ⏭️ Team stats up to date ({last_date.date()}). Skipping fetch.")
        else:
            try:
                logging.info(f"  Fetching {stat_type}...")
                new_data = fbref.read_team_match_stats(stat_type=stat_type)

                if new_data.empty:
                    logging.warning(f"  No data returned for {stat_type}")
                    continue

                new_data = prepare_for_csv(new_data)
                logging.info(f"  Fetched {len(new_data)} rows")

                date_col = next((c for c in new_data.columns if c.lower() == 'date'), None)
                if date_col:
                    new_data[date_col] = pd.to_datetime(new_data[date_col], errors='coerce')
                    # Filter: only rows AFTER existing last date AND BEFORE today
                    new_data = new_data[new_data[date_col] < TODAY_CUTOFF]
                    logging.info(f"  After today-cutoff ({TODAY_CUTOFF.date()}): {len(new_data)} rows")
                    if last_date:
                        new_data = new_data[new_data[date_col] > last_date]
                        logging.info(f"  Filtered to {len(new_data)} new rows (after {last_date.date()})")

                if len(new_data) == 0:
                    logging.info(f"  No new data for {stat_type}")
                    continue

                if os.path.exists(output_path):
                    existing = pd.read_csv(output_path, low_memory=False)
                    combined = pd.concat([existing, new_data], ignore_index=True)
                    combined = combined.dropna(how='all')
                    combined.to_csv(output_path, index=False)
                    logging.info(f"  ✅ Updated {output_path} (total: {len(combined)})")
                else:
                    new_data.to_csv(output_path, index=False)
                    logging.info(f"  ✅ Created with {len(new_data)} rows")

            except Exception as e:
                logging.error(f"  ❌ Error {stat_type}: {e}")
                import traceback
                traceback.print_exc()

        time.sleep(1)

    # --- Player Stats ---
    player_path = os.path.join(output_dir, "player_summary_stats.csv")
    logging.info(f"  Fetching player summary...")
    try:
        player_data = fbref.read_player_match_stats(stat_type="summary")
        if not player_data.empty:
            player_data = prepare_for_csv(player_data)
            logging.info(f"  Fetched {len(player_data)} player rows")

            # Filter by date
            date_col = next((c for c in player_data.columns if c.lower() == 'date'), None)
            if date_col:
                player_data[date_col] = pd.to_datetime(player_data[date_col], errors='coerce')
                player_data = player_data[player_data[date_col] < TODAY_CUTOFF]

            last_player_date = get_last_date(player_path)
            if last_player_date and date_col:
                player_data = player_data[player_data[date_col] > last_player_date]
                logging.info(f"  Filtered to {len(player_data)} new player rows (after {last_player_date.date()})")

            if not player_data.empty:
                if os.path.exists(player_path):
                    existing = pd.read_csv(player_path, low_memory=False)
                    combined = pd.concat([existing, player_data], ignore_index=True)
                    combined.to_csv(player_path, index=False)
                    logging.info(f"  ✅ Players updated (total: {len(combined)})")
                else:
                    player_data.to_csv(player_path, index=False)
                    logging.info(f"  ✅ Created player summary with {len(player_data)} rows")
            else:
                logging.info("  No new player data")
    except Exception as e:
        logging.error(f"  ❌ Player stats: {e}")

    # --- Schedule ---
    schedule_path = os.path.join(output_dir, "schedule.csv")
    logging.info(f"  Fetching schedule...")
    try:
        schedule = fbref.read_schedule()
        if not schedule.empty:
            schedule = schedule.reset_index()
            schedule = flatten_multiindex_columns(schedule)
            logging.info(f"  Fetched {len(schedule)} schedule rows")

            # Simple replacement/update for schedule
            if os.path.exists(schedule_path):
                existing = pd.read_csv(schedule_path, low_memory=False)
                if 'date' in existing.columns:
                    existing['date'] = pd.to_datetime(existing['date'], errors='coerce')
                    # Keep previous seasons, replace current season
                    cutoff = pd.Timestamp("2025-07-01")
                    existing = existing[existing['date'] < cutoff]

                # Keep all fixtures (past and future)
                schedule['date'] = pd.to_datetime(schedule['date'], errors='coerce')

                combined = pd.concat([existing, schedule], ignore_index=True)
                combined.to_csv(schedule_path, index=False)
                logging.info(f"  ✅ Schedule updated (total: {len(combined)})")
            else:
                schedule['date'] = pd.to_datetime(schedule['date'], errors='coerce')
                schedule.to_csv(schedule_path, index=False)
                logging.info(f"  ✅ Created schedule with {len(schedule)} rows")
    except Exception as e:
        logging.error(f"  ❌ Error schedule: {e}")

    time.sleep(2)


def main():
    logging.info("=" * 60)
    logging.info("UPDATING ALL LEAGUES (SeleniumBase UC mode)")
    logging.info(f"Season: {SEASON}")
    logging.info("=" * 60)

    for league_name, league_dir in LEAGUES.items():
        logging.info(f"\n{'='*50}")
        logging.info(f"  {league_name}")
        logging.info(f"{'='*50}")

        fbref = None
        try:
            fbref = CurlFBref(
                leagues=[league_name],
                seasons=[SEASON],
                no_cache=True,
            )
            update_league(fbref, league_name, league_dir)
        except Exception as e:
            logging.error(f"Failed for {league_name}: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if fbref:
                fbref.quit()

    logging.info("\n" + "=" * 60)
    logging.info("ALL LEAGUES UPDATED")
    logging.info("=" * 60)


if __name__ == "__main__":
    main()
