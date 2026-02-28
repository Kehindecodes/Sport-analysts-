#!/usr/bin/env python3
"""
Clean corrupted league CSV data files.

Fixes:
1. Duplicate/ambiguous column headers from FBRef's multi-level HTML tables
2. Entire column blocks duplicated (58-col files that should be 29)
3. Missing index columns (league, season, team, game) in rows appended with index=False
4. Player summary stats 3-row header issues

Creates backups in src/data/raw_backup/ before modifying files.
"""

import csv
import os
import re
import shutil
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
BACKUP_DIR = os.path.join(BASE_DIR, "data", "raw_backup")

LEAGUES = [
    "ENG_Premier_League",
    "ESP_La_Liga",
    "FRA_Ligue_1",
    "GER_Bundesliga",
    "ITA_Serie_A",
]

# Map directory names to FBRef league names
DIR_TO_LEAGUE = {
    "ENG_Premier_League": "ENG-Premier League",
    "ESP_La_Liga": "ESP-La Liga",
    "FRA_Ligue_1": "FRA-Ligue 1",
    "GER_Bundesliga": "GER-Bundesliga",
    "ITA_Serie_A": "ITA-Serie A",
}

# --- Column definitions ---

TEAM_SHOOTING_COLS = [
    'league', 'season', 'team', 'game', 'date', 'round', 'day', 'venue',
    'result', 'GF', 'GA', 'opponent',
    'Standard_Gls', 'Standard_Sh', 'Standard_SoT', 'Standard_SoT%',
    'Standard_G/Sh', 'Standard_G/SoT', 'Standard_Dist', 'Standard_FK',
    'Standard_PK', 'Standard_PKatt',
    'Expected_xG', 'Expected_npxG', 'Expected_npxG/Sh',
    'Expected_G-xG', 'Expected_np:G-xG',
    'time', 'match_report',
]

TEAM_PASSING_COLS = [
    'league', 'season', 'team', 'game', 'date', 'round', 'day', 'venue',
    'result', 'GF', 'GA', 'opponent',
    'Total_Cmp', 'Total_Att', 'Total_Cmp%', 'Total_TotDist', 'Total_PrgDist',
    'Short_Cmp', 'Short_Att', 'Short_Cmp%',
    'Medium_Cmp', 'Medium_Att', 'Medium_Cmp%',
    'Long_Cmp', 'Long_Att', 'Long_Cmp%',
    'Ast', 'xAG', 'xA', 'KP', '1/3', 'PPA', 'CrsPA', 'PrgP',
    'time', 'match_report',
]

TEAM_PASSING_TYPES_COLS = [
    'league', 'season', 'team', 'game', 'date', 'round', 'day', 'venue',
    'result', 'GF', 'GA', 'opponent',
    'Att',
    'PassTypes_Live', 'PassTypes_Dead', 'PassTypes_FK', 'PassTypes_TB',
    'PassTypes_Sw', 'PassTypes_Crs', 'PassTypes_TI', 'PassTypes_CK',
    'CornerKicks_In', 'CornerKicks_Out', 'CornerKicks_Str',
    'Outcomes_Cmp', 'Outcomes_Off', 'Outcomes_Blocks',
    'time', 'match_report',
]

TEAM_POSSESSION_COLS = [
    'league', 'season', 'team', 'game', 'date', 'round', 'day', 'venue',
    'result', 'GF', 'GA', 'opponent',
    'Poss',
    'Touches_Touches', 'Touches_Def Pen', 'Touches_Def 3rd', 'Touches_Mid 3rd',
    'Touches_Att 3rd', 'Touches_Att Pen', 'Touches_Live',
    'TakeOns_Att', 'TakeOns_Succ', 'TakeOns_Succ%', 'TakeOns_Tkld', 'TakeOns_Tkld%',
    'Carries_Carries', 'Carries_TotDist', 'Carries_PrgDist', 'Carries_PrgC',
    'Carries_1/3', 'Carries_CPA', 'Carries_Mis', 'Carries_Dis',
    'Receiving_Rec', 'Receiving_PrgR',
    'time', 'match_report',
]

PLAYER_SUMMARY_COLS = [
    'league', 'season', 'game', 'team', 'player',
    'Carries_Carries', 'Carries_PrgC',
    'Expected_npxG', 'Expected_xAG', 'Expected_xG',
    'Passes_Att', 'Passes_Cmp', 'Passes_Cmp%', 'Passes_PrgP',
    'Performance_Ast', 'Performance_Blocks', 'Performance_CrdR', 'Performance_CrdY',
    'Performance_Gls', 'Performance_Int', 'Performance_PK', 'Performance_PKatt',
    'Performance_Sh', 'Performance_SoT', 'Performance_Tkl', 'Performance_Touches',
    'SCA_GCA', 'SCA_SCA',
    'TakeOns_Att', 'TakeOns_Succ',
    'age', 'game_id', 'jersey_number', 'min', 'nation', 'pos',
]


def backup_file(filepath):
    """Create a backup of the file before modifying it."""
    rel_path = os.path.relpath(filepath, RAW_DIR)
    backup_path = os.path.join(BACKUP_DIR, rel_path)
    os.makedirs(os.path.dirname(backup_path), exist_ok=True)
    if not os.path.exists(backup_path):
        shutil.copy2(filepath, backup_path)
    return backup_path


def read_raw_csv(filepath):
    """Read a CSV file and return its lines as lists of strings."""
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        return list(reader)


def detect_file_type(filename):
    """Determine file type from filename."""
    if 'player_summary' in filename:
        return 'player_summary'
    elif 'passing_types' in filename:
        return 'passing_types'
    elif 'passing' in filename:
        return 'passing'
    elif 'possession' in filename:
        return 'possession'
    elif 'shooting' in filename:
        return 'shooting'
    elif 'schedule' in filename:
        return 'schedule'
    return 'unknown'


def get_season_from_date(date_str):
    """Infer season code (e.g., '2122') from a date string like '2021-08-13'."""
    try:
        parts = date_str.split('-')
        year = int(parts[0])
        month = int(parts[1])
        if month >= 7:  # Season starts in August
            start_year = year
        else:
            start_year = year - 1
        end_year = start_year + 1
        return f"{str(start_year)[2:]}{str(end_year)[2:]}"
    except (ValueError, IndexError):
        return ""


def is_header_like(row):
    """Check if a row looks like a header row rather than data."""
    if not row or not any(cell.strip() for cell in row):
        return True
    # Check for 'Unnamed:' patterns
    if any('Unnamed:' in str(cell) for cell in row[:5]):
        return True
    # Check for known metadata strings
    first_vals = set(cell.strip() for cell in row[:5] if cell.strip())
    header_keywords = {'league', 'season', 'team', 'game', 'player', 'date', 'round', 'day'}
    if first_vals and first_vals.issubset(header_keywords):
        return True
    return False


def clean_team_stats_generic(filepath, expected_cols, league_dir):
    """
    Clean a team stats CSV (shooting, passing_types, possession).

    Handles:
    - 2-row multi-level headers -> flat single header
    - Doubled column blocks (58 cols -> 29 real cols)
    - Missing index columns (league, season, team, game) in some rows
    """
    rows = read_raw_csv(filepath)
    if len(rows) < 3:
        logging.warning(f"  File too short: {filepath}")
        return False

    num_expected = len(expected_cols)
    # Number of data columns (excluding the 4 index cols: league, season, team, game)
    num_data_cols = num_expected - 4

    league_name = DIR_TO_LEAGUE.get(league_dir, "")

    # Detect header rows (first 2 rows are always headers)
    data_start = 2

    # Extract data rows
    data_rows = rows[data_start:]

    clean_data = []
    skipped = 0
    reconstructed = 0

    for row in data_rows:
        # Skip empty rows
        if not any(cell.strip() for cell in row):
            continue

        # Skip obvious header rows
        if is_header_like(row):
            skipped += 1
            continue

        # Determine the actual row type based on column count
        row_len = len(row)

        if row_len >= num_expected * 2 - 4:
            # Doubled columns (e.g., 58 cols for a 29-col file)
            # First 4 are index cols, next (num_data_cols) are data, rest is duplicate
            # Structure: [league,season,team,game, data...(num_data_cols), duplicate...]
            clean_row = row[:num_expected]
            clean_data.append(clean_row)

        elif row_len == num_expected:
            # Perfect match - has all columns including index
            clean_data.append(row[:num_expected])

        elif row_len == num_data_cols:
            # Missing index columns (league, season, team, game)
            # Reconstruct them from available data
            # In the data portion: col 0=date, col[-1]=match_report, col[-2]=time
            date_val = row[0] if row else ""
            season = get_season_from_date(date_val)

            # Try to extract team from match_report URL
            match_report = row[-1] if row else ""
            team = ""
            game = ""

            # Game is typically "date opponent-team" or similar
            # We'll construct it from date + opponent info
            opponent = row[7] if len(row) > 7 else ""  # opponent is at position 7 in data-only cols
            venue = row[3] if len(row) > 3 else ""  # venue at position 3

            # Try to extract team names from match_report URL
            # URL format: /en/matches/xxx/Team1-Team2-Date-League
            if match_report:
                url_match = re.search(r'/matches/[a-z0-9]+/(.+)$', match_report)
                if url_match:
                    match_desc = url_match.group(1)
                    # Remove date and league parts
                    # E.g., "Brentford-Arsenal-August-13-2021-Premier-League"
                    # We need to figure out which team this row is for
                    # If venue is 'Away', the first team in the URL is the opponent (home team)
                    # If venue is 'Home', the first team in the URL is this team
                    pass

            # Since we can't reliably extract team from URL (complex names with hyphens),
            # just leave team and game empty - they can be filled from schedule.csv later
            clean_row = [league_name, season, team, game] + row
            if len(clean_row) > num_expected:
                clean_row = clean_row[:num_expected]
            elif len(clean_row) < num_expected:
                clean_row.extend([''] * (num_expected - len(clean_row)))
            clean_data.append(clean_row)
            reconstructed += 1

        else:
            # Unknown length - try to pad/truncate
            if row_len < num_expected:
                # Could be data-only with slightly different col count
                if row_len >= num_data_cols - 2:
                    # Close enough to data-only, reconstruct index
                    date_val = row[0] if row else ""
                    season = get_season_from_date(date_val)
                    clean_row = [league_name, season, '', ''] + row
                    clean_row = clean_row[:num_expected]
                    if len(clean_row) < num_expected:
                        clean_row.extend([''] * (num_expected - len(clean_row)))
                    clean_data.append(clean_row)
                    reconstructed += 1
                else:
                    skipped += 1
            else:
                # Too many columns - take first num_expected
                clean_data.append(row[:num_expected])

    if skipped > 0:
        logging.info(f"    Skipped {skipped} header/malformed rows")
    if reconstructed > 0:
        logging.info(f"    Reconstructed index for {reconstructed} rows")

    # Write clean file
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(expected_cols)
        writer.writerows(clean_data)

    logging.info(f"    Saved {len(clean_data)} data rows with {num_expected} columns")
    return True


def clean_team_passing_file(filepath, league_dir):
    """
    Special handler for team_passing_stats.csv files.

    These have 36-col header but most data rows have 32 cols (missing league, season, team, game).
    The 32-col rows start with 'date' instead of 'league'.
    """
    rows = read_raw_csv(filepath)
    if len(rows) < 3:
        logging.warning(f"  File too short: {filepath}")
        return False

    expected_cols = TEAM_PASSING_COLS
    num_expected = len(expected_cols)  # 36
    num_data_cols = num_expected - 4  # 32

    league_name = DIR_TO_LEAGUE.get(league_dir, "")

    # Skip 2 header rows (row 1 = group headers, row 2 = sub-column names)
    data_rows = rows[2:]

    clean_data = []
    skipped = 0
    reconstructed = 0

    for row in data_rows:
        if not any(cell.strip() for cell in row):
            continue

        if is_header_like(row):
            skipped += 1
            continue

        row_len = len(row)

        if row_len == num_expected:
            # Full 36-col row with index columns
            # First cell should be a league name, not a date
            if re.match(r'^\d{4}-\d{2}-\d{2}$', row[0]):
                # Looks like a date in position 0 - this is actually a data-only row that got padded somehow
                clean_data.append(row[:num_expected])
            else:
                clean_data.append(row[:num_expected])

        elif row_len == num_data_cols:
            # Missing 4 index columns, reconstruct
            date_val = row[0] if row else ""
            season = get_season_from_date(date_val)
            clean_row = [league_name, season, '', ''] + row
            if len(clean_row) > num_expected:
                clean_row = clean_row[:num_expected]
            clean_data.append(clean_row)
            reconstructed += 1

        else:
            # Try to determine if it's data-only or full
            if row_len > num_expected:
                clean_data.append(row[:num_expected])
            elif row_len < num_data_cols:
                skipped += 1
            else:
                # Between 32 and 36 - probably data-only with some extras
                date_val = row[0] if row else ""
                if re.match(r'^\d{4}-\d{2}-\d{2}$', date_val):
                    # Starts with date, missing index
                    season = get_season_from_date(date_val)
                    clean_row = [league_name, season, '', ''] + row
                    clean_row = clean_row[:num_expected]
                    if len(clean_row) < num_expected:
                        clean_row.extend([''] * (num_expected - len(clean_row)))
                    clean_data.append(clean_row)
                    reconstructed += 1
                else:
                    # Pad
                    row.extend([''] * (num_expected - row_len))
                    clean_data.append(row[:num_expected])

    if skipped > 0:
        logging.info(f"    Skipped {skipped} header/malformed rows")
    if reconstructed > 0:
        logging.info(f"    Reconstructed index for {reconstructed} rows")

    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(expected_cols)
        writer.writerows(clean_data)

    logging.info(f"    Saved {len(clean_data)} data rows with {num_expected} columns")
    return True


def clean_player_summary_file(filepath, league_dir):
    """
    Special handler for player_summary_stats.csv files.

    These have a unique 3-row header structure:
    - Row 1: group names (empty for first 5, then 'Carries', 'Expected', 'Passes', ...)
    - Row 2: sub-column names (empty for first 5, then 'Carries', 'PrgC', 'npxG', ...)
    - Row 3: metadata row with 'league', 'season', 'game', 'team', 'player' (rest blank)
    - Rows 4+: actual data
    """
    rows = read_raw_csv(filepath)
    if len(rows) < 4:
        logging.warning(f"  File too short: {filepath}")
        return False

    expected_cols = PLAYER_SUMMARY_COLS
    num_expected = len(expected_cols)

    league_name = DIR_TO_LEAGUE.get(league_dir, "")

    # Data starts at row 4 (index 3), after the 3 header rows
    data_rows = rows[3:]

    clean_data = []
    skipped = 0

    for row in data_rows:
        if not any(cell.strip() for cell in row):
            continue

        # Skip repeated header/metadata rows
        if is_header_like(row):
            skipped += 1
            continue

        # Check if this looks like a valid data row
        # Valid data rows should have real values (league name, season, etc.)
        if len(row) > 0 and row[0] == '':
            skipped += 1
            continue

        if len(row) == num_expected:
            clean_data.append(row)
        elif len(row) < num_expected:
            row.extend([''] * (num_expected - len(row)))
            clean_data.append(row[:num_expected])
        elif len(row) > num_expected:
            clean_data.append(row[:num_expected])

    if skipped > 0:
        logging.info(f"    Skipped {skipped} header/empty rows")

    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(expected_cols)
        writer.writerows(clean_data)

    logging.info(f"    Saved {len(clean_data)} data rows with {num_expected} columns")
    return True


def verify_file(filepath, expected_num_cols):
    """Verify a cleaned file has no issues."""
    issues = []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        rows = list(reader)

    if len(rows) < 2:
        issues.append("File has fewer than 2 rows")
        return issues

    header = rows[0]
    if len(header) != expected_num_cols:
        issues.append(f"Header has {len(header)} cols, expected {expected_num_cols}")

    # Check for duplicate column names
    seen = set()
    for col in header:
        if col in seen:
            issues.append(f"Duplicate column: '{col}'")
        seen.add(col)

    # Check data rows
    bad_rows = 0
    for i, row in enumerate(rows[1:], 2):
        if len(row) != expected_num_cols:
            bad_rows += 1
            if bad_rows <= 3:
                issues.append(f"Row {i} has {len(row)} cols (expected {expected_num_cols})")

    if bad_rows > 3:
        issues.append(f"...and {bad_rows - 3} more rows with wrong column count")

    return issues


def clean_all_leagues():
    """Clean all corrupted CSV files across all leagues."""
    logging.info("=" * 70)
    logging.info("LEAGUE DATA CLEANUP")
    logging.info("=" * 70)

    # Create backup directory
    os.makedirs(BACKUP_DIR, exist_ok=True)
    logging.info(f"Backing up to {BACKUP_DIR}")

    total_files = 0
    cleaned_files = 0
    failed_files = []

    for league_dir in LEAGUES:
        league_path = os.path.join(RAW_DIR, league_dir)
        if not os.path.isdir(league_path):
            logging.warning(f"League directory not found: {league_path}")
            continue

        logging.info(f"\n{'='*50}")
        logging.info(f"  {league_dir}")
        logging.info(f"{'='*50}")

        for filename in sorted(os.listdir(league_path)):
            if not filename.endswith('.csv'):
                continue

            filepath = os.path.join(league_path, filename)
            file_type = detect_file_type(filename)

            if file_type == 'schedule':
                logging.info(f"\n  {filename}: SKIP (already clean)")
                continue

            total_files += 1
            logging.info(f"\n  {filename} ({file_type}):")

            # Backup
            backup_path = backup_file(filepath)
            logging.info(f"    Backed up")

            try:
                if file_type == 'shooting':
                    success = clean_team_stats_generic(filepath, TEAM_SHOOTING_COLS, league_dir)
                    expected_num = len(TEAM_SHOOTING_COLS)
                elif file_type == 'passing':
                    success = clean_team_passing_file(filepath, league_dir)
                    expected_num = len(TEAM_PASSING_COLS)
                elif file_type == 'passing_types':
                    success = clean_team_stats_generic(filepath, TEAM_PASSING_TYPES_COLS, league_dir)
                    expected_num = len(TEAM_PASSING_TYPES_COLS)
                elif file_type == 'possession':
                    success = clean_team_stats_generic(filepath, TEAM_POSSESSION_COLS, league_dir)
                    expected_num = len(TEAM_POSSESSION_COLS)
                elif file_type == 'player_summary':
                    success = clean_player_summary_file(filepath, league_dir)
                    expected_num = len(PLAYER_SUMMARY_COLS)
                else:
                    logging.warning(f"    Unknown file type, skipping")
                    continue

                if success:
                    # Verify
                    issues = verify_file(filepath, expected_num)
                    if issues:
                        logging.warning(f"    ⚠️  ISSUES: {issues}")
                        failed_files.append((filepath, issues))
                    else:
                        logging.info(f"    ✅ Clean")
                        cleaned_files += 1
                else:
                    failed_files.append((filepath, ["Clean function returned False"]))

            except Exception as e:
                logging.error(f"    ❌ Error: {e}")
                import traceback
                traceback.print_exc()
                failed_files.append((filepath, [str(e)]))
                # Restore from backup
                shutil.copy2(backup_path, filepath)
                logging.info(f"    Restored from backup")

    # Summary
    logging.info(f"\n{'='*70}")
    logging.info("SUMMARY")
    logging.info(f"{'='*70}")
    logging.info(f"Total stat files:      {total_files}")
    logging.info(f"Successfully cleaned:  {cleaned_files}")
    logging.info(f"Failed:                {len(failed_files)}")

    if failed_files:
        logging.info("\nFailed files:")
        for fpath, issues in failed_files:
            logging.info(f"  {os.path.relpath(fpath, BASE_DIR)}:")
            for issue in issues:
                logging.info(f"    - {issue}")

    return len(failed_files) == 0


if __name__ == "__main__":
    success = clean_all_leagues()
    exit(0 if success else 1)
