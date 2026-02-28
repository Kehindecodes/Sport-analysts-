"""
Utility functions for fetching and processing FBRef data.
"""
import pandas as pd


def flatten_multiindex_columns(df):
    """
    Flatten a DataFrame with MultiIndex columns from soccerdata FBRef.

    Converts MultiIndex columns like ('Standard', 'Gls') into flat names like 'Standard_Gls'.
    Handles 'Unnamed:' prefixes by stripping them, leaving standalone column names.

    Args:
        df: DataFrame with potentially MultiIndex columns

    Returns:
        DataFrame with flat string column names
    """
    if not isinstance(df.columns, pd.MultiIndex):
        return df

    new_columns = []
    for col in df.columns:
        parts = []
        for level in col:
            level_str = str(level).strip()
            # Skip 'Unnamed:' levels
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

    # Deduplicate column names if any remain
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
    """
    Prepare a DataFrame from soccerdata for CSV export.

    Resets the MultiIndex, flattens column names, and ensures clean output.

    Args:
        df: DataFrame from soccerdata (may have MultiIndex columns and/or index)

    Returns:
        DataFrame ready for .to_csv(index=False)
    """
    # Reset index to move league/season/team/game from index to columns
    df = df.reset_index()

    # Flatten MultiIndex columns
    df = flatten_multiindex_columns(df)

    return df
