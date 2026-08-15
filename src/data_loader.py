"""
data_loader.py

Loads the raw S&P 500 daily OHLCV dataset and returns a clean, standardized
DataFrame ready for the preprocessing pipeline.

DATA SOURCE
-----------
File:   data/raw/sp500_daily_1950_2018.csv
Origin: https://github.com/vijinho/sp500 (daily OHLCV mirrored from Yahoo
        Finance; MIT-style open repo). Downloaded and verified on
        2026-08-14.
Coverage: 1950-01-03 to 2018-12-21 (verified: zero duplicate dates, zero
          nulls, chronologically sorted, no zero/negative prices, no gaps
          beyond weekends/holidays).

ASSUMPTIONS / LIMITATIONS (documented up front, not discovered later)
-----------------------------------------------------------------------
- This is index-level OHLCV for the S&P 500, not NIFTY 50. NIFTY 50 was the
  preferred asset per the original brief, but no reproducible, verifiable,
  long-history, index-level daily OHLC NIFTY 50 dataset could be sourced in
  this environment (see README for the full explanation).
- Data ends 2018-12-21. There is no post-2018 data in this pipeline. This
  means the backtest cannot speak to anything after that date (COVID crash,
  2022 rate-hike selloff, etc. are NOT included).
- "Volume" here is aggregate US market volume as reported by Yahoo Finance
  for the ^GSPC series; it is not a tradable-instrument volume figure.
"""

from pathlib import Path
import pandas as pd

RAW_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "sp500_daily_1950_2018.csv"

REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]


def load_raw_sp500(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """
    Load the raw S&P 500 CSV and return a standardized DataFrame with:
        - Date as a proper datetime index (sorted ascending)
        - Columns: Open, High, Low, Close, Adj Close, Volume
        - The synthetic 'id' column from the source file dropped

    Raises
    ------
    FileNotFoundError
        If the raw CSV is missing.
    ValueError
        If required columns are missing from the source file.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data file not found at {path}. "
            "Expected the S&P 500 CSV sourced from github.com/vijinho/sp500."
        )

    df = pd.read_csv(path)

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Raw data is missing expected columns: {missing_cols}")

    df["Date"] = pd.to_datetime(df["Date"])
    df = df[REQUIRED_COLUMNS].copy()
    df = df.sort_values("Date").reset_index(drop=True)
    df = df.set_index("Date")

    return df


def validate_data(df: pd.DataFrame) -> dict:
    """
    Run data-quality checks and return a report dict. Does NOT silently fix
    anything -- this is purely diagnostic so issues are visible and
    documented rather than hidden.
    """
    report = {}

    report["n_rows"] = len(df)
    report["date_range"] = (df.index.min(), df.index.max())
    report["duplicate_dates"] = int(df.index.duplicated().sum())
    report["is_sorted_ascending"] = bool(df.index.is_monotonic_increasing)
    report["null_counts"] = df.isnull().sum().to_dict()

    # Non-positive prices would indicate corrupted data
    price_cols = ["Open", "High", "Low", "Close", "Adj Close"]
    report["non_positive_prices"] = int((df[price_cols] <= 0).any(axis=1).sum())

    # Gaps between consecutive trading days (in calendar days)
    day_diffs = df.index.to_series().diff().dt.days
    report["max_gap_days"] = float(day_diffs.max()) if len(day_diffs.dropna()) else None
    report["gaps_over_5_days"] = int((day_diffs > 5).sum())

    # High >= Low sanity check (should always hold for valid OHLC data)
    report["high_lt_low_rows"] = int((df["High"] < df["Low"]).sum())

    return report


if __name__ == "__main__":
    data = load_raw_sp500()
    report = validate_data(data)

    print("=== S&P 500 Data Load Report ===")
    for k, v in report.items():
        print(f"{k}: {v}")

    print("\nHead:")
    print(data.head())
    print("\nTail:")
    print(data.tail())
