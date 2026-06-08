#!/usr/bin/env python3

#Alex Taylor
#June 7 2026
"""
stock_moving_averages.py

Interactive script to:
- Prompt the user to select one or more stock tickers (re-prompts on bad input)
- Download ~2 years of daily historical price data via yfinance
- Save raw and processed data as CSV files
- Compute 30-day, 60-day, and 90-day Simple Moving Averages (SMA)
- Save clean matplotlib plots as PNG files
- Open all plot windows "right away" once processing for the batch is complete
  (so you can view multiple graphs without blocking between tickers)
- After finishing, asks if you want to select more tickers (stays running)

Requirements:
    pip install pandas yfinance matplotlib

Usage:
    python stock_moving_averages.py
"""

import os
import sys
from datetime import datetime, timedelta
from typing import List, Optional

import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# =============================================================================
# Configuration
# =============================================================================
DEFAULT_YEARS = 2                    # Download last N years of data
SMA_WINDOWS = [30, 60, 90]           # SMA periods to calculate
OUTPUT_DIR = "stock_moving_averages"   # All generated CSVs and plots go into this sub-folder (keeps the main project root clean)
PLOT_STYLE = "seaborn-v0_8-whitegrid"  # Matplotlib style (falls back gracefully if unavailable)


def get_tickers_from_user() -> List[str]:
    """
    Prompt the user to enter one or more stock tickers.

    Accepts comma- or space-separated values (e.g. "AAPL, MSFT GOOGL" or "aapl msft").
    Keeps prompting until at least one valid ticker is provided.
    Returns a list of uppercase ticker symbols with duplicates removed while preserving order.
    """
    while True:
        print("\nEnter one or more stock tickers you want to analyze.")
        print("Separate multiple tickers with commas or spaces.")
        print("Examples: AAPL, MSFT, GOOGL    or    aapl msft googl")
        print("Press Enter on a blank line to cancel.")
        user_input = input("Tickers: ").strip()

        if not user_input:
            print("No tickers entered. Exiting.")
            sys.exit(0)

        # Split on commas and/or whitespace
        raw_tokens = [t.strip() for t in user_input.replace(",", " ").split()]
        # Uppercase and deduplicate while preserving order
        seen = set()
        tickers = []
        for token in raw_tokens:
            t = token.upper()
            if t and t not in seen:
                seen.add(t)
                tickers.append(t)

        if tickers:
            print(f"\nPreparing to analyze {len(tickers)} ticker(s): {', '.join(tickers)}\n")
            return tickers
        else:
            print("No valid tickers detected. Please try again (e.g. AAPL MSFT).")


def download_historical_data(ticker: str, years: int = DEFAULT_YEARS) -> Optional[pd.DataFrame]:
    """
    Download daily historical price data for a ticker using yfinance.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL')
        years: Number of years of history to request (default 2)

    Returns:
        DataFrame with daily OHLCV data (index = Date) if successful, else None.
    """
    print(f"[{ticker}] Downloading last {years} year(s) of daily data...")

    try:
        # Calculate start date to give a clean "last N years" window
        end_date = datetime.now()
        start_date = end_date - timedelta(days=int(years * 365.25))

        # Download data. Using start/end gives more predictable range than period=.
        df = yf.download(
            tickers=ticker,
            start=start_date.strftime("%Y-%m-%d"),
            end=end_date.strftime("%Y-%m-%d"),
            interval="1d",
            progress=False,
            auto_adjust=False,   # Keep raw Close and Adj Close for transparency
            threads=False        # More stable for single ticker in scripts
        )

        if df is None or df.empty:
            print(f"[{ticker}] ERROR: No data returned. Ticker may be invalid or delisted.")
            return None

        # yfinance sometimes returns a MultiIndex when a single ticker is requested.
        # Flatten to a simple DataFrame with standard columns.
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Ensure we have a proper DatetimeIndex
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        # Drop any rows that are completely NaN (rare)
        df = df.dropna(how="all")

        print(f"[{ticker}] Downloaded {len(df)} trading days "
              f"({df.index.min().date()} to {df.index.max().date()}).")
        return df

    except Exception as e:
        print(f"[{ticker}] ERROR during download: {e}")
        return None


def compute_sma(df: pd.DataFrame, windows: List[int] = SMA_WINDOWS) -> pd.DataFrame:
    """
    Compute Simple Moving Averages for the given windows on the 'Close' column.

    Args:
        df: DataFrame containing at least a 'Close' column.
        windows: List of integer window sizes (days).

    Returns:
        A copy of the input DataFrame with new columns: SMA_30, SMA_60, SMA_90, etc.
    """
    if "Close" not in df.columns:
        raise ValueError("DataFrame must contain a 'Close' column to compute SMAs.")

    df = df.copy()

    for window in windows:
        col_name = f"SMA_{window}"
        # Use min_periods=window so the SMA only becomes valid after a full window of data.
        # This is the conventional behavior for "N-day SMA".
        df[col_name] = df["Close"].rolling(window=window, min_periods=window).mean()

    return df


def save_dataframes(ticker: str, raw_df: pd.DataFrame, processed_df: pd.DataFrame) -> None:
    """
    Save the raw and processed DataFrames to CSV files in OUTPUT_DIR.

    Filenames:
        <TICKER>_raw.csv
        <TICKER>_processed.csv
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    raw_path = os.path.join(OUTPUT_DIR, f"{ticker}_raw.csv")
    processed_path = os.path.join(OUTPUT_DIR, f"{ticker}_processed.csv")

    try:
        raw_df.to_csv(raw_path, index=True, index_label="Date")
        print(f"[{ticker}] Saved raw data → {raw_path}")

        processed_df.to_csv(processed_path, index=True, index_label="Date")
        print(f"[{ticker}] Saved processed data (with SMAs) → {processed_path}")
    except Exception as e:
        print(f"[{ticker}] WARNING: Failed to save CSV file(s): {e}")


def create_and_save_plot(
    ticker: str,
    df: pd.DataFrame,
    windows: List[int] = SMA_WINDOWS,
    save_plot: bool = True
) -> None:
    """
    Generate a clean plot of Close price + the requested SMAs.

    Always saves the plot as a PNG file (if save_plot=True).
    The figure is left open so that a single plt.show() call at the end of
    the batch can open all plot windows "right away" after processing completes.
    This avoids blocking the script between tickers.
    """
    # Identify which SMA columns actually exist in the dataframe
    sma_cols = [f"SMA_{w}" for w in windows if f"SMA_{w}" in df.columns]
    if not sma_cols:
        print(f"[{ticker}] WARNING: No SMA columns found. Skipping plot.")
        return

    # Prepare a clean plotting dataframe (drop rows where Close is NaN)
    plot_df = df[["Close"] + sma_cols].dropna(subset=["Close"]).copy()

    if plot_df.empty:
        print(f"[{ticker}] WARNING: No valid Close data to plot.")
        return

    # Try to apply a nice style; fall back silently if unavailable
    try:
        plt.style.use(PLOT_STYLE)
    except Exception:
        pass  # Use default style

    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot closing price
    ax.plot(
        plot_df.index,
        plot_df["Close"],
        label="Close Price",
        linewidth=1.8,
        color="#1f77b4",   # A readable blue
        zorder=3
    )

    # Plot each SMA with distinct styling
    colors = ["#ff7f0e", "#2ca02c", "#d62728"]  # Orange, Green, Red
    linestyles = ["--", "-.", ":"]
    for i, col in enumerate(sma_cols):
        window = int(col.split("_")[1])
        ax.plot(
            plot_df.index,
            plot_df[col],
            label=f"{window}-Day SMA",
            linewidth=1.5,
            color=colors[i % len(colors)],
            linestyle=linestyles[i % len(linestyles)],
            alpha=0.9,
            zorder=2
        )

    # Formatting
    ax.set_title(f"{ticker} — Closing Price with Simple Moving Averages", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Price (USD)", fontsize=11)
    ax.legend(loc="best", frameon=True, fancybox=True, framealpha=0.95)
    ax.grid(True, alpha=0.3, linestyle="--")

    # Nice date formatting on x-axis
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=8))
    plt.xticks(rotation=30, ha="right")

    # Add a light note about data source
    fig.text(
        0.99, 0.01,
        "Data source: Yahoo Finance (yfinance)",
        ha="right", va="bottom",
        fontsize=8, color="gray", style="italic"
    )

    plt.tight_layout()

    # Save the figure (always do this unless explicitly disabled)
    if save_plot:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        plot_path = os.path.join(OUTPUT_DIR, f"{ticker}_moving_averages.png")
        try:
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            print(f"[{ticker}] Plot saved → {plot_path}")
        except Exception as e:
            print(f"[{ticker}] WARNING: Failed to save plot: {e}")

    # IMPORTANT: Do NOT call plt.show() here.
    # We leave the figure open and call plt.show() once after all tickers
    # have been processed. This lets all plots open "right away" together
    # as soon as the downloads and calculations finish.
    # We also do NOT close the figure here.


def process_ticker(ticker: str) -> bool:
    """
    Full pipeline for a single ticker:
    download → compute SMAs → save CSVs → generate plot.

    Returns True on success (data was obtained and processed), False otherwise.
    """
    # 1. Download
    raw_df = download_historical_data(ticker, years=DEFAULT_YEARS)
    if raw_df is None:
        return False

    # 2. Compute SMAs (on a copy so raw_df stays untouched)
    try:
        processed_df = compute_sma(raw_df, SMA_WINDOWS)
    except Exception as e:
        print(f"[{ticker}] ERROR computing SMAs: {e}")
        return False

    # 3. Save both versions
    save_dataframes(ticker, raw_df, processed_df)

    # 4. Plot (save PNG + prepare figure; actual display happens once after the full batch)
    create_and_save_plot(ticker, processed_df, SMA_WINDOWS)

    # Quick summary
    latest = processed_df["Close"].iloc[-1]
    print(f"[{ticker}] Latest Close: ${latest:,.2f}")
    for w in SMA_WINDOWS:
        col = f"SMA_{w}"
        if col in processed_df.columns and pd.notna(processed_df[col].iloc[-1]):
            val = processed_df[col].iloc[-1]
            print(f"[{ticker}] Latest {w}-Day SMA: ${val:,.2f}")
    print(f"[{ticker}] Done.\n" + "-" * 50 + "\n")
    return True


def main() -> None:
    """Entry point."""
    print("=" * 50)
    print("Stock Moving Averages Analyzer")
    print("=" * 50)

    while True:
        # 1. Get tickers from user (keeps prompting until valid input is given)
        tickers = get_tickers_from_user()

        # 2. Process each ticker (downloads, CSVs, and saves plots)
        success_count = 0
        for ticker in tickers:
            if process_ticker(ticker):
                success_count += 1

        # 3. Now that all work is done, open ALL plot windows at once.
        #    This makes the graphs appear "right away" as soon as analysis finishes,
        #    instead of blocking between individual tickers.
        if success_count > 0:
            print("\nOpening plot window(s)... (close the plot windows when you are finished viewing them)")
            try:
                plt.show()   # This displays every figure created during this batch
            except Exception:
                pass  # In case of a non-interactive backend in some environments

        # 4. Final summary for this batch
        print(f"\nCompleted: {success_count}/{len(tickers)} ticker(s) processed successfully.")
        if success_count < len(tickers):
            print("Some tickers failed. Check the error messages above.")
        print("All output files (CSVs + PNG plots) are in the current directory.")

        # 5. Offer to select more stocks (the "prompted to select" experience)
        print("\n" + "-" * 50)
        again = input("Would you like to analyze more tickers? (y/n): ").strip().lower()
        if again not in ("y", "yes"):
            print("\nGoodbye!")
            break
        # Loop back around for another selection prompt
        print("\n" + "=" * 50)


if __name__ == "__main__":
    main()
