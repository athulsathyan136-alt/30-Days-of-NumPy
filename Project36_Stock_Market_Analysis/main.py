
import csv
from pathlib import Path

import numpy as np


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "stock_data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

TRADING_DAYS = 252


# ============================================================
# 2. LOAD STOCK DATA
# ============================================================

def load_stock_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    dates = []
    opening_prices = []
    high_prices = []
    low_prices = []
    closing_prices = []
    volumes = []

    with open(
        DATA_PATH,
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "Date",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
        }

        if not reader.fieldnames or not required_columns.issubset(
            set(reader.fieldnames)
        ):
            raise ValueError(
                "CSV must contain Date, Open, High, Low, Close and Volume."
            )

        for row in reader:

            try:

                date = row["Date"].strip()

                open_price = float(row["Open"])
                high_price = float(row["High"])
                low_price = float(row["Low"])
                close_price = float(row["Close"])
                volume = float(row["Volume"])

                values = [
                    open_price,
                    high_price,
                    low_price,
                    close_price,
                    volume,
                ]

                if not all(np.isfinite(values)):
                    continue

                if min(
                    open_price,
                    high_price,
                    low_price,
                    close_price,
                ) <= 0:
                    continue

                if volume < 0:
                    continue

                dates.append(date)
                opening_prices.append(open_price)
                high_prices.append(high_price)
                low_prices.append(low_price)
                closing_prices.append(close_price)
                volumes.append(volume)

            except (ValueError, TypeError):
                continue

    if len(dates) < 31:
        raise ValueError(
            "At least 31 valid trading records are required."
        )

    # Convert data into NumPy arrays.
    dates = np.array(dates, dtype=str)

    opening_prices = np.array(
        opening_prices,
        dtype=np.float64,
    )

    high_prices = np.array(
        high_prices,
        dtype=np.float64,
    )

    low_prices = np.array(
        low_prices,
        dtype=np.float64,
    )

    closing_prices = np.array(
        closing_prices,
        dtype=np.float64,
    )

    volumes = np.array(
        volumes,
        dtype=np.float64,
    )

    # Sort by date, oldest first.
    order = np.argsort(dates)

    dates = dates[order]
    opening_prices = opening_prices[order]
    high_prices = high_prices[order]
    low_prices = low_prices[order]
    closing_prices = closing_prices[order]
    volumes = volumes[order]

    # Reject duplicate dates.
    if len(np.unique(dates)) != len(dates):
        raise ValueError(
            "Duplicate dates detected in the dataset."
        )

    if np.any(
        high_prices < np.maximum(opening_prices, closing_prices)
    ):
        raise ValueError(
            "Some high prices are lower than opening or closing prices."
        )

    if np.any(
        low_prices > np.minimum(opening_prices, closing_prices)
    ):
        raise ValueError(
            "Some low prices are higher than opening or closing prices."
        )

    print("\nDATASET INFORMATION")
    print("-" * 50)
    print("Trading records:", len(dates))
    print("First date:", dates[0])
    print("Last date:", dates[-1])

    return (
        dates,
        opening_prices,
        high_prices,
        low_prices,
        closing_prices,
        volumes,
    )


# ============================================================
# 3. DAILY RETURNS
# ============================================================

def calculate_daily_returns(closing_prices):

    returns = (
        closing_prices[1:] / closing_prices[:-1]
    ) - 1

    return returns


# ============================================================
# 4. CUMULATIVE RETURNS
# ============================================================

def calculate_cumulative_returns(returns):

    cumulative_returns = (
        np.cumprod(1 + returns) - 1
    )

    return cumulative_returns


# ============================================================
# 5. MOVING AVERAGE
# ============================================================

def calculate_moving_average(prices, window):

    if window <= 0 or window > len(prices):
        raise ValueError("Invalid moving average window.")

    weights = np.ones(window) / window

    moving_average = np.convolve(
        prices,
        weights,
        mode="valid",
    )

    return moving_average


# ============================================================
# 6. VOLATILITY
# ============================================================

def calculate_volatility(returns):

    daily_volatility = np.std(
        returns,
        ddof=1,
    )

    annualized_volatility = (
        daily_volatility * np.sqrt(TRADING_DAYS)
    )

    return daily_volatility, annualized_volatility


# ============================================================
# 7. MAXIMUM DRAWDOWN
# ============================================================

def calculate_maximum_drawdown(closing_prices):

    running_peak = np.maximum.accumulate(
        closing_prices
    )

    drawdowns = (
        closing_prices / running_peak
    ) - 1

    maximum_drawdown = np.min(
        drawdowns
    )

    return maximum_drawdown, drawdowns


# ============================================================
# 8. VOLUME ANALYSIS
# ============================================================

def analyze_volume(volumes):

    average_volume = np.mean(volumes)
    maximum_volume = np.max(volumes)
    minimum_volume = np.min(volumes)

    return (
        average_volume,
        maximum_volume,
        minimum_volume,
    )


# ============================================================
# 9. BEST AND WORST TRADING DAYS
# ============================================================

def analyze_best_and_worst_days(dates, returns):

    best_index = np.argmax(returns)
    worst_index = np.argmin(returns)

    # Returns begin one trading day after the first price.
    best_date = dates[best_index + 1]
    worst_date = dates[worst_index + 1]

    return (
        best_date,
        returns[best_index],
        worst_date,
        returns[worst_index],
    )


# ============================================================
# 10. SAVE DAILY ANALYSIS
# ============================================================

def save_daily_analysis(
    dates,
    closing_prices,
    returns,
    cumulative_returns,
    drawdowns,
):

    output_path = (
        OUTPUT_DIR / "daily_stock_analysis.csv"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Date",
            "Close",
            "Daily_Return",
            "Cumulative_Return",
            "Drawdown",
        ])

        for index in range(len(returns)):

            writer.writerow([
                dates[index + 1],
                round(float(closing_prices[index + 1]), 4),
                round(float(returns[index]), 6),
                round(float(cumulative_returns[index]), 6),
                round(float(drawdowns[index + 1]), 6),
            ])

    print("\nSaved:", output_path)


# ============================================================
# 11. SAVE MOVING AVERAGES
# ============================================================

def save_moving_averages(
    dates,
    closing_prices,
    moving_average_7,
    moving_average_30,
):

    output_path = (
        OUTPUT_DIR / "moving_averages.csv"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Date",
            "Close",
            "MA_7",
            "MA_30",
        ])

        for index in range(len(moving_average_30)):

            original_index = index + 29

            writer.writerow([
                dates[original_index],
                round(float(closing_prices[original_index]), 4),
                round(float(moving_average_7[index + 22]), 4),
                round(float(moving_average_30[index]), 4),
            ])

    print("Saved:", output_path)


# ============================================================
# 12. SAVE REPORT
# ============================================================

def save_report(
    dates,
    closing_prices,
    returns,
    daily_volatility,
    annualized_volatility,
    maximum_drawdown,
    average_volume,
    maximum_volume,
    minimum_volume,
    best_date,
    best_return,
    worst_date,
    worst_return,
):

    output_path = (
        OUTPUT_DIR / "stock_analysis_report.txt"
    )

    total_return = (
        closing_prices[-1] / closing_prices[0]
    ) - 1

    average_daily_return = np.mean(returns)

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "STOCK MARKET ANALYSIS REPORT\n"
        )

        file.write("=" * 55 + "\n\n")

        file.write(f"Start date: {dates[0]}\n")
        file.write(f"End date: {dates[-1]}\n")

        file.write(
            f"Initial closing price: {closing_prices[0]:.2f}\n"
        )

        file.write(
            f"Final closing price: {closing_prices[-1]:.2f}\n\n"
        )

        file.write("RETURN ANALYSIS\n")
        file.write("-" * 35 + "\n")

        file.write(
            f"Total return: {total_return:.4%}\n"
        )

        file.write(
            f"Average daily return: {average_daily_return:.4%}\n"
        )

        file.write(
            f"Best trading day: {best_date} ({best_return:.4%})\n"
        )

        file.write(
            f"Worst trading day: {worst_date} ({worst_return:.4%})\n\n"
        )

        file.write("RISK ANALYSIS\n")
        file.write("-" * 35 + "\n")

        file.write(
            f"Daily volatility: {daily_volatility:.4%}\n"
        )

        file.write(
            f"Annualized volatility: {annualized_volatility:.4%}\n"
        )

        file.write(
            f"Maximum drawdown: {maximum_drawdown:.4%}\n\n"
        )

        file.write("VOLUME ANALYSIS\n")
        file.write("-" * 35 + "\n")

        file.write(
            f"Average volume: {average_volume:.0f}\n"
        )

        file.write(
            f"Maximum volume: {maximum_volume:.0f}\n"
        )

        file.write(
            f"Minimum volume: {minimum_volume:.0f}\n"
        )

    print("Saved:", output_path)


# ============================================================
# 13. MAIN FUNCTION
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 60)
    print("STOCK MARKET DATA ANALYSIS USING NUMPY")
    print("=" * 60)

    (
        dates,
        opening_prices,
        high_prices,
        low_prices,
        closing_prices,
        volumes,
    ) = load_stock_data()

    # Daily returns.
    returns = calculate_daily_returns(
        closing_prices
    )

    # Cumulative returns.
    cumulative_returns = calculate_cumulative_returns(
        returns
    )

    # Moving averages.
    moving_average_7 = calculate_moving_average(
        closing_prices,
        7,
    )

    moving_average_30 = calculate_moving_average(
        closing_prices,
        30,
    )

    # Volatility.
    (
        daily_volatility,
        annualized_volatility,
    ) = calculate_volatility(returns)

    # Maximum drawdown.
    (
        maximum_drawdown,
        drawdowns,
    ) = calculate_maximum_drawdown(
        closing_prices
    )

    # Trading volume.
    (
        average_volume,
        maximum_volume,
        minimum_volume,
    ) = analyze_volume(volumes)

    # Best and worst days.
    (
        best_date,
        best_return,
        worst_date,
        worst_return,
    ) = analyze_best_and_worst_days(
        dates,
        returns,
    )

    # Display results.
    total_return = (
        closing_prices[-1] / closing_prices[0]
    ) - 1

    print("\nSTOCK PERFORMANCE")
    print("-" * 50)
    print(f"Initial price: {closing_prices[0]:.2f}")
    print(f"Final price: {closing_prices[-1]:.2f}")
    print(f"Total return: {total_return:.4%}")

    print("\nMOVING AVERAGES")
    print("-" * 50)
    print(f"Latest 7-day MA: {moving_average_7[-1]:.2f}")
    print(f"Latest 30-day MA: {moving_average_30[-1]:.2f}")

    print("\nRISK ANALYSIS")
    print("-" * 50)
    print(f"Daily volatility: {daily_volatility:.4%}")
    print(f"Annualized volatility: {annualized_volatility:.4%}")
    print(f"Maximum drawdown: {maximum_drawdown:.4%}")

    print("\nVOLUME ANALYSIS")
    print("-" * 50)
    print(f"Average volume: {average_volume:.0f}")
    print(f"Maximum volume: {maximum_volume:.0f}")
    print(f"Minimum volume: {minimum_volume:.0f}")

    print("\nTRADING DAY ANALYSIS")
    print("-" * 50)
    print(f"Best day: {best_date} ({best_return:.4%})")
    print(f"Worst day: {worst_date} ({worst_return:.4%})")

    # Save analysis.
    save_daily_analysis(
        dates,
        closing_prices,
        returns,
        cumulative_returns,
        drawdowns,
    )

    save_moving_averages(
        dates,
        closing_prices,
        moving_average_7,
        moving_average_30,
    )

    save_report(
        dates,
        closing_prices,
        returns,
        daily_volatility,
        annualized_volatility,
        maximum_drawdown,
        average_volume,
        maximum_volume,
        minimum_volume,
        best_date,
        best_return,
        worst_date,
        worst_return,
    )

    print("\nPROJECT COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
