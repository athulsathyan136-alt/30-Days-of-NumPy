
import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_FILE = DATA_DIR / "weather_data.csv"


# --------------------------------------------------
# 1. GENERATE SAMPLE WEATHER DATA
# --------------------------------------------------

def generate_weather_data():
    """
    Generate 365 days of illustrative weather data.
    A fixed random seed makes results reproducible.
    """

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)

    number_of_days = 365

    day_numbers = np.arange(number_of_days)

    # Simulated seasonal temperature pattern.
    seasonal_temperature = (
        27 + 5 * np.sin(
            2 * np.pi * (day_numbers - 100) / 365
        )
    )

    temperature = (
        seasonal_temperature
        + rng.normal(0, 2.5, number_of_days)
    )

    # Humidity generally varies independently in this sample.
    humidity = rng.uniform(35, 95, number_of_days)

    # Most days have low rainfall; some have heavy rainfall.
    rainfall = rng.gamma(1.5, 4, number_of_days)

    heavy_rain_mask = rng.random(number_of_days) < 0.12

    rainfall[heavy_rain_mask] += rng.uniform(
        15, 60, np.sum(heavy_rain_mask)
    )

    # Wind speed in kilometres per hour.
    wind_speed = rng.uniform(2, 35, number_of_days)

    start_date = date(2025, 1, 1)

    dates = [
        (start_date + timedelta(days=i)).isoformat()
        for i in range(number_of_days)
    ]

    with DATA_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Date",
            "Temperature",
            "Humidity",
            "Rainfall",
            "Wind_Speed"
        ])

        for i in range(number_of_days):
            writer.writerow([
                dates[i],
                round(temperature[i], 2),
                round(humidity[i], 2),
                round(rainfall[i], 2),
                round(wind_speed[i], 2)
            ])

    print("Weather dataset generated successfully!")
    print(f"Dataset location: {DATA_FILE}")


# --------------------------------------------------
# 2. LOAD WEATHER DATA
# --------------------------------------------------

def load_weather_data():
    """Load weather observations from the CSV file."""

    dates = []
    temperatures = []
    humidity = []
    rainfall = []
    wind_speed = []

    with DATA_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "Date",
            "Temperature",
            "Humidity",
            "Rainfall",
            "Wind_Speed"
        }

        if not reader.fieldnames or not required_columns.issubset(
            reader.fieldnames
        ):
            raise ValueError("The dataset has missing columns.")

        for row in reader:
            dates.append(row["Date"])

            temperatures.append(float(row["Temperature"]))
            humidity.append(float(row["Humidity"]))
            rainfall.append(float(row["Rainfall"]))
            wind_speed.append(float(row["Wind_Speed"]))

    if not dates:
        raise ValueError("The dataset is empty.")

    dates = np.array(dates)

    temperatures = np.array(temperatures, dtype=float)
    humidity = np.array(humidity, dtype=float)
    rainfall = np.array(rainfall, dtype=float)
    wind_speed = np.array(wind_speed, dtype=float)

    numeric_arrays = [
        temperatures,
        humidity,
        rainfall,
        wind_speed
    ]

    for array in numeric_arrays:
        if not np.all(np.isfinite(array)):
            raise ValueError("Invalid numeric values found.")

    if len(np.unique(dates)) != len(dates):
        raise ValueError("Duplicate dates found.")

    if np.any((humidity < 0) | (humidity > 100)):
        raise ValueError("Humidity must be between 0 and 100.")

    if np.any(rainfall < 0) or np.any(wind_speed < 0):
        raise ValueError("Rainfall and wind speed cannot be negative.")

    # Extract month number from ISO date strings.
    months = np.array([
        int(value.split("-")[1])
        for value in dates
    ])

    return (
        dates,
        months,
        temperatures,
        humidity,
        rainfall,
        wind_speed
    )


# --------------------------------------------------
# 3. GENERAL WEATHER ANALYSIS
# --------------------------------------------------

def analyze_weather(data):
    """Calculate general weather statistics."""

    (
        dates,
        months,
        temperatures,
        humidity,
        rainfall,
        wind_speed
    ) = data

    results = {
        "total_days": len(dates),

        "average_temperature": np.mean(temperatures),
        "maximum_temperature": np.max(temperatures),
        "minimum_temperature": np.min(temperatures),

        "temperature_std": np.std(temperatures),

        "average_humidity": np.mean(humidity),

        "total_rainfall": np.sum(rainfall),
        "average_rainfall": np.mean(rainfall),

        "average_wind_speed": np.mean(wind_speed),
        "maximum_wind_speed": np.max(wind_speed),

        "hot_days": np.where(temperatures > 35)[0],

        "heavy_rain_days": np.where(rainfall > 20)[0],

        "high_humidity_days": np.where(humidity > 80)[0],

        "hottest_day": np.argmax(temperatures),
        "coldest_day": np.argmin(temperatures),

        "rainy_days": np.where(rainfall > 0)[0]
    }

    return results


# --------------------------------------------------
# 4. MONTHLY WEATHER ANALYSIS
# --------------------------------------------------

def analyze_monthly_weather(data):
    """Calculate weather statistics for each month."""

    (
        dates,
        months,
        temperatures,
        humidity,
        rainfall,
        wind_speed
    ) = data

    monthly_results = []

    month_names = [
        "January", "February", "March",
        "April", "May", "June",
        "July", "August", "September",
        "October", "November", "December"
    ]

    for month_number in range(1, 13):

        # Boolean indexing selects observations for this month.
        mask = months == month_number

        monthly_temperatures = temperatures[mask]
        monthly_rainfall = rainfall[mask]
        monthly_humidity = humidity[mask]
        monthly_wind = wind_speed[mask]

        monthly_results.append({
            "month_number": month_number,
            "month_name": month_names[month_number - 1],

            "days": np.sum(mask),

            "average_temperature": np.mean(
                monthly_temperatures
            ),

            "maximum_temperature": np.max(
                monthly_temperatures
            ),

            "minimum_temperature": np.min(
                monthly_temperatures
            ),

            "total_rainfall": np.sum(
                monthly_rainfall
            ),

            "average_humidity": np.mean(
                monthly_humidity
            ),

            "average_wind_speed": np.mean(
                monthly_wind
            )
        })

    return monthly_results


# --------------------------------------------------
# 5. DISPLAY GENERAL RESULTS
# --------------------------------------------------

def display_general_results(results, data):

    dates = data[0]

    print("\n" + "=" * 55)
    print("WEATHER DATA ANALYSIS")
    print("=" * 55)

    print(f"Total days: {results['total_days']}")

    print(
        f"Average temperature: "
        f"{results['average_temperature']:.2f} °C"
    )

    print(
        f"Maximum temperature: "
        f"{results['maximum_temperature']:.2f} °C"
    )

    print(
        f"Minimum temperature: "
        f"{results['minimum_temperature']:.2f} °C"
    )

    print(
        f"Temperature standard deviation: "
        f"{results['temperature_std']:.2f}"
    )

    print(
        f"Average humidity: "
        f"{results['average_humidity']:.2f}%"
    )

    print(
        f"Total rainfall: "
        f"{results['total_rainfall']:.2f} mm"
    )

    print(
        f"Average rainfall: "
        f"{results['average_rainfall']:.2f} mm"
    )

    print(
        f"Average wind speed: "
        f"{results['average_wind_speed']:.2f} km/h"
    )

    print(
        f"Maximum wind speed: "
        f"{results['maximum_wind_speed']:.2f} km/h"
    )

    print(
        f"Hot days above 35°C: "
        f"{len(results['hot_days'])}"
    )

    print(
        f"Heavy rainfall days above 20 mm: "
        f"{len(results['heavy_rain_days'])}"
    )

    print(
        f"High humidity days above 80%: "
        f"{len(results['high_humidity_days'])}"
    )

    hottest = results["hottest_day"]
    coldest = results["coldest_day"]

    print("\nHottest day:")
    print(
        f"{dates[hottest]} - "
        f"{data[2][hottest]:.2f} °C"
    )

    print("\nColdest day:")
    print(
        f"{dates[coldest]} - "
        f"{data[2][coldest]:.2f} °C"
    )


# --------------------------------------------------
# 6. DISPLAY MONTHLY RESULTS
# --------------------------------------------------

def display_monthly_results(monthly_results):

    print("\n" + "=" * 75)
    print("MONTHLY WEATHER SUMMARY")
    print("=" * 75)

    print(
        f"{'Month':<12}"
        f"{'Avg Temp':<14}"
        f"{'Max Temp':<14}"
        f"{'Rainfall':<14}"
        f"{'Humidity':<12}"
    )

    print("-" * 75)

    for item in monthly_results:

        print(
            f"{item['month_name']:<12}"
            f"{item['average_temperature']:<14.2f}"
            f"{item['maximum_temperature']:<14.2f}"
            f"{item['total_rainfall']:<14.2f}"
            f"{item['average_humidity']:<12.2f}"
        )

    hottest_month = max(
        monthly_results,
        key=lambda item: item["average_temperature"]
    )

    coldest_month = min(
        monthly_results,
        key=lambda item: item["average_temperature"]
    )

    wettest_month = max(
        monthly_results,
        key=lambda item: item["total_rainfall"]
    )

    print("\nHottest month:", hottest_month["month_name"])
    print("Coldest month:", coldest_month["month_name"])
    print("Wettest month:", wettest_month["month_name"])


# --------------------------------------------------
# 7. SAVE DAILY ANALYSIS
# --------------------------------------------------

def save_daily_analysis(data, results):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "daily_weather_analysis.csv"

    (
        dates,
        months,
        temperatures,
        humidity,
        rainfall,
        wind_speed
    ) = data

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Date",
            "Temperature",
            "Humidity",
            "Rainfall",
            "Wind_Speed",
            "Hot_Day",
            "Heavy_Rain_Day"
        ])

        for i in range(len(dates)):

            writer.writerow([
                dates[i],
                temperatures[i],
                humidity[i],
                rainfall[i],
                wind_speed[i],
                temperatures[i] > 35,
                rainfall[i] > 20
            ])

    print(f"\nDaily analysis saved: {output_file}")


# --------------------------------------------------
# 8. SAVE MONTHLY ANALYSIS
# --------------------------------------------------

def save_monthly_analysis(monthly_results):

    output_file = OUTPUT_DIR / "monthly_weather_summary.csv"

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Month",
            "Days",
            "Average_Temperature",
            "Maximum_Temperature",
            "Minimum_Temperature",
            "Total_Rainfall",
            "Average_Humidity",
            "Average_Wind_Speed"
        ])

        for item in monthly_results:

            writer.writerow([
                item["month_name"],
                item["days"],
                item["average_temperature"],
                item["maximum_temperature"],
                item["minimum_temperature"],
                item["total_rainfall"],
                item["average_humidity"],
                item["average_wind_speed"]
            ])

    print(f"Monthly summary saved: {output_file}")


# --------------------------------------------------
# 9. GENERATE FINAL REPORT
# --------------------------------------------------

def generate_report(results, monthly_results):

    report_file = OUTPUT_DIR / "weather_report.txt"

    hottest_month = max(
        monthly_results,
        key=lambda item: item["average_temperature"]
    )

    coldest_month = min(
        monthly_results,
        key=lambda item: item["average_temperature"]
    )

    wettest_month = max(
        monthly_results,
        key=lambda item: item["total_rainfall"]
    )

    with report_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        file.write("WEATHER DATA ANALYSIS REPORT\n")
        file.write("=" * 40 + "\n\n")

        file.write(
            f"Total days analyzed: {results['total_days']}\n"
        )

        file.write(
            f"Average temperature: "
            f"{results['average_temperature']:.2f} °C\n"
        )

        file.write(
            f"Maximum temperature: "
            f"{results['maximum_temperature']:.2f} °C\n"
        )

        file.write(
            f"Minimum temperature: "
            f"{results['minimum_temperature']:.2f} °C\n"
        )

        file.write(
            f"Average humidity: "
            f"{results['average_humidity']:.2f}%\n"
        )

        file.write(
            f"Total rainfall: "
            f"{results['total_rainfall']:.2f} mm\n"
        )

        file.write(
            f"Hot days: {len(results['hot_days'])}\n"
        )

        file.write(
            f"Heavy rainfall days: "
            f"{len(results['heavy_rain_days'])}\n"
        )

        file.write(
            f"Hottest month: {hottest_month['month_name']}\n"
        )

        file.write(
            f"Coldest month: {coldest_month['month_name']}\n"
        )

        file.write(
            f"Wettest month: {wettest_month['month_name']}\n"
        )

        file.write(
            "\nThis report uses simulated educational data, "
            "not actual weather observations.\n"
        )

    print(f"Final report saved: {report_file}")


# --------------------------------------------------
# 10. MAIN FUNCTION
# --------------------------------------------------

def main():

    print("Starting Weather Data Analysis Project...")

    generate_weather_data()

    data = load_weather_data()

    results = analyze_weather(data)

    monthly_results = analyze_monthly_weather(data)

    display_general_results(results, data)

    display_monthly_results(monthly_results)

    save_daily_analysis(data, results)

    save_monthly_analysis(monthly_results)

    generate_report(results, monthly_results)

    print("\n" + "=" * 55)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("=" * 55)


if __name__ == "__main__":
    main()
