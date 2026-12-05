
import csv
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "properties.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_data():
    """Read property information from the CSV file."""

    with DATA_FILE.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("The dataset is empty.")

    property_ids = np.array([row["Property_ID"] for row in rows])
    cities = np.array([row["City"] for row in rows])

    purchase_price = np.array(
        [float(row["Purchase_Price"]) for row in rows]
    )

    monthly_rent = np.array(
        [float(row["Monthly_Rent"]) for row in rows]
    )

    monthly_expenses = np.array(
        [float(row["Monthly_Expenses"]) for row in rows]
    )

    annual_tax = np.array(
        [float(row["Annual_Tax"]) for row in rows]
    )

    annual_insurance = np.array(
        [float(row["Annual_Insurance"]) for row in rows]
    )

    annual_maintenance = np.array(
        [float(row["Annual_Maintenance"]) for row in rows]
    )

    vacancy_rate = np.array(
        [float(row["Vacancy_Rate"]) for row in rows]
    )

    annual_mortgage = np.array(
        [float(row["Annual_Mortgage"]) for row in rows]
    )

    numeric_arrays = [
        purchase_price,
        monthly_rent,
        monthly_expenses,
        annual_tax,
        annual_insurance,
        annual_maintenance,
        vacancy_rate,
        annual_mortgage,
    ]

    for array in numeric_arrays:
        if not np.all(np.isfinite(array)):
            raise ValueError("The dataset contains invalid numeric values.")

    if np.any(purchase_price <= 0):
        raise ValueError("Purchase prices must be positive.")

    if np.any(monthly_rent < 0) or np.any(monthly_expenses < 0):
        raise ValueError("Rent and expenses cannot be negative.")

    if np.any((vacancy_rate < 0) | (vacancy_rate > 100)):
        raise ValueError("Vacancy rates must be between 0 and 100.")

    return (
        property_ids,
        cities,
        purchase_price,
        monthly_rent,
        monthly_expenses,
        annual_tax,
        annual_insurance,
        annual_maintenance,
        vacancy_rate,
        annual_mortgage,
    )


def analyze_properties(data):
    """Calculate financial metrics using NumPy."""

    (
        property_ids,
        cities,
        purchase_price,
        monthly_rent,
        monthly_expenses,
        annual_tax,
        annual_insurance,
        annual_maintenance,
        vacancy_rate,
        annual_mortgage,
    ) = data

    annual_gross_rent = monthly_rent * 12

    vacancy_loss = annual_gross_rent * (vacancy_rate / 100)

    operating_expenses = (
        monthly_expenses * 12
        + annual_tax
        + annual_insurance
        + annual_maintenance
    )

    net_operating_income = (
        annual_gross_rent
        - vacancy_loss
        - operating_expenses
    )

    cap_rate = (
        net_operating_income / purchase_price
    ) * 100

    annual_cash_flow = net_operating_income - annual_mortgage

    cash_flow_yield = (
        annual_cash_flow / purchase_price
    ) * 100

    break_even_occupancy = (
        (operating_expenses + annual_mortgage)
        / annual_gross_rent
    ) * 100

    return {
        "property_ids": property_ids,
        "cities": cities,
        "purchase_price": purchase_price,
        "annual_gross_rent": annual_gross_rent,
        "operating_expenses": operating_expenses,
        "net_operating_income": net_operating_income,
        "cap_rate": cap_rate,
        "annual_cash_flow": annual_cash_flow,
        "cash_flow_yield": cash_flow_yield,
        "break_even_occupancy": break_even_occupancy,
    }


def display_results(results):
    """Display the property analysis."""

    print("\nREAL ESTATE INVESTMENT ANALYSIS")
    print("=" * 65)

    for index, property_id in enumerate(results["property_ids"]):
        print(f"\nProperty: {property_id}")
        print(f"City: {results['cities'][index]}")
        print(f"Purchase Price: {results['purchase_price'][index]:,.2f}")
        print(f"Annual Gross Rent: {results['annual_gross_rent'][index]:,.2f}")
        print(
            f"Net Operating Income: "
            f"{results['net_operating_income'][index]:,.2f}"
        )
        print(f"Cap Rate: {results['cap_rate'][index]:.2f}%")
        print(
            f"Annual Cash Flow: "
            f"{results['annual_cash_flow'][index]:,.2f}"
        )
        print(
            f"Annual Cash-Flow Yield: "
            f"{results['cash_flow_yield'][index]:.2f}%"
        )
        print(
            f"Break-Even Occupancy: "
            f"{results['break_even_occupancy'][index]:.2f}%"
        )


def save_results(results):
    """Save the analysis as a CSV file."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "property_analysis.csv"

    headers = [
        "Property_ID",
        "City",
        "Purchase_Price",
        "Annual_Gross_Rent",
        "Operating_Expenses",
        "Net_Operating_Income",
        "Cap_Rate_Percent",
        "Annual_Cash_Flow",
        "Cash_Flow_Yield_Percent",
        "Break_Even_Occupancy_Percent",
    ]

    with output_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headers)

        for i in range(len(results["property_ids"])):
            writer.writerow([
                results["property_ids"][i],
                results["cities"][i],
                results["purchase_price"][i],
                results["annual_gross_rent"][i],
                results["operating_expenses"][i],
                results["net_operating_income"][i],
                results["cap_rate"][i],
                results["annual_cash_flow"][i],
                results["cash_flow_yield"][i],
                results["break_even_occupancy"][i],
            ])

    print(f"\nResults saved to: {output_file}")


def show_top_properties(results):
    """Rank properties by cap rate."""

    ranking = np.argsort(results["cap_rate"])[::-1]

    print("\nTOP 5 PROPERTIES BY CAP RATE")
    print("=" * 45)

    for rank, index in enumerate(ranking[:5], start=1):
        print(
            f"{rank}. {results['property_ids'][index]} "
            f"({results['cities'][index]}) - "
            f"{results['cap_rate'][index]:.2f}%"
        )

    best_index = ranking[0]

    print("\nHighest cap-rate property:")
    print(results["property_ids"][best_index])
    print(f"City: {results['cities'][best_index]}")
    print(f"Cap Rate: {results['cap_rate'][best_index]:.2f}%")


def save_report(results):
    """Save a short summary report."""

    report_file = OUTPUT_DIR / "investment_report.txt"

    positive_cash_flow = np.sum(
        results["annual_cash_flow"] > 0
    )

    average_cap_rate = np.mean(results["cap_rate"])
    average_cash_flow = np.mean(results["annual_cash_flow"])

    best_index = np.argmax(results["cap_rate"])

    with report_file.open("w", encoding="utf-8") as file:
        file.write("REAL ESTATE INVESTMENT ANALYSIS REPORT\n")
        file.write("=" * 45 + "\n\n")

        file.write(
            f"Properties analyzed: {len(results['property_ids'])}\n"
        )
        file.write(
            f"Properties with positive cash flow: "
            f"{positive_cash_flow}\n"
        )
        file.write(
            f"Average cap rate: {average_cap_rate:.2f}%\n"
        )
        file.write(
            f"Average annual cash flow: {average_cash_flow:,.2f}\n"
        )
        file.write(
            f"Highest cap-rate property: "
            f"{results['property_ids'][best_index]}\n"
        )
        file.write(
            f"Highest cap rate: {results['cap_rate'][best_index]:.2f}%\n"
        )

        file.write(
            "\nNote: This report uses illustrative sample data. "
            "It does not account for every cost, tax, financing "
            "condition, or market risk.\n"
        )

    print(f"Report saved to: {report_file}")


def main():
    print("Loading property dataset...")

    data = load_data()

    print("Analyzing properties...")

    results = analyze_properties(data)

    display_results(results)
    show_top_properties(results)
    save_results(results)
    save_report(results)

    print("\nProject completed successfully!")


if __name__ == "__main__":
    main()
