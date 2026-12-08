
from pathlib import Path
import csv
import numpy as np
import matplotlib

# Use a non-interactive backend so charts can be saved without opening windows.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"

DATA_FILE = DATA_DIR / "patient_health.csv"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 42
NUMBER_OF_PATIENTS = 1000


# --------------------------------------------------
# 2. GENERATE SYNTHETIC PATIENT DATA
# --------------------------------------------------

def generate_dataset():
    """
    Create illustrative synthetic patient records.
    This is not real patient information.
    """

    rng = np.random.default_rng(RANDOM_SEED)

    patient_ids = np.arange(1, NUMBER_OF_PATIENTS + 1)

    ages = rng.integers(18, 81, size=NUMBER_OF_PATIENTS)

    genders = rng.choice(
        ["Female", "Male"],
        size=NUMBER_OF_PATIENTS
    )

    heights = np.where(
        genders == "Male",
        rng.normal(175, 7, NUMBER_OF_PATIENTS),
        rng.normal(162, 7, NUMBER_OF_PATIENTS)
    )

    weights = rng.normal(
        72, 14, NUMBER_OF_PATIENTS
    )

    systolic_bp = (
        105 + ages * 0.35
        + rng.normal(0, 12, NUMBER_OF_PATIENTS)
    )

    diastolic_bp = (
        65 + ages * 0.15
        + rng.normal(0, 8, NUMBER_OF_PATIENTS)
    )

    heart_rates = rng.normal(
        75, 10, NUMBER_OF_PATIENTS
    )

    # Round measurements for readability.
    heights = np.round(heights, 1)
    weights = np.round(weights, 1)
    systolic_bp = np.round(systolic_bp, 1)
    diastolic_bp = np.round(diastolic_bp, 1)
    heart_rates = np.round(heart_rates, 1)

    # Introduce missing measurements.
    for values in [
        heights,
        weights,
        systolic_bp,
        diastolic_bp,
        heart_rates
    ]:
        missing_indices = rng.choice(
            NUMBER_OF_PATIENTS,
            size=10,
            replace=False
        )
        values[missing_indices] = np.nan

    # Introduce a few invalid measurements for cleaning practice.
    weights[20] = -5
    heights[30] = 0
    heart_rates[40] = 300

    with open(DATA_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Patient_ID",
            "Age",
            "Gender",
            "Height_cm",
            "Weight_kg",
            "Systolic_BP",
            "Diastolic_BP",
            "Heart_Rate"
        ])

        for i in range(NUMBER_OF_PATIENTS):
            writer.writerow([
                patient_ids[i],
                ages[i],
                genders[i],
                heights[i],
                weights[i],
                systolic_bp[i],
                diastolic_bp[i],
                heart_rates[i]
            ])

    print(f"Generated dataset: {DATA_FILE.name}")
    print(f"Number of records: {NUMBER_OF_PATIENTS}")


# --------------------------------------------------
# 3. LOAD CSV DATA
# --------------------------------------------------

def load_dataset():
    records = []

    with open(DATA_FILE, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        required_columns = {
            "Patient_ID",
            "Age",
            "Gender",
            "Height_cm",
            "Weight_kg",
            "Systolic_BP",
            "Diastolic_BP",
            "Heart_Rate"
        }

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("Dataset is missing required columns.")

        for row in reader:
            records.append(row)

    if not records:
        raise ValueError("The dataset contains no records.")

    print(f"Loaded {len(records)} patient records.")

    return records


# --------------------------------------------------
# 4. CONVERT CSV COLUMNS INTO NUMPY ARRAYS
# --------------------------------------------------

def convert_to_arrays(records):
    patient_ids = np.array([
        int(row["Patient_ID"]) for row in records
    ])

    ages = np.array([
        float(row["Age"]) for row in records
    ])

    genders = np.array([
        row["Gender"] for row in records
    ])

    numerical_columns = [
        "Height_cm",
        "Weight_kg",
        "Systolic_BP",
        "Diastolic_BP",
        "Heart_Rate"
    ]

    arrays = {}

    for column in numerical_columns:
        arrays[column] = np.array([
            float(row[column])
            if row[column].strip() else np.nan
            for row in records
        ])

    return patient_ids, ages, genders, arrays


# --------------------------------------------------
# 5. DATA CLEANING
# --------------------------------------------------

def clean_data(ages, arrays):
    cleaned = {
        key: value.copy()
        for key, value in arrays.items()
    }

    # Define basic validity rules for this exercise.
    validity_rules = {
        "Height_cm": (50, 250),
        "Weight_kg": (10, 300),
        "Systolic_BP": (50, 250),
        "Diastolic_BP": (30, 150),
        "Heart_Rate": (30, 220)
    }

    print("\n========== DATA CLEANING ==========")

    for column, values in cleaned.items():
        lower, upper = validity_rules[column]

        invalid_mask = (
            np.isfinite(values)
            & ((values < lower) | (values > upper))
        )

        values[invalid_mask] = np.nan

        missing_count = np.count_nonzero(np.isnan(values))

        # Impute missing values with the column median.
        median_value = np.nanmedian(values)

        if not np.isfinite(median_value):
            raise ValueError(
                f"No valid values available for {column}"
            )

        values[np.isnan(values)] = median_value

        print(f"{column}:")
        print(f"  Missing/invalid values handled: {missing_count}")
        print(f"  Replacement median: {median_value:.2f}")

    # Validate age separately.
    valid_age = (
        np.isfinite(ages)
        & (ages >= 18)
        & (ages <= 100)
    )

    if not np.all(valid_age):
        raise ValueError("Invalid age values detected.")

    return cleaned


# --------------------------------------------------
# 6. CALCULATE BMI
# --------------------------------------------------

def calculate_bmi(height_cm, weight_kg):
    height_m = height_cm / 100

    bmi = weight_kg / np.square(height_m)

    return bmi


# --------------------------------------------------
# 7. BMI CATEGORIES
# --------------------------------------------------

def categorize_bmi(bmi):
    conditions = [
        bmi < 18.5,
        (bmi >= 18.5) & (bmi < 25),
        (bmi >= 25) & (bmi < 30),
        bmi >= 30
    ]

    categories = [
        "Underweight",
        "Normal range",
        "Overweight",
        "Obesity range"
    ]

    return np.select(
        conditions,
        categories,
        default="Unknown"
    )


# --------------------------------------------------
# 8. AGE GROUP ANALYSIS
# --------------------------------------------------

def categorize_age(ages):
    conditions = [
        ages < 30,
        (ages >= 30) & (ages < 45),
        (ages >= 45) & (ages < 60),
        ages >= 60
    ]

    labels = [
        "18-29",
        "30-44",
        "45-59",
        "60+"
    ]

    return np.select(
        conditions,
        labels,
        default="Unknown"
    )


# --------------------------------------------------
# 9. STATISTICAL ANALYSIS
# --------------------------------------------------

def calculate_statistics(name, values):
    return {
        "name": name,
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "q25": float(np.percentile(values, 25)),
        "q75": float(np.percentile(values, 75))
    }


def perform_analysis(ages, arrays, bmi):
    measurements = {
        "Age": ages,
        "Height_cm": arrays["Height_cm"],
        "Weight_kg": arrays["Weight_kg"],
        "Systolic_BP": arrays["Systolic_BP"],
        "Diastolic_BP": arrays["Diastolic_BP"],
        "Heart_Rate": arrays["Heart_Rate"],
        "BMI": bmi
    }

    statistics = {}

    print("\n========== OVERALL STATISTICS ==========")

    for name, values in measurements.items():
        result = calculate_statistics(name, values)
        statistics[name] = result

        print(f"\n{name}")
        print(f"Mean: {result['mean']:.2f}")
        print(f"Median: {result['median']:.2f}")
        print(f"Standard deviation: {result['std']:.2f}")
        print(f"Minimum: {result['minimum']:.2f}")
        print(f"Maximum: {result['maximum']:.2f}")
        print(f"25th percentile: {result['q25']:.2f}")
        print(f"75th percentile: {result['q75']:.2f}")

    return statistics


# --------------------------------------------------
# 10. GROUP ANALYSIS
# --------------------------------------------------

def analyze_age_groups(ages, bmi, systolic_bp):
    age_groups = categorize_age(ages)

    group_labels = [
        "18-29",
        "30-44",
        "45-59",
        "60+"
    ]

    group_results = {}

    print("\n========== AGE GROUP ANALYSIS ==========")

    for group in group_labels:
        mask = age_groups == group

        group_bmi = bmi[mask]
        group_bp = systolic_bp[mask]

        result = {
            "patients": int(np.count_nonzero(mask)),
            "average_bmi": float(np.mean(group_bmi)),
            "average_systolic_bp": float(np.mean(group_bp))
        }

        group_results[group] = result

        print(f"\nAge group: {group}")
        print(f"Patients: {result['patients']}")
        print(f"Average BMI: {result['average_bmi']:.2f}")
        print(
            "Average systolic BP: "
            f"{result['average_systolic_bp']:.2f}"
        )

    return group_results


# --------------------------------------------------
# 11. ILLUSTRATIVE FLAG COUNTS
# --------------------------------------------------

def calculate_flags(bmi, systolic_bp, diastolic_bp):
    bmi_categories = categorize_bmi(bmi)

    # These are educational thresholds, not clinical decisions.
    illustrative_bp_flag = (
        (systolic_bp >= 130)
        | (diastolic_bp >= 80)
    )

    results = {
        "underweight": int(
            np.count_nonzero(bmi_categories == "Underweight")
        ),
        "normal_range": int(
            np.count_nonzero(bmi_categories == "Normal range")
        ),
        "overweight": int(
            np.count_nonzero(bmi_categories == "Overweight")
        ),
        "obesity_range": int(
            np.count_nonzero(bmi_categories == "Obesity range")
        ),
        "illustrative_bp_flag": int(
            np.count_nonzero(illustrative_bp_flag)
        )
    }

    return results, bmi_categories, illustrative_bp_flag


# --------------------------------------------------
# 12. SAVE CLEANED DATASET
# --------------------------------------------------

def save_cleaned_dataset(
    patient_ids,
    ages,
    genders,
    arrays,
    bmi,
    bmi_categories,
    age_groups,
    bp_flags
):
    output_path = OUTPUT_DIR / "cleaned_patient_data.csv"

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Patient_ID",
            "Age",
            "Gender",
            "Height_cm",
            "Weight_kg",
            "Systolic_BP",
            "Diastolic_BP",
            "Heart_Rate",
            "BMI",
            "BMI_Category",
            "Age_Group",
            "Illustrative_BP_Flag"
        ])

        for i in range(len(patient_ids)):
            writer.writerow([
                patient_ids[i],
                ages[i],
                genders[i],
                arrays["Height_cm"][i],
                arrays["Weight_kg"][i],
                arrays["Systolic_BP"][i],
                arrays["Diastolic_BP"][i],
                arrays["Heart_Rate"][i],
                round(float(bmi[i]), 2),
                bmi_categories[i],
                age_groups[i],
                bool(bp_flags[i])
            ])

    print(f"\nSaved: {output_path.name}")


# --------------------------------------------------
# 13. CREATE CHARTS
# --------------------------------------------------

def create_charts(ages, bmi, arrays, group_results, flags):
    # Chart 1: BMI distribution
    plt.figure(figsize=(9, 5))
    plt.hist(bmi, bins=25, edgecolor="black")
    plt.title("Patient BMI Distribution")
    plt.xlabel("BMI")
    plt.ylabel("Number of Patients")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "bmi_distribution.png")
    plt.close()

    # Chart 2: Age distribution
    plt.figure(figsize=(9, 5))
    plt.hist(ages, bins=20, edgecolor="black")
    plt.title("Patient Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Number of Patients")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "age_distribution.png")
    plt.close()

    # Chart 3: Average BMI by age group
    groups = list(group_results.keys())
    average_bmi = [
        group_results[group]["average_bmi"]
        for group in groups
    ]

    plt.figure(figsize=(9, 5))
    plt.bar(groups, average_bmi)
    plt.title("Average BMI by Age Group")
    plt.xlabel("Age Group")
    plt.ylabel("Average BMI")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "bmi_by_age_group.png")
    plt.close()

    # Chart 4: Systolic blood pressure distribution
    plt.figure(figsize=(9, 5))
    plt.hist(
        arrays["Systolic_BP"],
        bins=25,
        edgecolor="black"
    )
    plt.title("Systolic Blood Pressure Distribution")
    plt.xlabel("Systolic BP")
    plt.ylabel("Number of Patients")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "blood_pressure_distribution.png")
    plt.close()

    print("\nCharts generated successfully.")


# --------------------------------------------------
# 14. GENERATE FINAL REPORT
# --------------------------------------------------

def generate_report(
    statistics,
    group_results,
    flags,
    patient_count
):
    report_path = OUTPUT_DIR / "medical_data_report.txt"

    lines = [
        "PATIENT HEALTH DATA ANALYSIS REPORT",
        "=" * 45,
        "",
        "DATASET INFORMATION",
        "-" * 25,
        f"Total patient records: {patient_count}",
        "Data type: Synthetic educational data",
        "",
        "OVERALL STATISTICS",
        "-" * 25
    ]

    for name, result in statistics.items():
        lines.extend([
            f"\n{name}",
            f"Mean: {result['mean']:.2f}",
            f"Median: {result['median']:.2f}",
            f"Standard deviation: {result['std']:.2f}",
            f"Minimum: {result['minimum']:.2f}",
            f"Maximum: {result['maximum']:.2f}",
            f"25th percentile: {result['q25']:.2f}",
            f"75th percentile: {result['q75']:.2f}"
        ])

    lines.extend([
        "",
        "BMI CATEGORY COUNTS",
        "-" * 25
    ])

    for category, count in flags.items():
        lines.append(f"{category}: {count}")

    lines.extend([
        "",
        "AGE GROUP ANALYSIS",
        "-" * 25
    ])

    for group, result in group_results.items():
        lines.extend([
            f"\nAge group: {group}",
            f"Patient count: {result['patients']}",
            f"Average BMI: {result['average_bmi']:.2f}",
            (
                "Average systolic BP: "
                f"{result['average_systolic_bp']:.2f}"
            )
        ])

    lines.extend([
        "",
        "LIMITATIONS",
        "-" * 25,
        "All records are synthetic and are not real patient data.",
        "Categories and thresholds are educational examples only.",
        "This report is not a medical diagnosis.",
        "",
        "PROJECT COMPLETED"
    ])

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print(f"\nReport saved: {report_path.name}")


# --------------------------------------------------
# 15. MAIN PROGRAM
# --------------------------------------------------

def main():
    print("=" * 45)
    print("PATIENT HEALTH DATA ANALYZER")
    print("=" * 45)

    # Generate the synthetic CSV dataset.
    generate_dataset()

    # Load dataset.
    records = load_dataset()

    # Convert data into NumPy arrays.
    patient_ids, ages, genders, arrays = convert_to_arrays(records)

    # Clean numerical measurements.
    arrays = clean_data(ages, arrays)

    # Calculate BMI.
    bmi = calculate_bmi(
        arrays["Height_cm"],
        arrays["Weight_kg"]
    )

    # Overall statistical analysis.
    statistics = perform_analysis(
        ages,
        arrays,
        bmi
    )

    # BMI categories and illustrative flags.
    flags, bmi_categories, bp_flags = calculate_flags(
        bmi,
        arrays["Systolic_BP"],
        arrays["Diastolic_BP"]
    )

    # Age group analysis.
    group_results = analyze_age_groups(
        ages,
        bmi,
        arrays["Systolic_BP"]
    )

    age_groups = categorize_age(ages)

    # Save cleaned dataset.
    save_cleaned_dataset(
        patient_ids,
        ages,
        genders,
        arrays,
        bmi,
        bmi_categories,
        age_groups,
        bp_flags
    )

    # Create charts.
    create_charts(
        ages,
        bmi,
        arrays,
        group_results,
        flags
    )

    # Generate report.
    generate_report(
        statistics,
        group_results,
        flags,
        len(patient_ids)
    )

    print("\n" + "=" * 45)
    print("PROJECT 41 COMPLETED SUCCESSFULLY!")
    print("Check your outputs folder.")
    print("=" * 45)


if __name__ == "__main__":
    main()
