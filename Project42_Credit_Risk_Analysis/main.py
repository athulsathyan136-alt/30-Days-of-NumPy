
from pathlib import Path
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==================================================
# 1. PROJECT SETTINGS
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"

DATA_FILE = DATA_DIR / "loan_applications.csv"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 42
NUMBER_OF_APPLICANTS = 2000


# ==================================================
# 2. GENERATE SYNTHETIC LOAN DATASET
# ==================================================

def generate_dataset():
    rng = np.random.default_rng(RANDOM_SEED)

    applicant_ids = np.arange(
        1, NUMBER_OF_APPLICANTS + 1
    )

    ages = rng.integers(
        18, 76, NUMBER_OF_APPLICANTS
    )

    annual_income = rng.lognormal(
        mean=10.8,
        sigma=0.55,
        size=NUMBER_OF_APPLICANTS
    )

    annual_income = np.clip(
        annual_income, 12000, 250000
    )

    credit_score = rng.normal(
        680, 65, NUMBER_OF_APPLICANTS
    )

    credit_score = np.clip(
        credit_score, 300, 850
    )

    employment_years = rng.uniform(
        0, 35, NUMBER_OF_APPLICANTS
    )

    loan_amount = annual_income * rng.uniform(
        0.10, 1.20, NUMBER_OF_APPLICANTS
    )

    existing_annual_debt = annual_income * rng.uniform(
        0.02, 0.65, NUMBER_OF_APPLICANTS
    )

    loan_term_years = rng.choice(
        [1, 2, 3, 5, 7, 10],
        size=NUMBER_OF_APPLICANTS
    )

    # Simulated financial ratios used to generate outcomes.
    loan_to_income = loan_amount / annual_income
    debt_to_income = existing_annual_debt / annual_income

    # Lower credit scores and higher financial ratios
    # increase the simulated probability of default.
    logit = (
        -2.0
        + (680 - credit_score) / 65 * 0.75
        + (debt_to_income - 0.30) * 3.0
        + (loan_to_income - 0.55) * 1.5
        - employment_years / 35 * 0.35
    )

    default_probability = 1 / (
        1 + np.exp(-logit)
    )

    defaulted = (
        rng.random(NUMBER_OF_APPLICANTS)
        < default_probability
    ).astype(int)

    columns = {
        "Age": ages.astype(float),
        "Annual_Income": annual_income,
        "Loan_Amount": loan_amount,
        "Credit_Score": credit_score,
        "Employment_Years": employment_years,
        "Existing_Annual_Debt": existing_annual_debt,
        "Loan_Term_Years": loan_term_years.astype(float)
    }

    # Round financial values.
    for name in columns:
        columns[name] = np.round(columns[name], 2)

    # Add missing values to numerical columns.
    for values in columns.values():
        missing_indices = rng.choice(
            NUMBER_OF_APPLICANTS,
            size=12,
            replace=False
        )
        values[missing_indices] = np.nan

    # Add some deliberately invalid measurements.
    columns["Annual_Income"][20] = -5000
    columns["Loan_Amount"][30] = -1000
    columns["Credit_Score"][40] = 950
    columns["Employment_Years"][50] = -3

    with open(
        DATA_FILE, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Applicant_ID",
            "Age",
            "Annual_Income",
            "Loan_Amount",
            "Credit_Score",
            "Employment_Years",
            "Existing_Annual_Debt",
            "Loan_Term_Years",
            "Defaulted"
        ])

        for i in range(NUMBER_OF_APPLICANTS):
            row = [
                applicant_ids[i],
                columns["Age"][i],
                columns["Annual_Income"][i],
                columns["Loan_Amount"][i],
                columns["Credit_Score"][i],
                columns["Employment_Years"][i],
                columns["Existing_Annual_Debt"][i],
                columns["Loan_Term_Years"][i],
                defaulted[i]
            ]

            # Write NaN as an empty CSV cell.
            writer.writerow([
                "" if (
                    isinstance(value, (float, np.floating))
                    and not np.isfinite(value)
                ) else value
                for value in row
            ])

    print("\nSynthetic dataset generated.")
    print(f"Applicants: {NUMBER_OF_APPLICANTS}")
    print(f"File: {DATA_FILE.name}")


# ==================================================
# 3. LOAD DATASET
# ==================================================

def load_dataset():
    records = []

    with open(
        DATA_FILE, "r", newline="", encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        required_columns = [
            "Applicant_ID",
            "Age",
            "Annual_Income",
            "Loan_Amount",
            "Credit_Score",
            "Employment_Years",
            "Existing_Annual_Debt",
            "Loan_Term_Years",
            "Defaulted"
        ]

        if not set(required_columns).issubset(
            reader.fieldnames or []
        ):
            raise ValueError("Required columns are missing.")

        for row in reader:
            records.append(row)

    if not records:
        raise ValueError("Dataset is empty.")

    print(f"Loaded {len(records)} loan applications.")

    return records


# ==================================================
# 4. CONVERT DATA INTO NUMPY ARRAYS
# ==================================================

def convert_to_arrays(records):
    applicant_ids = np.array([
        int(row["Applicant_ID"])
        for row in records
    ])

    feature_names = [
        "Age",
        "Annual_Income",
        "Loan_Amount",
        "Credit_Score",
        "Employment_Years",
        "Existing_Annual_Debt",
        "Loan_Term_Years"
    ]

    features = {}

    for name in feature_names:
        features[name] = np.array([
            float(row[name])
            if row[name].strip() else np.nan
            for row in records
        ])

    defaulted = np.array([
        int(row["Defaulted"])
        for row in records
    ])

    if not np.all(np.isin(defaulted, [0, 1])):
        raise ValueError("Defaulted must contain only 0 or 1.")

    return applicant_ids, features, defaulted


# ==================================================
# 5. CLEAN DATA
# ==================================================

def clean_data(features):
    cleaned = {
        name: values.copy()
        for name, values in features.items()
    }

    validity_rules = {
        "Age": (18, 100),
        "Annual_Income": (1, 1000000),
        "Loan_Amount": (1, 2000000),
        "Credit_Score": (300, 850),
        "Employment_Years": (0, 60),
        "Existing_Annual_Debt": (0, 1000000),
        "Loan_Term_Years": (1, 40)
    }

    print("\n========== DATA CLEANING ==========")

    for name, values in cleaned.items():
        lower, upper = validity_rules[name]

        invalid_mask = (
            np.isfinite(values)
            & ((values < lower) | (values > upper))
        )

        values[invalid_mask] = np.nan

        missing_count = int(np.count_nonzero(np.isnan(values)))

        median_value = np.nanmedian(values)

        if not np.isfinite(median_value):
            raise ValueError(
                f"No valid values available for {name}"
            )

        values[np.isnan(values)] = median_value

        print(
            f"{name}: {missing_count} missing/invalid "
            f"values replaced with median {median_value:.2f}"
        )

    return cleaned


# ==================================================
# 6. FEATURE ENGINEERING
# ==================================================

def calculate_financial_ratios(features):
    annual_income = features["Annual_Income"]
    loan_amount = features["Loan_Amount"]
    existing_debt = features["Existing_Annual_Debt"]

    loan_to_income = loan_amount / annual_income

    debt_to_income = existing_debt / annual_income

    return loan_to_income, debt_to_income


# ==================================================
# 7. CALCULATE RISK SCORE
# ==================================================

def calculate_risk_score(
    credit_score,
    loan_to_income,
    debt_to_income
):
    credit_risk = (
        (850 - credit_score) / 550
    ) * 100

    loan_risk = (
        loan_to_income / 1.5
    ) * 100

    debt_risk = (
        debt_to_income / 0.8
    ) * 100

    # Weighted educational scoring formula.
    risk_score = (
        0.45 * credit_risk
        + 0.25 * loan_risk
        + 0.30 * debt_risk
    )

    risk_score = np.clip(
        risk_score, 0, 100
    )

    return risk_score


# ==================================================
# 8. CATEGORIZE RISK
# ==================================================

def categorize_risk(risk_score):
    conditions = [
        risk_score < 35,
        (risk_score >= 35) & (risk_score < 65),
        risk_score >= 65
    ]

    categories = [
        "Low Risk",
        "Medium Risk",
        "High Risk"
    ]

    return np.select(
        conditions,
        categories,
        default="Unknown"
    )


# ==================================================
# 9. RULE-BASED DEFAULT FLAG
# ==================================================

def predict_default(
    credit_score,
    loan_to_income,
    debt_to_income
):
    """
    Educational rule-based classifier.

    These rules are not suitable for real lending decisions.
    """

    predictions = (
        (credit_score < 620)
        | (loan_to_income > 0.50)
        | (debt_to_income > 0.45)
    )

    return predictions.astype(int)


# ==================================================
# 10. EVALUATION METRICS
# ==================================================

def evaluate_predictions(actual, predicted):
    true_positive = int(np.sum(
        (actual == 1) & (predicted == 1)
    ))

    true_negative = int(np.sum(
        (actual == 0) & (predicted == 0)
    ))

    false_positive = int(np.sum(
        (actual == 0) & (predicted == 1)
    ))

    false_negative = int(np.sum(
        (actual == 1) & (predicted == 0)
    ))

    total = len(actual)

    accuracy = (
        (true_positive + true_negative) / total
        if total else 0
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive) else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative) else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )

    return {
        "TP": true_positive,
        "TN": true_negative,
        "FP": false_positive,
        "FN": false_negative,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }


# ==================================================
# 11. STATISTICAL ANALYSIS
# ==================================================

def analyze_statistics(features, loan_to_income, debt_to_income):
    measurements = {
        **features,
        "Loan_to_Income": loan_to_income,
        "Debt_to_Income": debt_to_income
    }

    results = {}

    print("\n========== FINANCIAL STATISTICS ==========")

    for name, values in measurements.items():
        results[name] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "std": float(np.std(values)),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
            "q25": float(np.percentile(values, 25)),
            "q75": float(np.percentile(values, 75))
        }

        print(f"\n{name}")
        for metric, value in results[name].items():
            print(f"{metric}: {value:.2f}")

    return results


# ==================================================
# 12. CORRELATION ANALYSIS
# ==================================================

def calculate_correlations(features, defaulted):
    names = [
        "Annual_Income",
        "Loan_Amount",
        "Credit_Score",
        "Employment_Years",
        "Existing_Annual_Debt"
    ]

    matrix = np.column_stack([
        features[name] for name in names
    ] + [defaulted])

    labels = names + ["Defaulted"]

    correlation_matrix = np.corrcoef(
        matrix, rowvar=False
    )

    print("\n========== CORRELATION WITH DEFAULT ==========")

    for i, name in enumerate(labels[:-1]):
        print(
            f"{name}: "
            f"{correlation_matrix[i, -1]:.3f}"
        )

    return labels, correlation_matrix


# ==================================================
# 13. RISK CATEGORY COUNTS
# ==================================================

def calculate_risk_counts(risk_categories):
    categories, counts = np.unique(
        risk_categories,
        return_counts=True
    )

    results = {
        str(category): int(count)
        for category, count in zip(categories, counts)
    }

    print("\n========== RISK CATEGORY COUNTS ==========")

    for category, count in results.items():
        print(f"{category}: {count}")

    return results


# ==================================================
# 14. SAVE ANALYZED DATA
# ==================================================

def save_analyzed_data(
    applicant_ids,
    features,
    loan_to_income,
    debt_to_income,
    risk_score,
    risk_categories,
    predictions,
    defaulted
):
    output_path = OUTPUT_DIR / "analyzed_loan_applications.csv"

    with open(
        output_path, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Applicant_ID",
            "Age",
            "Annual_Income",
            "Loan_Amount",
            "Credit_Score",
            "Employment_Years",
            "Existing_Annual_Debt",
            "Loan_Term_Years",
            "Loan_to_Income",
            "Debt_to_Income",
            "Risk_Score",
            "Risk_Category",
            "Predicted_Default",
            "Actual_Synthetic_Default"
        ])

        for i in range(len(applicant_ids)):
            writer.writerow([
                applicant_ids[i],
                features["Age"][i],
                features["Annual_Income"][i],
                features["Loan_Amount"][i],
                features["Credit_Score"][i],
                features["Employment_Years"][i],
                features["Existing_Annual_Debt"][i],
                features["Loan_Term_Years"][i],
                round(float(loan_to_income[i]), 4),
                round(float(debt_to_income[i]), 4),
                round(float(risk_score[i]), 2),
                risk_categories[i],
                predictions[i],
                defaulted[i]
            ])

    print(f"\nSaved: {output_path.name}")


# ==================================================
# 15. CREATE VISUALIZATIONS
# ==================================================

def create_charts(
    features,
    risk_categories,
    risk_counts,
    labels,
    correlation_matrix,
    defaulted
):
    # Chart 1: Credit score distribution
    plt.figure(figsize=(9, 5))
    plt.hist(
        features["Credit_Score"],
        bins=25,
        edgecolor="black"
    )
    plt.title("Credit Score Distribution")
    plt.xlabel("Credit Score")
    plt.ylabel("Number of Applicants")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "credit_score_distribution.png")
    plt.close()

    # Chart 2: Risk category counts
    plt.figure(figsize=(8, 5))
    plt.bar(
        list(risk_counts.keys()),
        list(risk_counts.values())
    )
    plt.title("Applicant Risk Categories")
    plt.xlabel("Risk Category")
    plt.ylabel("Number of Applicants")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "risk_categories.png")
    plt.close()

    # Chart 3: Income versus loan amount
    plt.figure(figsize=(9, 5))
    plt.scatter(
        features["Annual_Income"],
        features["Loan_Amount"],
        alpha=0.5
    )
    plt.title("Annual Income vs Loan Amount")
    plt.xlabel("Annual Income")
    plt.ylabel("Loan Amount")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "income_vs_loan.png")
    plt.close()

    # Chart 4: Correlation heatmap
    plt.figure(figsize=(10, 8))
    plt.imshow(
        correlation_matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto"
    )
    plt.colorbar(label="Correlation")

    plt.xticks(
        range(len(labels)),
        labels,
        rotation=45,
        ha="right"
    )
    plt.yticks(
        range(len(labels)),
        labels
    )

    plt.title("Financial Feature Correlation")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png")
    plt.close()

    # Chart 5: Actual synthetic default distribution
    default_counts = [
        int(np.count_nonzero(defaulted == 0)),
        int(np.count_nonzero(defaulted == 1))
    ]

    plt.figure(figsize=(7, 5))
    plt.bar(
        ["No Default", "Default"],
        default_counts
    )
    plt.title("Synthetic Default Outcome Counts")
    plt.ylabel("Number of Applicants")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "default_distribution.png")
    plt.close()

    print("\nCharts saved successfully.")


# ==================================================
# 16. GENERATE REPORT
# ==================================================

def generate_report(
    statistics,
    risk_counts,
    metrics,
    correlation_labels,
    correlation_matrix,
    applicant_count
):
    report_path = OUTPUT_DIR / "credit_risk_report.txt"

    lines = [
        "CREDIT RISK ANALYSIS REPORT",
        "=" * 45,
        "",
        "DATASET INFORMATION",
        "-" * 25,
        f"Number of applications: {applicant_count}",
        "Dataset type: Synthetic educational data",
        "",
        "FINANCIAL STATISTICS",
        "-" * 25
    ]

    for name, result in statistics.items():
        lines.append(f"\n{name}")

        for metric, value in result.items():
            lines.append(f"{metric}: {value:.2f}")

    lines.extend([
        "",
        "RISK CATEGORY COUNTS",
        "-" * 25
    ])

    for category, count in risk_counts.items():
        lines.append(f"{category}: {count}")

    lines.extend([
        "",
        "RULE-BASED CLASSIFIER EVALUATION",
        "-" * 25
    ])

    for name, value in metrics.items():
        if name in ["Accuracy", "Precision", "Recall", "F1"]:
            lines.append(f"{name}: {value:.4f}")
        else:
            lines.append(f"{name}: {value}")

    lines.extend([
        "",
        "CORRELATION WITH SYNTHETIC DEFAULT",
        "-" * 25
    ])

    for i, name in enumerate(correlation_labels[:-1]):
        lines.append(
            f"{name}: {correlation_matrix[i, -1]:.4f}"
        )

    lines.extend([
        "",
        "LIMITATIONS",
        "-" * 25,
        "All records and outcomes are synthetic.",
        "Risk categories and rules are illustrative only.",
        "The rule-based classifier is not a lending model.",
        "Correlation does not establish causation.",
        "",
        "PROJECT COMPLETED"
    ])

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print(f"\nReport saved: {report_path.name}")


# ==================================================
# 17. MAIN PROGRAM
# ==================================================

def main():
    print("=" * 50)
    print("CREDIT RISK ANALYSIS USING NUMPY")
    print("=" * 50)

    # Generate and load data.
    generate_dataset()
    records = load_dataset()

    applicant_ids, features, defaulted = convert_to_arrays(
        records
    )

    # Clean financial data.
    features = clean_data(features)

    # Calculate financial ratios.
    loan_to_income, debt_to_income = (
        calculate_financial_ratios(features)
    )

    # Calculate risk score and risk categories.
    risk_score = calculate_risk_score(
        features["Credit_Score"],
        loan_to_income,
        debt_to_income
    )

    risk_categories = categorize_risk(risk_score)

    # Calculate rule-based predictions.
    predictions = predict_default(
        features["Credit_Score"],
        loan_to_income,
        debt_to_income
    )

    # Hold out a test set for evaluation.
    rng = np.random.default_rng(RANDOM_SEED + 1)

    indices = rng.permutation(len(defaulted))

    test_size = int(len(indices) * 0.30)
    test_indices = indices[:test_size]

    metrics = evaluate_predictions(
        defaulted[test_indices],
        predictions[test_indices]
    )

    print("\n========== TEST SET EVALUATION ==========")

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    # Statistical analysis.
    statistics = analyze_statistics(
        features,
        loan_to_income,
        debt_to_income
    )

    # Correlation analysis.
    correlation_labels, correlation_matrix = (
        calculate_correlations(features, defaulted)
    )

    # Risk group counts.
    risk_counts = calculate_risk_counts(
        risk_categories
    )

    # Save analyzed dataset.
    save_analyzed_data(
        applicant_ids,
        features,
        loan_to_income,
        debt_to_income,
        risk_score,
        risk_categories,
        predictions,
        defaulted
    )

    # Generate charts.
    create_charts(
        features,
        risk_categories,
        risk_counts,
        correlation_labels,
        correlation_matrix,
        defaulted
    )

    # Generate final report.
    generate_report(
        statistics,
        risk_counts,
        metrics,
        correlation_labels,
        correlation_matrix,
        len(applicant_ids)
    )

    print("\n" + "=" * 50)
    print("CREDIT RISK ANALYSIS COMPLETED!")
    print("Check your outputs folder.")
    print("=" * 50)


if __name__ == "__main__":
    main()
