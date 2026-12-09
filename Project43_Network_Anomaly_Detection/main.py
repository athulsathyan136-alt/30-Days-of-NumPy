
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

DATA_FILE = DATA_DIR / "network_traffic.csv"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 42
NUMBER_OF_RECORDS = 3000

FEATURE_NAMES = [
    "Duration",
    "Bytes_Sent",
    "Bytes_Received",
    "Packet_Count",
    "Failed_Connections",
    "Unique_Ports"
]

ANOMALY_THRESHOLD = 3.0


# ==================================================
# 2. GENERATE SYNTHETIC NETWORK TRAFFIC
# ==================================================

def generate_dataset():
    rng = np.random.default_rng(RANDOM_SEED)

    normal_count = int(NUMBER_OF_RECORDS * 0.80)
    anomaly_count = NUMBER_OF_RECORDS - normal_count

    # ------------------------------
    # Normal traffic
    # ------------------------------

    normal_duration = rng.gamma(
        shape=2.5,
        scale=4.0,
        size=normal_count
    )

    normal_bytes_sent = rng.lognormal(
        mean=7.5,
        sigma=0.7,
        size=normal_count
    )

    normal_bytes_received = rng.lognormal(
        mean=8.0,
        sigma=0.7,
        size=normal_count
    )

    normal_packet_count = rng.poisson(
        lam=35,
        size=normal_count
    )

    normal_failed = rng.poisson(
        lam=0.3,
        size=normal_count
    )

    normal_unique_ports = rng.poisson(
        lam=2,
        size=normal_count
    ) + 1

    # ------------------------------
    # Artificially unusual traffic
    # ------------------------------

    anomaly_duration = rng.choice(
        [
            rng.uniform(0.05, 0.5, anomaly_count),
            rng.uniform(80, 150, anomaly_count)
        ],
        size=anomaly_count
    )

    anomaly_bytes_sent = rng.lognormal(
        mean=10.0,
        sigma=0.8,
        size=anomaly_count
    )

    anomaly_bytes_received = rng.lognormal(
        mean=10.2,
        sigma=0.8,
        size=anomaly_count
    )

    anomaly_packet_count = rng.poisson(
        lam=180,
        size=anomaly_count
    )

    anomaly_failed = rng.poisson(
        lam=8,
        size=anomaly_count
    )

    anomaly_unique_ports = rng.poisson(
        lam=12,
        size=anomaly_count
    ) + 1

    # Combine normal and unusual records.
    features = {
        "Duration": np.concatenate([
            normal_duration, anomaly_duration
        ]),
        "Bytes_Sent": np.concatenate([
            normal_bytes_sent, anomaly_bytes_sent
        ]),
        "Bytes_Received": np.concatenate([
            normal_bytes_received, anomaly_bytes_received
        ]),
        "Packet_Count": np.concatenate([
            normal_packet_count, anomaly_packet_count
        ]),
        "Failed_Connections": np.concatenate([
            normal_failed, anomaly_failed
        ]),
        "Unique_Ports": np.concatenate([
            normal_unique_ports, anomaly_unique_ports
        ])
    }

    labels = np.concatenate([
        np.zeros(normal_count, dtype=int),
        np.ones(anomaly_count, dtype=int)
    ])

    # Shuffle records so labels are not grouped together.
    permutation = rng.permutation(NUMBER_OF_RECORDS)

    for name in features:
        features[name] = features[name][permutation]

    labels = labels[permutation]

    # Introduce missing values in feature columns.
    for name in FEATURE_NAMES:
        missing_indices = rng.choice(
            NUMBER_OF_RECORDS,
            size=15,
            replace=False
        )

        features[name][missing_indices] = np.nan

    # Introduce a few invalid measurements.
    features["Duration"][10] = -5
    features["Bytes_Sent"][20] = -100
    features["Packet_Count"][30] = -3
    features["Unique_Ports"][40] = 0

    # Write dataset.
    with open(
        DATA_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Connection_ID",
            *FEATURE_NAMES,
            "Is_Anomaly"
        ])

        for i in range(NUMBER_OF_RECORDS):
            row = [
                i + 1,
                *[features[name][i] for name in FEATURE_NAMES],
                labels[i]
            ]

            writer.writerow([
                "" if (
                    isinstance(value, (float, np.floating))
                    and not np.isfinite(value)
                ) else value
                for value in row
            ])

    print("\nSynthetic network dataset generated.")
    print(f"Total records: {NUMBER_OF_RECORDS}")
    print(f"Normal records: {normal_count}")
    print(f"Anomalous records: {anomaly_count}")


# ==================================================
# 3. LOAD CSV DATASET
# ==================================================

def load_dataset():
    records = []

    with open(
        DATA_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        required_columns = [
            "Connection_ID",
            *FEATURE_NAMES,
            "Is_Anomaly"
        ]

        if not set(required_columns).issubset(
            reader.fieldnames or []
        ):
            raise ValueError(
                "Dataset is missing required columns."
            )

        for row in reader:
            records.append(row)

    if not records:
        raise ValueError("Dataset is empty.")

    print(f"Loaded {len(records)} records.")

    return records


# ==================================================
# 4. CONVERT DATA INTO NUMPY ARRAYS
# ==================================================

def convert_to_arrays(records):
    connection_ids = np.array([
        int(row["Connection_ID"])
        for row in records
    ])

    features = {}

    for name in FEATURE_NAMES:
        features[name] = np.array([
            float(row[name])
            if row[name].strip() else np.nan
            for row in records
        ])

    labels = np.array([
        int(row["Is_Anomaly"])
        for row in records
    ])

    if not np.all(np.isin(labels, [0, 1])):
        raise ValueError("Labels must be 0 or 1.")

    return connection_ids, features, labels


# ==================================================
# 5. VALIDATE AND SPLIT DATA
# ==================================================

def split_dataset(labels):
    rng = np.random.default_rng(RANDOM_SEED + 1)

    indices = rng.permutation(len(labels))

    train_end = int(len(indices) * 0.70)
    validation_end = int(len(indices) * 0.85)

    train_indices = indices[:train_end]
    validation_indices = indices[train_end:validation_end]
    test_indices = indices[validation_end:]

    print("\n========== DATA SPLIT ==========")
    print(f"Training records: {len(train_indices)}")
    print(f"Validation records: {len(validation_indices)}")
    print(f"Test records: {len(test_indices)}")

    return train_indices, validation_indices, test_indices


# ==================================================
# 6. CLEAN MISSING AND INVALID VALUES
# ==================================================

def clean_features(features, train_indices):
    cleaned = {
        name: values.copy()
        for name, values in features.items()
    }

    validity_rules = {
        "Duration": (0, 10000),
        "Bytes_Sent": (0, 100000000),
        "Bytes_Received": (0, 100000000),
        "Packet_Count": (0, 1000000),
        "Failed_Connections": (0, 100000),
        "Unique_Ports": (1, 65535)
    }

    print("\n========== DATA CLEANING ==========")

    for name, values in cleaned.items():
        lower, upper = validity_rules[name]

        invalid_mask = (
            np.isfinite(values)
            & ((values < lower) | (values > upper))
        )

        values[invalid_mask] = np.nan

        # Calculate median from training data only.
        training_values = values[train_indices]

        median_value = np.nanmedian(training_values)

        if not np.isfinite(median_value):
            raise ValueError(
                f"No valid training values for {name}"
            )

        missing_count = int(np.count_nonzero(np.isnan(values)))

        values[np.isnan(values)] = median_value

        print(
            f"{name}: {missing_count} missing/invalid "
            f"values replaced with {median_value:.2f}"
        )

    return cleaned


# ==================================================
# 7. STANDARDIZE FEATURES
# ==================================================

def standardize_features(features, labels, train_indices):
    matrix = np.column_stack([
        features[name]
        for name in FEATURE_NAMES
    ])

    # Use only normal training records to learn the baseline.
    normal_training_indices = train_indices[
        labels[train_indices] == 0
    ]

    if len(normal_training_indices) == 0:
        raise ValueError(
            "No normal training records available."
        )

    training_normal = matrix[normal_training_indices]

    means = np.mean(training_normal, axis=0)
    standard_deviations = np.std(training_normal, axis=0)

    # Avoid division by zero.
    standard_deviations = np.where(
        standard_deviations == 0,
        1,
        standard_deviations
    )

    standardized = (
        matrix - means
    ) / standard_deviations

    print("\n========== STANDARDIZATION ==========")
    print("Means and standard deviations learned from")
    print("normal training records only.")

    for i, name in enumerate(FEATURE_NAMES):
        print(
            f"{name}: mean={means[i]:.2f}, "
            f"std={standard_deviations[i]:.2f}"
        )

    return standardized, means, standard_deviations


# ==================================================
# 8. CALCULATE ANOMALY SCORES
# ==================================================

def calculate_anomaly_scores(standardized):
    absolute_z_scores = np.abs(standardized)

    # Use the largest absolute feature deviation.
    anomaly_scores = np.max(
        absolute_z_scores,
        axis=1
    )

    return anomaly_scores


# ==================================================
# 9. CLASSIFY ANOMALIES
# ==================================================

def classify_anomalies(scores, threshold):
    predictions = np.where(
        scores >= threshold,
        1,
        0
    )

    return predictions


# ==================================================
# 10. EVALUATION METRICS
# ==================================================

def evaluate_predictions(actual, predicted):
    tp = int(np.sum(
        (actual == 1) & (predicted == 1)
    ))

    tn = int(np.sum(
        (actual == 0) & (predicted == 0)
    ))

    fp = int(np.sum(
        (actual == 0) & (predicted == 1)
    ))

    fn = int(np.sum(
        (actual == 1) & (predicted == 0)
    ))

    total = len(actual)

    accuracy = (
        (tp + tn) / total if total else 0
    )

    precision = (
        tp / (tp + fp) if (tp + fp) else 0
    )

    recall = (
        tp / (tp + fn) if (tp + fn) else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }


# ==================================================
# 11. FEATURE STATISTICS
# ==================================================

def calculate_statistics(features):
    results = {}

    print("\n========== FEATURE STATISTICS ==========")

    for name, values in features.items():
        results[name] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "std": float(np.std(values)),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values))
        }

        print(f"\n{name}")

        for metric, value in results[name].items():
            print(f"{metric}: {value:.2f}")

    return results


# ==================================================
# 12. CORRELATION ANALYSIS
# ==================================================

def calculate_correlations(features, labels):
    matrix = np.column_stack([
        features[name]
        for name in FEATURE_NAMES
    ] + [labels])

    correlation_matrix = np.corrcoef(
        matrix,
        rowvar=False
    )

    labels_for_chart = FEATURE_NAMES + ["Is_Anomaly"]

    print("\n========== CORRELATION WITH ANOMALY LABEL ==========")

    for i, name in enumerate(FEATURE_NAMES):
        print(
            f"{name}: {correlation_matrix[i, -1]:.3f}"
        )

    return labels_for_chart, correlation_matrix


# ==================================================
# 13. SAVE DETECTION RESULTS
# ==================================================

def save_results(
    connection_ids,
    features,
    labels,
    scores,
    predictions
):
    output_path = OUTPUT_DIR / "anomaly_detection_results.csv"

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Connection_ID",
            *FEATURE_NAMES,
            "Actual_Anomaly",
            "Anomaly_Score",
            "Predicted_Anomaly"
        ])

        for i in range(len(connection_ids)):
            writer.writerow([
                connection_ids[i],
                *[features[name][i] for name in FEATURE_NAMES],
                labels[i],
                round(float(scores[i]), 4),
                predictions[i]
            ])

    print(f"\nSaved: {output_path.name}")


# ==================================================
# 14. CREATE VISUALIZATIONS
# ==================================================

def create_charts(
    scores,
    labels,
    predictions,
    correlation_labels,
    correlation_matrix,
    test_indices
):
    # Chart 1: Anomaly score distribution.
    plt.figure(figsize=(9, 5))

    plt.hist(
        scores[labels == 0],
        bins=30,
        alpha=0.7,
        label="Normal"
    )

    plt.hist(
        scores[labels == 1],
        bins=30,
        alpha=0.7,
        label="Synthetic anomaly"
    )

    plt.axvline(
        ANOMALY_THRESHOLD,
        linestyle="--",
        label="Detection threshold"
    )

    plt.title("Anomaly Score Distribution")
    plt.xlabel("Anomaly Score")
    plt.ylabel("Number of Records")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "anomaly_score_distribution.png"
    )
    plt.close()

    # Chart 2: Actual versus predicted counts.
    actual_test = labels[test_indices]
    predicted_test = predictions[test_indices]

    actual_counts = [
        np.count_nonzero(actual_test == 0),
        np.count_nonzero(actual_test == 1)
    ]

    predicted_counts = [
        np.count_nonzero(predicted_test == 0),
        np.count_nonzero(predicted_test == 1)
    ]

    positions = np.arange(2)
    width = 0.35

    plt.figure(figsize=(8, 5))

    plt.bar(
        positions - width / 2,
        actual_counts,
        width,
        label="Actual"
    )

    plt.bar(
        positions + width / 2,
        predicted_counts,
        width,
        label="Predicted"
    )

    plt.xticks(
        positions,
        ["Normal", "Anomaly"]
    )

    plt.title("Actual vs Predicted Test Records")
    plt.ylabel("Number of Records")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "actual_vs_predicted.png"
    )
    plt.close()

    # Chart 3: Correlation heatmap.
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
        range(len(correlation_labels)),
        correlation_labels,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        range(len(correlation_labels)),
        correlation_labels
    )

    plt.title("Network Feature Correlation")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "correlation_heatmap.png"
    )
    plt.close()

    # Chart 4: Detection result counts.
    tp = np.count_nonzero(
        (actual_test == 1) & (predicted_test == 1)
    )

    tn = np.count_nonzero(
        (actual_test == 0) & (predicted_test == 0)
    )

    fp = np.count_nonzero(
        (actual_test == 0) & (predicted_test == 1)
    )

    fn = np.count_nonzero(
        (actual_test == 1) & (predicted_test == 0)
    )

    plt.figure(figsize=(8, 5))

    plt.bar(
        ["TP", "TN", "FP", "FN"],
        [tp, tn, fp, fn]
    )

    plt.title("Test Confusion Matrix Counts")
    plt.ylabel("Number of Records")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix_counts.png"
    )
    plt.close()

    print("\nCharts generated successfully.")


# ==================================================
# 15. GENERATE FINAL REPORT
# ==================================================

def generate_report(
    statistics,
    metrics,
    test_count,
    total_count,
    correlation_labels,
    correlation_matrix
):
    report_path = OUTPUT_DIR / "network_anomaly_report.txt"

    lines = [
        "NETWORK TRAFFIC ANOMALY DETECTION REPORT",
        "=" * 50,
        "",
        "DATASET INFORMATION",
        "-" * 30,
        f"Total records: {total_count}",
        f"Test records: {test_count}",
        "Dataset type: Synthetic educational data",
        "",
        "FEATURE STATISTICS",
        "-" * 30
    ]

    for name, result in statistics.items():
        lines.append(f"\n{name}")

        for metric, value in result.items():
            lines.append(
                f"{metric}: {value:.2f}"
            )

    lines.extend([
        "",
        "TEST SET EVALUATION",
        "-" * 30
    ])

    for name, value in metrics.items():
        if isinstance(value, float):
            lines.append(f"{name}: {value:.4f}")
        else:
            lines.append(f"{name}: {value}")

    lines.extend([
        "",
        "CORRELATION WITH ANOMALY LABEL",
        "-" * 30
    ])

    for i, name in enumerate(correlation_labels[:-1]):
        lines.append(
            f"{name}: {correlation_matrix[i, -1]:.4f}"
        )

    lines.extend([
        "",
        "DETECTION SETTINGS",
        "-" * 30,
        f"Z-score threshold: {ANOMALY_THRESHOLD}",
        "Baseline: Normal training records only",
        "",
        "LIMITATIONS",
        "-" * 30,
        "The data is synthetic.",
        "The anomaly threshold is illustrative.",
        "Statistical anomalies are not necessarily attacks.",
        "The system is not a real network security product.",
        "",
        "PROJECT COMPLETED"
    ])

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print(f"\nReport saved: {report_path.name}")


# ==================================================
# 16. MAIN PROGRAM
# ==================================================

def main():
    print("=" * 55)
    print("NETWORK TRAFFIC ANOMALY DETECTION")
    print("=" * 55)

    # Generate and load dataset.
    generate_dataset()
    records = load_dataset()

    connection_ids, features, labels = convert_to_arrays(
        records
    )

    # Split before learning cleaning and scaling parameters.
    train_indices, validation_indices, test_indices = (
        split_dataset(labels)
    )

    # Clean data using training data medians.
    features = clean_features(
        features,
        train_indices
    )

    # Learn standardization from normal training traffic.
    standardized, means, standard_deviations = (
        standardize_features(
            features,
            labels,
            train_indices
        )
    )

    # Calculate anomaly scores.
    scores = calculate_anomaly_scores(standardized)

    # Make predictions using the fixed threshold.
    predictions = classify_anomalies(
        scores,
        ANOMALY_THRESHOLD
    )

    # Evaluate only on the held-out test set.
    metrics = evaluate_predictions(
        labels[test_indices],
        predictions[test_indices]
    )

    print("\n========== TEST SET EVALUATION ==========")

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    # Statistical analysis.
    statistics = calculate_statistics(features)

    # Correlation analysis.
    correlation_labels, correlation_matrix = (
        calculate_correlations(features, labels)
    )

    # Save results for all records.
    save_results(
        connection_ids,
        features,
        labels,
        scores,
        predictions
    )

    # Create charts.
    create_charts(
        scores,
        labels,
        predictions,
        correlation_labels,
        correlation_matrix,
        test_indices
    )

    # Generate report.
    generate_report(
        statistics,
        metrics,
        len(test_indices),
        len(connection_ids),
        correlation_labels,
        correlation_matrix
    )

    print("\n" + "=" * 55)
    print("NETWORK ANOMALY ANALYSIS COMPLETED!")
    print("Check your outputs folder.")
    print("=" * 55)


if __name__ == "__main__":
    main()
