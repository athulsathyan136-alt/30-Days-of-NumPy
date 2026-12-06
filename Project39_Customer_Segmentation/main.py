
import csv
from pathlib import Path

import numpy as np


# --------------------------------------------------
# PROJECT PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_FILE = DATA_DIR / "customers.csv"

RANDOM_SEED = 42
NUMBER_OF_CLUSTERS = 5
MAX_ITERATIONS = 200
TOLERANCE = 0.0001


# --------------------------------------------------
# 1. GENERATE SAMPLE CUSTOMER DATA
# --------------------------------------------------

def generate_customer_data():
    """Generate illustrative customer data."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_SEED)

    # Each group is generated around a different
    # spending and income pattern.
    group_settings = [
        # age, income, spending, frequency
        (25, 30, 80, 9),
        (45, 85, 25, 3),
        (32, 65, 65, 7),
        (55, 40, 30, 3),
        (28, 90, 85, 11),
    ]

    customers = []

    customer_id = 1

    for age_mean, income_mean, spending_mean, frequency_mean in group_settings:

        for _ in range(100):

            age = rng.normal(age_mean, 5)
            income = rng.normal(income_mean, 10)
            spending = rng.normal(spending_mean, 8)
            frequency = rng.normal(frequency_mean, 1.5)

            customers.append([
                customer_id,
                np.clip(age, 18, 75),
                np.clip(income, 10, 150),
                np.clip(spending, 1, 100),
                np.clip(frequency, 1, 20)
            ])

            customer_id += 1

    # Shuffle the customer order.
    customers = np.array(customers)

    rng.shuffle(customers)

    with DATA_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Customer_ID",
            "Age",
            "Annual_Income",
            "Spending_Score",
            "Purchase_Frequency"
        ])

        for row in customers:
            writer.writerow([
                int(row[0]),
                round(row[1], 2),
                round(row[2], 2),
                round(row[3], 2),
                round(row[4], 2)
            ])

    print("Customer dataset generated successfully.")
    print(f"Total customers: {len(customers)}")


# --------------------------------------------------
# 2. LOAD CUSTOMER DATA
# --------------------------------------------------

def load_customer_data():
    """Load and validate the customer CSV."""

    with DATA_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        required_columns = [
            "Customer_ID",
            "Age",
            "Annual_Income",
            "Spending_Score",
            "Purchase_Frequency"
        ]

        if not reader.fieldnames or not all(
            column in reader.fieldnames
            for column in required_columns
        ):
            raise ValueError("Required columns are missing.")

        rows = list(reader)

    if not rows:
        raise ValueError("Customer dataset is empty.")

    customer_ids = np.array([
        row["Customer_ID"] for row in rows
    ])

    features = np.array([
        [
            float(row["Age"]),
            float(row["Annual_Income"]),
            float(row["Spending_Score"]),
            float(row["Purchase_Frequency"])
        ]
        for row in rows
    ])

    if not np.all(np.isfinite(features)):
        raise ValueError("Invalid numeric values found.")

    if len(np.unique(customer_ids)) != len(customer_ids):
        raise ValueError("Duplicate customer IDs found.")

    if np.any(features[:, 0] < 18):
        raise ValueError("Customer age must be at least 18.")

    if np.any(features[:, 1] <= 0):
        raise ValueError("Annual income must be positive.")

    if np.any(
        (features[:, 2] < 1) | (features[:, 2] > 100)
    ):
        raise ValueError("Spending score must be between 1 and 100.")

    if np.any(features[:, 3] < 0):
        raise ValueError("Purchase frequency cannot be negative.")

    return customer_ids, features


# --------------------------------------------------
# 3. STANDARDIZE FEATURES
# --------------------------------------------------

def standardize_features(features):
    """
    Standardize each feature using mean and standard deviation.
    """

    means = np.mean(features, axis=0)

    standard_deviations = np.std(features, axis=0)

    # Protect against division by zero.
    standard_deviations = np.where(
        standard_deviations == 0,
        1,
        standard_deviations
    )

    standardized = (
        features - means
    ) / standard_deviations

    return standardized, means, standard_deviations


# --------------------------------------------------
# 4. INITIALIZE CLUSTER CENTERS
# --------------------------------------------------

def initialize_centroids(data, k, rng):
    """Select k different observations as initial centers."""

    if k > len(data):
        raise ValueError("Clusters cannot exceed data points.")

    selected_indices = rng.choice(
        len(data),
        size=k,
        replace=False
    )

    return data[selected_indices].copy()


# --------------------------------------------------
# 5. CALCULATE EUCLIDEAN DISTANCES
# --------------------------------------------------

def calculate_distances(data, centroids):
    """
    Calculate distance between every observation
    and every cluster center.
    """

    differences = (
        data[:, np.newaxis, :]
        - centroids[np.newaxis, :, :]
    )

    squared_distances = np.sum(
        differences ** 2,
        axis=2
    )

    return np.sqrt(squared_distances)


# --------------------------------------------------
# 6. ASSIGN CUSTOMERS TO CLUSTERS
# --------------------------------------------------

def assign_clusters(data, centroids):

    distances = calculate_distances(
        data,
        centroids
    )

    labels = np.argmin(
        distances,
        axis=1
    )

    return labels


# --------------------------------------------------
# 7. UPDATE CENTROIDS
# --------------------------------------------------

def update_centroids(data, labels, centroids, rng):
    """Calculate the mean position of each cluster."""

    updated_centroids = centroids.copy()

    for cluster_number in range(len(centroids)):

        cluster_points = data[
            labels == cluster_number
        ]

        if len(cluster_points) > 0:

            updated_centroids[cluster_number] = np.mean(
                cluster_points,
                axis=0
            )

        else:
            # Reinitialize an empty cluster using a data point
            # far from its currently assigned center.
            distances = calculate_distances(
                data,
                centroids
            )

            nearest_distances = np.min(
                distances,
                axis=1
            )

            farthest_indices = np.argsort(
                nearest_distances
            )[::-1]

            updated_centroids[cluster_number] = data[
                farthest_indices[cluster_number % len(data)]
            ]

    return updated_centroids


# --------------------------------------------------
# 8. K-MEANS ALGORITHM
# --------------------------------------------------

def kmeans(data, k, max_iterations, tolerance):
    """Train K-Means clustering from scratch."""

    rng = np.random.default_rng(RANDOM_SEED)

    centroids = initialize_centroids(
        data,
        k,
        rng
    )

    for iteration in range(max_iterations):

        labels = assign_clusters(
            data,
            centroids
        )

        new_centroids = update_centroids(
            data,
            labels,
            centroids,
            rng
        )

        movement = np.linalg.norm(
            new_centroids - centroids
        )

        centroids = new_centroids

        print(
            f"Iteration {iteration + 1}: "
            f"Centroid movement = {movement:.6f}"
        )

        if movement < tolerance:
            print("K-Means converged.")
            break

    # Reassign points using the final centers.
    labels = assign_clusters(
        data,
        centroids
    )

    return labels, centroids, iteration + 1


# --------------------------------------------------
# 9. CALCULATE CLUSTER QUALITY
# --------------------------------------------------

def calculate_inertia(data, labels, centroids):
    """Calculate within-cluster sum of squared distances."""

    total = 0.0

    for cluster_number in range(len(centroids)):

        cluster_points = data[
            labels == cluster_number
        ]

        if len(cluster_points) > 0:

            differences = (
                cluster_points - centroids[cluster_number]
            )

            total += np.sum(differences ** 2)

    return total


# --------------------------------------------------
# 10. ANALYZE CUSTOMER GROUPS
# --------------------------------------------------

def analyze_clusters(features, labels, k):

    summaries = []

    for cluster_number in range(k):

        mask = labels == cluster_number

        cluster_features = features[mask]

        if len(cluster_features) == 0:
            continue

        summaries.append({
            "cluster": cluster_number,
            "customer_count": len(cluster_features),
            "average_age": np.mean(cluster_features[:, 0]),
            "average_income": np.mean(cluster_features[:, 1]),
            "average_spending": np.mean(cluster_features[:, 2]),
            "average_frequency": np.mean(cluster_features[:, 3])
        })

    return summaries


# --------------------------------------------------
# 11. DISPLAY CLUSTER RESULTS
# --------------------------------------------------

def display_results(summaries):

    print("\n" + "=" * 75)
    print("CUSTOMER SEGMENTATION RESULTS")
    print("=" * 75)

    for item in summaries:

        print(f"\nCluster {item['cluster'] + 1}")

        print(
            f"Customers: {item['customer_count']}"
        )

        print(
            f"Average age: {item['average_age']:.2f}"
        )

        print(
            f"Average annual income: "
            f"{item['average_income']:.2f}"
        )

        print(
            f"Average spending score: "
            f"{item['average_spending']:.2f}"
        )

        print(
            f"Average monthly purchase frequency: "
            f"{item['average_frequency']:.2f}"
        )


# --------------------------------------------------
# 12. SAVE CUSTOMER CLUSTER ASSIGNMENTS
# --------------------------------------------------

def save_customer_assignments(
    customer_ids,
    features,
    labels
):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = (
        OUTPUT_DIR / "customer_cluster_assignments.csv"
    )

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Customer_ID",
            "Age",
            "Annual_Income",
            "Spending_Score",
            "Purchase_Frequency",
            "Cluster"
        ])

        for i in range(len(customer_ids)):

            writer.writerow([
                customer_ids[i],
                *features[i],
                int(labels[i]) + 1
            ])

    print(f"\nCustomer assignments saved: {output_file}")


# --------------------------------------------------
# 13. SAVE CLUSTER SUMMARY
# --------------------------------------------------

def save_cluster_summary(summaries):

    output_file = OUTPUT_DIR / "cluster_summary.csv"

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Cluster",
            "Customer_Count",
            "Average_Age",
            "Average_Income",
            "Average_Spending",
            "Average_Purchase_Frequency"
        ])

        for item in summaries:

            writer.writerow([
                item["cluster"] + 1,
                item["customer_count"],
                item["average_age"],
                item["average_income"],
                item["average_spending"],
                item["average_frequency"]
            ])

    print(f"Cluster summary saved: {output_file}")


# --------------------------------------------------
# 14. GENERATE FINAL REPORT
# --------------------------------------------------

def generate_report(
    summaries,
    inertia,
    iterations,
    total_customers
):

    output_file = OUTPUT_DIR / "segmentation_report.txt"

    with output_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        file.write("CUSTOMER SEGMENTATION REPORT\n")
        file.write("=" * 45 + "\n\n")

        file.write(
            f"Total customers: {total_customers}\n"
        )

        file.write(
            f"Number of clusters: {NUMBER_OF_CLUSTERS}\n"
        )

        file.write(
            f"Iterations: {iterations}\n"
        )

        file.write(
            f"Inertia: {inertia:.4f}\n\n"
        )

        for item in summaries:

            file.write(
                f"Cluster {item['cluster'] + 1}\n"
            )

            file.write(
                f"Customers: {item['customer_count']}\n"
            )

            file.write(
                f"Average age: {item['average_age']:.2f}\n"
            )

            file.write(
                f"Average income: {item['average_income']:.2f}\n"
            )

            file.write(
                f"Average spending: {item['average_spending']:.2f}\n"
            )

            file.write(
                f"Average purchase frequency: "
                f"{item['average_frequency']:.2f}\n\n"
            )

        file.write(
            "Note: Customer data is simulated for education. "
            "Cluster numbers do not represent a ranking.\n"
        )

    print(f"Final report saved: {output_file}")


# --------------------------------------------------
# 15. MAIN FUNCTION
# --------------------------------------------------

def main():

    print("Starting Customer Segmentation Project...")

    generate_customer_data()

    customer_ids, features = load_customer_data()

    print(f"\nLoaded {len(features)} customers.")

    standardized, means, standard_deviations = (
        standardize_features(features)
    )

    print("\nTraining K-Means clustering...")

    labels, centroids, iterations = kmeans(
        standardized,
        NUMBER_OF_CLUSTERS,
        MAX_ITERATIONS,
        TOLERANCE
    )

    inertia = calculate_inertia(
        standardized,
        labels,
        centroids
    )

    summaries = analyze_clusters(
        features,
        labels,
        NUMBER_OF_CLUSTERS
    )

    display_results(summaries)

    print(f"\nFinal inertia: {inertia:.4f}")

    save_customer_assignments(
        customer_ids,
        features,
        labels
    )

    save_cluster_summary(summaries)

    generate_report(
        summaries,
        inertia,
        iterations,
        len(features)
    )

    print("\nCUSTOMER SEGMENTATION COMPLETED!")


if __name__ == "__main__":
    main()
