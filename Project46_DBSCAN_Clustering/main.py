
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ==========================================================
# PROJECT 46: DBSCAN CLUSTERING FROM SCRATCH
# ==========================================================

RANDOM_SEED = 46
rng = np.random.default_rng(RANDOM_SEED)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

print("\nPROJECT 46: DBSCAN CLUSTERING")
print("=" * 60)


# ==========================================================
# 1. GENERATE SYNTHETIC CUSTOMER DATA
# ==========================================================

customers_per_group = 180
noise_count = 60

# Group 1: younger customers with moderate income
group_1 = rng.normal(
    loc=[25, 30, 80],
    scale=[3, 8, 8],
    size=(customers_per_group, 3)
)

# Group 2: higher-income customers with lower spending
group_2 = rng.normal(
    loc=[45, 85, 30],
    scale=[4, 9, 8],
    size=(customers_per_group, 3)
)

# Group 3: middle-income customers with moderate spending
group_3 = rng.normal(
    loc=[35, 55, 55],
    scale=[4, 8, 9],
    size=(customers_per_group, 3)
)

# Unusual customers distributed across the feature space
noise_data = np.column_stack([
    rng.uniform(18, 60, noise_count),
    rng.uniform(10, 120, noise_count),
    rng.uniform(5, 100, noise_count)
])

X = np.vstack([
    group_1,
    group_2,
    group_3,
    noise_data
])

# Shuffle customer rows
rng.shuffle(X)

customer_ids = np.arange(1, len(X) + 1)

feature_names = [
    "Age",
    "Annual_Income",
    "Spending_Score"
]

print("\n1. DATA GENERATION")
print("-" * 60)
print("Total customers:", len(X))
print("Features:", X.shape[1])


# ==========================================================
# 2. SAVE ORIGINAL DATA
# ==========================================================

original_data = np.column_stack([
    customer_ids,
    X
])

np.savetxt(
    DATA_DIR / "customer_data.csv",
    original_data,
    delimiter=",",
    fmt=["%d", "%.3f", "%.3f", "%.3f"],
    header="Customer_ID,Age,Annual_Income,Spending_Score",
    comments=""
)

print("Original dataset saved.")


# ==========================================================
# 3. STANDARDIZE FEATURES
# ==========================================================

feature_means = np.mean(X, axis=0)
feature_stds = np.std(X, axis=0)

feature_stds[feature_stds == 0] = 1

X_scaled = (X - feature_means) / feature_stds

print("\n2. STANDARDIZATION")
print("-" * 60)
print("Scaled dataset shape:", X_scaled.shape)


# ==========================================================
# 4. CALCULATE EUCLIDEAN DISTANCE MATRIX
# ==========================================================

def calculate_distance_matrix(data):

    differences = (
        data[:, np.newaxis, :]
        - data[np.newaxis, :, :]
    )

    squared_distances = np.sum(
        differences ** 2,
        axis=2
    )

    return np.sqrt(
        np.maximum(squared_distances, 0)
    )


distance_matrix = calculate_distance_matrix(X_scaled)

print("\n3. DISTANCE MATRIX")
print("-" * 60)
print("Distance matrix shape:", distance_matrix.shape)


# ==========================================================
# 5. IMPLEMENT DBSCAN FROM SCRATCH
# ==========================================================

def dbscan(distance_matrix, eps, min_samples):

    number_of_points = distance_matrix.shape[0]

    # -1 means noise or not yet assigned
    labels = np.full(
        number_of_points,
        -1,
        dtype=int
    )

    visited = np.zeros(
        number_of_points,
        dtype=bool
    )

    cluster_id = 0

    def region_query(point_index):

        return np.where(
            distance_matrix[point_index] <= eps
        )[0]

    for point in range(number_of_points):

        if visited[point]:
            continue

        visited[point] = True

        neighbors = region_query(point)

        # Not enough neighbours: initially mark as noise
        if len(neighbors) < min_samples:
            continue

        # Start a new cluster
        labels[point] = cluster_id

        # Expand the cluster
        queue = list(neighbors)
        queued = set(queue)

        position = 0

        while position < len(queue):

            current_point = queue[position]
            position += 1

            if not visited[current_point]:

                visited[current_point] = True

                current_neighbors = region_query(
                    current_point
                )

                # A core point expands the cluster
                if len(current_neighbors) >= min_samples:

                    for neighbor in current_neighbors:

                        neighbor = int(neighbor)

                        if neighbor not in queued:
                            queue.append(neighbor)
                            queued.add(neighbor)

            # Assign previously unassigned points
            if labels[current_point] == -1:
                labels[current_point] = cluster_id

        cluster_id += 1

    return labels


# ==========================================================
# 6. RUN DBSCAN
# ==========================================================

EPS = 0.50
MIN_SAMPLES = 8

labels = dbscan(
    distance_matrix,
    eps=EPS,
    min_samples=MIN_SAMPLES
)

cluster_ids_found = np.unique(labels)
number_of_clusters = len(
    cluster_ids_found[cluster_ids_found != -1]
)

noise_mask = labels == -1
noise_points = np.sum(noise_mask)

print("\n4. DBSCAN RESULTS")
print("-" * 60)
print("Epsilon:", EPS)
print("Minimum samples:", MIN_SAMPLES)
print("Clusters discovered:", number_of_clusters)
print("Noise points:", noise_points)
print("Noise percentage:", round(noise_points / len(X) * 100, 2), "%")


# ==========================================================
# 7. CALCULATE SILHOUETTE SCORE FROM SCRATCH
# ==========================================================

def calculate_silhouette(data, labels):

    valid_mask = labels != -1

    clustered_data = data[valid_mask]
    clustered_labels = labels[valid_mask]

    unique_clusters = np.unique(clustered_labels)

    if len(unique_clusters) < 2:
        return np.nan

    if len(clustered_data) < 2:
        return np.nan

    distances = calculate_distance_matrix(
        clustered_data
    )

    scores = []

    for i in range(len(clustered_data)):

        own_cluster = clustered_labels[i]

        same_mask = clustered_labels == own_cluster

        # Exclude the current point itself
        same_indices = np.where(same_mask)[0]
        same_indices = same_indices[same_indices != i]

        if len(same_indices) == 0:
            continue

        a = np.mean(
            distances[i, same_indices]
        )

        b = np.inf

        # Find average distance to every other cluster
        for other_cluster in unique_clusters:

            if other_cluster == own_cluster:
                continue

            other_indices = np.where(
                clustered_labels == other_cluster
            )[0]

            average_distance = np.mean(
                distances[i, other_indices]
            )

            b = min(b, average_distance)

        denominator = max(a, b)

        if denominator == 0:
            score = 0
        else:
            score = (b - a) / denominator

        scores.append(score)

    if len(scores) == 0:
        return np.nan

    return float(np.mean(scores))


silhouette = calculate_silhouette(
    X_scaled,
    labels
)

print("\n5. SILHOUETTE EVALUATION")
print("-" * 60)

if np.isnan(silhouette):
    print("Silhouette score unavailable.")
else:
    print("Silhouette score:", round(silhouette, 4))


# ==========================================================
# 8. COMPARE DIFFERENT EPSILON VALUES
# ==========================================================

eps_values = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.70
]

comparison_results = []

for eps_value in eps_values:

    trial_labels = dbscan(
        distance_matrix,
        eps=eps_value,
        min_samples=MIN_SAMPLES
    )

    trial_clusters = np.unique(
        trial_labels[trial_labels != -1]
    )

    trial_noise = np.sum(
        trial_labels == -1
    )

    comparison_results.append([
        eps_value,
        len(trial_clusters),
        trial_noise
    ])

comparison_results = np.array(
    comparison_results
)

print("\n6. EPSILON COMPARISON")
print("-" * 60)

for row in comparison_results:

    print(
        f"eps={row[0]:.2f} | "
        f"clusters={int(row[1])} | "
        f"noise={int(row[2])}"
    )


# ==========================================================
# 9. GENERATE CLUSTER PROFILES
# ==========================================================

cluster_profiles = []

for cluster_id in np.unique(labels):

    mask = labels == cluster_id

    cluster_data = X[mask]

    cluster_profiles.append([
        cluster_id,
        len(cluster_data),
        np.mean(cluster_data[:, 0]),
        np.mean(cluster_data[:, 1]),
        np.mean(cluster_data[:, 2])
    ])

cluster_profiles = np.array(
    cluster_profiles
)

np.savetxt(
    OUTPUT_DIR / "cluster_profiles.csv",
    cluster_profiles,
    delimiter=",",
    fmt=["%d", "%d", "%.3f", "%.3f", "%.3f"],
    header=(
        "Cluster_ID,Customer_Count,Average_Age,"
        "Average_Income,Average_Spending"
    ),
    comments=""
)

print("\n7. CUSTOMER CLUSTER PROFILES")
print("-" * 60)

for row in cluster_profiles:

    if row[0] == -1:
        name = "Noise"
    else:
        name = f"Cluster {int(row[0])}"

    print(
        f"{name}: "
        f"Customers={int(row[1])}, "
        f"Avg income={row[3]:.2f}, "
        f"Avg spending={row[4]:.2f}"
    )


# ==========================================================
# 10. SAVE CUSTOMER CLUSTER ASSIGNMENTS
# ==========================================================

clustered_results = np.column_stack([
    customer_ids,
    X,
    labels
])

np.savetxt(
    OUTPUT_DIR / "clustered_customers.csv",
    clustered_results,
    delimiter=",",
    fmt=["%d", "%.3f", "%.3f", "%.3f", "%d"],
    header=(
        "Customer_ID,Age,Annual_Income,"
        "Spending_Score,Cluster"
    ),
    comments=""
)


# ==========================================================
# 11. VISUALIZE CUSTOMER CLUSTERS
# ==========================================================

plt.figure(figsize=(10, 6))

for cluster_id in np.unique(labels):

    mask = labels == cluster_id

    if cluster_id == -1:
        plt.scatter(
            X[mask, 1],
            X[mask, 2],
            label="Noise",
            alpha=0.6,
            marker="x"
        )
    else:
        plt.scatter(
            X[mask, 1],
            X[mask, 2],
            label=f"Cluster {cluster_id}",
            alpha=0.65
        )

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation Using DBSCAN")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "dbscan_clusters.png",
    dpi=150
)

plt.close()


# ==========================================================
# 12. VISUALIZE EPSILON COMPARISON
# ==========================================================

plt.figure(figsize=(9, 5))

plt.plot(
    comparison_results[:, 0],
    comparison_results[:, 1],
    marker="o",
    label="Number of clusters"
)

plt.plot(
    comparison_results[:, 0],
    comparison_results[:, 2],
    marker="s",
    label="Noise points"
)

plt.xlabel("Epsilon")
plt.ylabel("Count")
plt.title("DBSCAN Parameter Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "parameter_comparison.png",
    dpi=150
)

plt.close()


# ==========================================================
# 13. GENERATE REPORT
# ==========================================================

report = f"""
DBSCAN CUSTOMER SEGMENTATION REPORT
==================================================

Dataset
-------
Total customers: {len(X)}
Features: {X.shape[1]}

Features used
-------------
Age
Annual Income
Spending Score

DBSCAN Configuration
--------------------
Epsilon: {EPS}
Minimum samples: {MIN_SAMPLES}

Clustering Results
------------------
Clusters discovered: {number_of_clusters}
Noise points: {noise_points}
Noise percentage: {noise_points / len(X) * 100:.2f}%

Silhouette Score
----------------
{silhouette:.4f}

Interpretation
--------------
DBSCAN discovers dense groups of observations.
Observations that do not belong to a dense group
are classified as noise.

A smaller epsilon generally produces more noise.
A larger epsilon can merge separate clusters.

Important
---------
This dataset is synthetic and the clusters are
for educational purposes only.
DBSCAN results depend on parameter selection.
"""

with open(
    OUTPUT_DIR / "dbscan_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(report)


# ==========================================================
# 14. FINAL SUMMARY
# ==========================================================

print("\n8. OUTPUT FILES")
print("-" * 60)

for output_file in sorted(OUTPUT_DIR.iterdir()):
    print(output_file.name)

print("\nPROJECT 46 COMPLETED")
print("=" * 60)
