
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================================
# PROJECT 45: PCA FROM SCRATCH USING NUMPY
# ==========================================================

RANDOM_SEED = 45
rng = np.random.default_rng(RANDOM_SEED)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

print("\nPROJECT 45: PRINCIPAL COMPONENT ANALYSIS")
print("=" * 60)

# ==========================================================
# 1. GENERATE A SYNTHETIC HIGH-DIMENSIONAL DATASET
# ==========================================================

number_of_samples = 1000
number_of_features = 8

# Generate three hidden patterns
latent_1 = rng.normal(0, 1, number_of_samples)
latent_2 = rng.normal(0, 1, number_of_samples)
latent_3 = rng.normal(0, 1, number_of_samples)

# Build eight correlated features from three patterns
X = np.column_stack([
    2.0 * latent_1 + 0.3 * latent_2,
    1.8 * latent_1 + 0.2 * latent_3,
    1.5 * latent_1 + 0.5 * latent_2,
    2.0 * latent_2 + 0.2 * latent_1,
    1.7 * latent_2 + 0.4 * latent_3,
    2.0 * latent_3 + 0.3 * latent_1,
    1.6 * latent_3 + 0.5 * latent_2,
    latent_1 + latent_2 + latent_3
])

# Add small random noise
X += rng.normal(
    0,
    0.25,
    size=(number_of_samples, number_of_features)
)

feature_names = [
    f"Feature_{i + 1}"
    for i in range(number_of_features)
]

print("\n1. DATA GENERATION")
print("-" * 60)
print("Samples:", X.shape[0])
print("Features:", X.shape[1])
print("Dataset shape:", X.shape)

# ==========================================================
# 2. SAVE ORIGINAL DATASET
# ==========================================================

np.savetxt(
    DATA_DIR / "original_dataset.csv",
    X,
    delimiter=",",
    fmt="%.5f",
    header=",".join(feature_names),
    comments=""
)

print("\nOriginal dataset saved.")

# ==========================================================
# 3. STANDARDIZE THE DATA
# ==========================================================

# Calculate feature means
feature_means = np.mean(X, axis=0)

# Calculate feature standard deviations
feature_stds = np.std(X, axis=0, ddof=1)

# Avoid division by zero
feature_stds[feature_stds == 0] = 1

# Standardize each feature
X_scaled = (X - feature_means) / feature_stds

print("\n2. STANDARDIZATION")
print("-" * 60)
print("Mean of first three scaled features:")
print(np.round(np.mean(X_scaled, axis=0)[:3], 4))

print("Standard deviation of first three scaled features:")
print(np.round(np.std(X_scaled, axis=0, ddof=1)[:3], 4))

# ==========================================================
# 4. CALCULATE THE COVARIANCE MATRIX
# ==========================================================

covariance_matrix = np.cov(
    X_scaled,
    rowvar=False
)

print("\n3. COVARIANCE MATRIX")
print("-" * 60)
print("Covariance matrix shape:", covariance_matrix.shape)
print(np.round(covariance_matrix, 3))

# ==========================================================
# 5. CALCULATE EIGENVALUES AND EIGENVECTORS
# ==========================================================

eigenvalues, eigenvectors = np.linalg.eigh(
    covariance_matrix
)

# Sort eigenvalues from largest to smallest
sorted_indices = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[sorted_indices]
eigenvectors = eigenvectors[:, sorted_indices]

print("\n4. EIGENVALUES")
print("-" * 60)
print(np.round(eigenvalues, 4))

# ==========================================================
# 6. CALCULATE EXPLAINED VARIANCE
# ==========================================================

total_variance = np.sum(eigenvalues)

explained_variance_ratio = (
    eigenvalues / total_variance
)

cumulative_explained_variance = np.cumsum(
    explained_variance_ratio
)

print("\n5. EXPLAINED VARIANCE")
print("-" * 60)

for i in range(number_of_features):

    print(
        f"PC{i + 1}: "
        f"{explained_variance_ratio[i] * 100:.2f}%"
    )

print(
    "First two PCs cumulative variance:",
    round(cumulative_explained_variance[1] * 100, 2),
    "%"
)

# ==========================================================
# 7. SELECT THE FIRST TWO PRINCIPAL COMPONENTS
# ==========================================================

number_of_components = 2

principal_components = eigenvectors[
    :, :number_of_components
]

print("\n6. PRINCIPAL COMPONENT SELECTION")
print("-" * 60)
print("Original dimensions:", X_scaled.shape[1])
print("Reduced dimensions:", number_of_components)

# ==========================================================
# 8. TRANSFORM DATA INTO TWO DIMENSIONS
# ==========================================================

X_reduced = X_scaled @ principal_components

print("\n7. DIMENSIONALITY REDUCTION")
print("-" * 60)
print("Original shape:", X_scaled.shape)
print("Reduced shape:", X_reduced.shape)

# ==========================================================
# 9. RECONSTRUCT THE STANDARDIZED DATA
# ==========================================================

X_reconstructed_scaled = (
    X_reduced @ principal_components.T
)

# Convert reconstructed values back to original scale
X_reconstructed = (
    X_reconstructed_scaled * feature_stds
    + feature_means
)

reconstruction_error = np.mean(
    (X_scaled - X_reconstructed_scaled) ** 2
)

print("\n8. RECONSTRUCTION")
print("-" * 60)
print(
    "Reconstruction MSE:",
    round(reconstruction_error, 6)
)

# ==========================================================
# 10. SAVE PCA RESULTS
# ==========================================================

results = np.column_stack([
    X_reduced,
    X_reconstructed[:, 0],
    X_reconstructed[:, 1]
])

np.savetxt(
    OUTPUT_DIR / "pca_results.csv",
    results,
    delimiter=",",
    fmt="%.5f",
    header=(
        "Principal_Component_1,"
        "Principal_Component_2,"
        "Reconstructed_Feature_1,"
        "Reconstructed_Feature_2"
    ),
    comments=""
)

# ==========================================================
# 11. VISUALIZE ORIGINAL DATA
# ==========================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    alpha=0.5
)

plt.title("Original Data: First Two Features")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "original_data.png",
    dpi=150
)

plt.close()

# ==========================================================
# 12. VISUALIZE REDUCED DATA
# ==========================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    X_reduced[:, 0],
    X_reduced[:, 1],
    alpha=0.5
)

plt.title("PCA: Data Reduced to Two Dimensions")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "reduced_data.png",
    dpi=150
)

plt.close()

# ==========================================================
# 13. VISUALIZE RECONSTRUCTED DATA
# ==========================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    X_reconstructed[:, 0],
    X_reconstructed[:, 1],
    alpha=0.5
)

plt.title("Reconstructed Data: First Two Features")
plt.xlabel("Reconstructed Feature 1")
plt.ylabel("Reconstructed Feature 2")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "reconstructed_data.png",
    dpi=150
)

plt.close()

# ==========================================================
# 14. EXPLAINED VARIANCE VISUALIZATION
# ==========================================================

component_numbers = np.arange(
    1,
    number_of_features + 1
)

plt.figure(figsize=(10, 5))

plt.bar(
    component_numbers,
    explained_variance_ratio * 100,
    alpha=0.7,
    label="Individual explained variance"
)

plt.plot(
    component_numbers,
    cumulative_explained_variance * 100,
    marker="o",
    label="Cumulative explained variance"
)

plt.xlabel("Principal Component")
plt.ylabel("Explained Variance (%)")
plt.title("PCA Explained Variance")
plt.xticks(component_numbers)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "explained_variance.png",
    dpi=150
)

plt.close()

# ==========================================================
# 15. GENERATE FINAL REPORT
# ==========================================================

report = f"""
PRINCIPAL COMPONENT ANALYSIS REPORT
==================================================

Dataset
-------
Number of samples: {number_of_samples}
Original features: {number_of_features}

Dimensionality Reduction
------------------------
Original dimensions: {number_of_features}
Reduced dimensions: {number_of_components}

Explained Variance
------------------
PC1: {explained_variance_ratio[0] * 100:.2f}%
PC2: {explained_variance_ratio[1] * 100:.2f}%

Combined explained variance:
{cumulative_explained_variance[1] * 100:.2f}%

Reconstruction
--------------
Reconstruction MSE: {reconstruction_error:.6f}

Algorithm
---------
Principal Component Analysis
Implementation: NumPy from scratch
Eigenvalue method: numpy.linalg.eigh

Conclusion
----------
PCA reduced the dataset from eight features to two
principal components.

The explained variance indicates how much of the
original dataset's variance is retained.

Reconstruction error measures information lost
when the data is compressed.

This is a synthetic educational dataset.
"""

with open(
    OUTPUT_DIR / "pca_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(report)

# ==========================================================
# 16. FINAL SUMMARY
# ==========================================================

print("\n9. FINAL SUMMARY")
print("=" * 60)

print("Original features:", number_of_features)
print("Reduced features:", number_of_components)

print(
    "Variance retained:",
    f"{cumulative_explained_variance[1] * 100:.2f}%"
)

print(
    "Reconstruction MSE:",
    round(reconstruction_error, 6)
)

print("\nOUTPUT FILES")
print("-" * 60)

for file_path in sorted(OUTPUT_DIR.iterdir()):
    print(file_path.name)

print("\nPROJECT 45 COMPLETED")
print("=" * 60)