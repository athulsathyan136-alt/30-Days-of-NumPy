
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Generate dataset
rng = np.random.default_rng(42)

latent_data = rng.normal(size=(300, 2))

weights = np.array([
    [2.0, 0.5, 1.0, 0.2, 1.5],
    [0.3, 1.5, 0.5, 2.0, 0.7]
])

noise = rng.normal(scale=0.15, size=(300, 5))
data = latent_data @ weights + noise

# Standardize data
mean = np.mean(data, axis=0)
std = np.std(data, axis=0)
standardized_data = (data - mean) / std

# Calculate covariance matrix
covariance_matrix = np.cov(standardized_data, rowvar=False)

# Calculate eigenvalues and eigenvectors
eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

# Sort eigenvalues in descending order
sorted_indices = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[sorted_indices]
eigenvectors = eigenvectors[:, sorted_indices]

# Select two principal components
principal_components = eigenvectors[:, :2]

# Reduce dimensions
reduced_data = standardized_data @ principal_components

# Calculate explained variance
explained_variance_ratio = eigenvalues / np.sum(eigenvalues)
selected_variance = explained_variance_ratio[:2]

# Reconstruct data
reconstructed_data = reduced_data @ principal_components.T

reconstruction_error = np.mean(
    (standardized_data - reconstructed_data) ** 2
)

# Save results
np.savetxt(
    DATA_DIR / "original_dataset.csv",
    data,
    delimiter=","
)

np.savetxt(
    OUTPUT_DIR / "reduced_dataset.csv",
    reduced_data,
    delimiter=","
)

np.savetxt(
    OUTPUT_DIR / "principal_components.csv",
    principal_components,
    delimiter=","
)

# Display results
print("=" * 45)
print("PCA DIMENSIONALITY REDUCTION")
print("=" * 45)

print("Original shape:", data.shape)
print("Reduced shape:", reduced_data.shape)

print("\nExplained variance:")
print(selected_variance)

print(
    "\nVariance retained:",
    round(np.sum(selected_variance) * 100, 2),
    "%"
)

print("\nReconstruction MSE:", round(reconstruction_error, 6))

print("\nFirst five reduced rows:")
print(reduced_data[:5])

# Save report
report = f"""
PCA DIMENSIONALITY REDUCTION REPORT

Original shape: {data.shape}
Reduced shape: {reduced_data.shape}

Variance retained: {np.sum(selected_variance) * 100:.2f}%
Reconstruction MSE: {reconstruction_error:.6f}
"""

(OUTPUT_DIR / "report.txt").write_text(report, encoding="utf-8")

print("\nProject completed successfully!")
