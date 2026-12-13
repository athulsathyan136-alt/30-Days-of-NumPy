
import matplotlib.pyplot as plt

# Optimizer results from main.py
optimizers = ["SGD", "Momentum", "RMSProp", "Adam"]

final_weights = [
    2.999006,
    3.015077,
    2.999998,
    2.943401
]

expected_weight = 3.0

# Create figure
plt.figure(figsize=(10, 6))

# Draw bar chart
bars = plt.bar(
    optimizers,
    final_weights,
    label="Final Weight"
)

# Expected weight reference line
plt.axhline(
    y=expected_weight,
    linestyle="--",
    label="Expected Weight (3.0)"
)

# Add values above bars
for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.005,
        f"{height:.4f}",
        ha="center",
        fontsize=10
    )

# Chart labels and title
plt.title("Optimizer Comparison - Final Weights")
plt.xlabel("Optimizers")
plt.ylabel("Final Weight")

plt.ylim(2.85, 3.08)
plt.legend()
plt.grid(axis="y", alpha=0.3)

# Save chart
plt.tight_layout()
plt.savefig("outputs/optimizer_comparison.png", dpi=300)

print("Chart saved successfully!")
print("Location: outputs/optimizer_comparison.png")

# Display chart
plt.show()
