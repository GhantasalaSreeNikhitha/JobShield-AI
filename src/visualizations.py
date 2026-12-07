import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


sns.set_theme(style="whitegrid")


# =====================================================
# LOAD RESULTS
# =====================================================

performance = pd.read_csv("optimization_results.csv")
validation = pd.read_csv("validation_results.csv")
confusion = pd.read_csv("confusion_matrices.csv")
convergence = pd.read_csv("convergence_results.csv")


# =====================================================
# 1. CONVERGENCE COMPARISON
# =====================================================

plt.figure(figsize=(10, 6))

for column in convergence.columns:

    values = convergence[column].dropna()

    plt.plot(
        range(1, len(values) + 1),
        values,
        marker="o",
        label=column
    )

plt.title("Optimization Algorithm Convergence")
plt.xlabel("Iteration / Generation")
plt.ylabel("Best Validation F1 Score")
plt.legend()
plt.tight_layout()
plt.savefig("convergence_graph.png", dpi=300)
plt.show()


# =====================================================
# 2. MODEL PERFORMANCE COMPARISON
# =====================================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]

performance.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(13, 7),
    width=0.8
)

plt.title("Comparison of Model Performance")
plt.xlabel("Models")
plt.ylabel("Score (%)")
plt.xticks(rotation=25, ha="right")
plt.legend(title="Metrics")
plt.tight_layout()
plt.savefig("model_performance_comparison.png", dpi=300)
plt.show()


# =====================================================
# 3. CONFUSION MATRIX HEATMAPS
# =====================================================

models = confusion["Model"].tolist()

fig, axes = plt.subplots(
    2,
    3,
    figsize=(16, 10)
)

axes = axes.flatten()

for index, model_name in enumerate(models):

    row = confusion[
        confusion["Model"] == model_name
    ].iloc[0]

    matrix = [
        [row["TN"], row["FP"]],
        [row["FN"], row["TP"]]
    ]

    sns.heatmap(
        matrix,
        annot=True,
        fmt="g",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted Genuine", "Predicted Fake"],
        yticklabels=["Actual Genuine", "Actual Fake"],
        ax=axes[index]
    )

    axes[index].set_title(model_name)
    axes[index].set_xlabel("Predicted Label")
    axes[index].set_ylabel("Actual Label")

# Hide unused subplot if there are fewer than six models
for index in range(len(models), len(axes)):
    axes[index].axis("off")

plt.suptitle("Confusion Matrix Comparison", fontsize=16)
plt.tight_layout()
plt.savefig("confusion_matrix_heatmaps.png", dpi=300)
plt.show()


# =====================================================
# 4. VALIDATION F1 COMPARISON
# =====================================================

plt.figure(figsize=(11, 6))

sns.barplot(
    data=validation,
    x="Model",
    y="Validation F1"
)

plt.title("Validation F1 Score Comparison")
plt.xlabel("Models")
plt.ylabel("Validation F1 Score")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig("validation_f1_comparison.png", dpi=300)
plt.show()


# =====================================================
# 5. PRECISION AND RECALL COMPARISON
# =====================================================

precision_recall = performance.melt(
    id_vars="Model",
    value_vars=["Precision", "Recall"],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=precision_recall,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("Precision and Recall Comparison")
plt.xlabel("Models")
plt.ylabel("Score (%)")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig("precision_recall_comparison.png", dpi=300)
plt.show()


print("\nAll visualizations generated successfully!")