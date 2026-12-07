
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("fake_job_postings.csv")

# Calculate missing values
missing_percentage = (df.isnull().sum() / len(df)) * 100

missing_percentage = missing_percentage[
    missing_percentage > 0
].sort_values(ascending=False)

print("\n========== MISSING VALUE ANALYSIS ==========")

print("\nMissing Values Count:")
print(df.isnull().sum())

print("\nMissing Values Percentage:")
print(missing_percentage.round(2))

# Visualization
plt.figure(figsize=(10, 6))

sns.barplot(
    x=missing_percentage.values,
    y=missing_percentage.index
)

plt.title("Missing Values Percentage by Column")
plt.xlabel("Missing Values (%)")
plt.ylabel("Dataset Columns")

plt.tight_layout()
plt.show()
