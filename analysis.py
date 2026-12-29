"""
Government Systems & Administrative Procedures: Statistical Analysis
IMPORTANT: The included dataset is synthetic training data, not official government data.
Run: pip install pandas numpy matplotlib seaborn
     python analysis.py
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("government_admin_synthetic_dataset.csv")
print("Dataset shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nOverall status distribution:\n", df["status"].value_counts())
print("\nNumerical summary:\n", df[["processing_days", "allocated_budget_inr",
                                  "utilization_rate", "citizen_satisfaction_1_to_5"]].describe())

summary = df.groupby("department").agg(
    total_requests=("request_id", "count"),
    average_processing_days=("processing_days", "mean"),
    approval_rate=("status", lambda x: (x == "Approved").mean() * 100),
    average_budget_utilization=("utilization_rate", "mean"),
    average_satisfaction=("citizen_satisfaction_1_to_5", "mean")
).round(2)
print("\nDepartment-wise summary:\n", summary)
summary.to_csv("department_summary.csv")

sns.set_theme()
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="status", order=["Approved", "Rejected", "Pending"])
plt.title("Administrative Requests by Status")
plt.tight_layout()
plt.savefig("status_distribution.png", dpi=150)

plt.figure(figsize=(10, 5))
sns.barplot(data=df, x="department", y="processing_days", errorbar=None)
plt.xticks(rotation=25, ha="right")
plt.title("Average Processing Time by Department")
plt.tight_layout()
plt.savefig("processing_time_by_department.png", dpi=150)
plt.show()