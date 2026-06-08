import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree

# Create folders to save outputs
os.makedirs("plots", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ## Data Loading

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("First 5 rows:")
print(df.head())

# ## Data Understanding

print("Dataset shape:")
print(df.shape)

# ## Class Distribution

print("Churn distribution:")
print(df["Churn"].value_counts())

# ## Attribute Types Before Cleaning

print("Data info before cleaning:")
df.info()

print("Description before cleaning:")
print(df.describe(include="all"))

# ## Data Cleaning
# TotalCharges was stored as string/object, so it is converted into numeric.
# Invalid values are converted to NaN, then filled with the median.

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

print("Missing values in TotalCharges after conversion:")
print(df["TotalCharges"].isnull().sum())

df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

print("Missing values in TotalCharges after filling:")
print(df["TotalCharges"].isnull().sum())

# ## Attribute Types After Cleaning
# This is placed after converting TotalCharges so it appears as numeric, not categorical.

categorical_cols = df.select_dtypes(include=["object", "string", "category"]).columns
numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns

print("Categorical Columns:")
print(categorical_cols)

print("\nNumerical Columns:")
print(numerical_cols)

print("Data info after cleaning:")
df.info()

# ## Removing Irrelevant Columns
# customerID is only an identifier and does not help in prediction.

df = df.drop("customerID", axis=1)

print("First 5 rows after dropping customerID:")
print(df.head())

# ## Target Variable Encoding
# Yes -> 1, No -> 0

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

print("Encoded Churn values:")
print(df["Churn"].head())

# ## Encoding Categorical Variables

df_encoded = pd.get_dummies(df, drop_first=True)

print("Encoded dataset sample:")
print(df_encoded.head())

# ## Correlation Analysis
# Correlation with Churn is calculated after encoding because correlation requires numerical values.
# This supports the feature analysis section in the report.

corr_with_churn = df_encoded.corr()["Churn"].sort_values(ascending=False)

print("Correlation with Churn:")
print(corr_with_churn)

corr_with_churn.to_csv("results/correlation_with_churn.csv")

# Save top correlation values with Churn, excluding Churn itself.
top_corr_with_churn = corr_with_churn.drop("Churn").abs().sort_values(ascending=False).head(10)

plt.figure(figsize=(10, 5))
plt.barh(top_corr_with_churn.index, top_corr_with_churn.values)
plt.xlabel("Absolute Correlation")
plt.ylabel("Feature")
plt.title("Top 10 Features Correlated with Churn")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("plots/top_10_correlation_with_churn.png", dpi=300, bbox_inches="tight")
plt.show()

# ## Feature and Target Selection

X = df_encoded.drop("Churn", axis=1)
y = df_encoded["Churn"]

print(X.shape)
print(y.shape)

# ## Sampling and Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y,
)

print(X_train.shape)
print(X_test.shape)

# ## Feature Scaling

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Scaling done")

# ## Decision Tree Classifier

dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_model.fit(X_train, y_train)

print("Decision Tree trained")

# ## Decision Tree Evaluation

dt_pred = dt_model.predict(X_test)

print("Decision Tree predictions sample:")
print(dt_pred[:10])

# Save Decision Tree structure plot
plt.figure(figsize=(20, 10))
plot_tree(
    dt_model,
    feature_names=X.columns,
    class_names=["Stayed", "Churned"],
    filled=True,
    max_depth=3,
)
plt.title("Decision Tree Structure")
plt.tight_layout()
plt.savefig("plots/decision_tree_structure.png", dpi=300, bbox_inches="tight")
plt.show()

print("Decision Tree Results")
print("Accuracy:", accuracy_score(y_test, dt_pred))
print("Precision:", precision_score(y_test, dt_pred))
print("Recall:", recall_score(y_test, dt_pred))
print("F1 Score:", f1_score(y_test, dt_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, dt_pred))

# Save Decision Tree confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    dt_pred,
    display_labels=["Stayed", "Churned"],
)
plt.title("Decision Tree Confusion Matrix")
plt.tight_layout()
plt.savefig("plots/decision_tree_confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

# ## Support Vector Machine Classifier & Evaluation

svm_model = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)
svm_model.fit(X_train_scaled, y_train)

print("SVM trained")

svm_pred = svm_model.predict(X_test_scaled)

print("SVM Results")
print("Accuracy:", accuracy_score(y_test, svm_pred))
print("Precision:", precision_score(y_test, svm_pred))
print("Recall:", recall_score(y_test, svm_pred))
print("F1 Score:", f1_score(y_test, svm_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, svm_pred))

# Save SVM confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    svm_pred,
    display_labels=["Stayed", "Churned"],
)
plt.title("SVM Confusion Matrix")
plt.tight_layout()
plt.savefig("plots/svm_confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

# ## Model Comparison

results = pd.DataFrame(
    {
        "Model": ["Decision Tree", "SVM"],
        "Accuracy": [
            accuracy_score(y_test, dt_pred),
            accuracy_score(y_test, svm_pred),
        ],
        "Precision": [
            precision_score(y_test, dt_pred),
            precision_score(y_test, svm_pred),
        ],
        "Recall": [
            recall_score(y_test, dt_pred),
            recall_score(y_test, svm_pred),
        ],
        "F1 Score": [
            f1_score(y_test, dt_pred),
            f1_score(y_test, svm_pred),
        ],
    }
)

print("Model comparison:")
print(results)
results.to_csv("results/model_comparison.csv", index=False)

# Save model comparison plot
results.set_index("Model").plot(kind="bar", figsize=(10, 5))
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("plots/model_performance_comparison.png", dpi=300, bbox_inches="tight")
plt.show()

# ## Feature Importance Analysis

feature_importance = pd.DataFrame(
    {
        "Feature": X.columns,
        "Importance": dt_model.feature_importances_,
    }
).sort_values(by="Importance", ascending=False)

print("Top 10 important features:")
print(feature_importance.head(10))
feature_importance.to_csv("results/feature_importance.csv", index=False)

# Save top 10 feature importance plot
top_features_df = feature_importance.head(10)

plt.figure(figsize=(10, 5))
plt.barh(top_features_df["Feature"], top_features_df["Importance"])
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Top 10 Important Features - Decision Tree")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("plots/top_10_feature_importance.png", dpi=300, bbox_inches="tight")
plt.show()

# ## Curse of Dimensionality Analysis

top_features = feature_importance.head(10)["Feature"].values

X_train_top = X_train[top_features]
X_test_top = X_test[top_features]

X_train_top_scaled = scaler.fit_transform(X_train_top)
X_test_top_scaled = scaler.transform(X_test_top)

dt_top = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_top.fit(X_train_top, y_train)
dt_top_pred = dt_top.predict(X_test_top)

svm_top = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)
svm_top.fit(X_train_top_scaled, y_train)
svm_top_pred = svm_top.predict(X_test_top_scaled)

dim_results = pd.DataFrame(
    {
        "Model": [
            "Decision Tree - All Features",
            "Decision Tree - Top 10 Features",
            "SVM - All Features",
            "SVM - Top 10 Features",
        ],
        "Accuracy": [
            accuracy_score(y_test, dt_pred),
            accuracy_score(y_test, dt_top_pred),
            accuracy_score(y_test, svm_pred),
            accuracy_score(y_test, svm_top_pred),
        ],
        "Precision": [
            precision_score(y_test, dt_pred),
            precision_score(y_test, dt_top_pred),
            precision_score(y_test, svm_pred),
            precision_score(y_test, svm_top_pred),
        ],
        "Recall": [
            recall_score(y_test, dt_pred),
            recall_score(y_test, dt_top_pred),
            recall_score(y_test, svm_pred),
            recall_score(y_test, svm_top_pred),
        ],
        "F1 Score": [
            f1_score(y_test, dt_pred),
            f1_score(y_test, dt_top_pred),
            f1_score(y_test, svm_pred),
            f1_score(y_test, svm_top_pred),
        ],
    }
)

print("Curse of dimensionality comparison:")
print(dim_results)
dim_results.to_csv("results/dimensionality_comparison.csv", index=False)

dim_results.set_index("Model").plot(kind="bar", figsize=(12, 6))
plt.title("All Features vs Top 10 Features")
plt.ylabel("Score")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig("plots/dimensionality_comparison.png", dpi=300, bbox_inches="tight")
plt.show()


kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_train_scaled)

silhouette = silhouette_score(X_train_scaled, clusters)
print("Silhouette Score:", silhouette)

cluster_summary = pd.DataFrame(
    {
        "Cluster": clusters,
        "Churn": y_train.values,
    }
)

cluster_churn_percentage = cluster_summary.groupby("Cluster")["Churn"].mean() * 100
print("Cluster churn percentage:")
print(cluster_churn_percentage)
cluster_churn_percentage.to_csv("results/cluster_churn_percentage.csv")

cluster_churn_percentage.plot(kind="bar", figsize=(8, 5))
plt.xlabel("Cluster")
plt.ylabel("Churn Percentage")
plt.title("Churn Percentage by Cluster")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("plots/cluster_churn_percentage.png", dpi=300, bbox_inches="tight")
plt.show()


df["Churn"].value_counts().plot(kind="bar", figsize=(7, 5))
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.title("Churn Distribution")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("plots/churn_distribution.png", dpi=300, bbox_inches="tight")
plt.show()

print("Churn percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)

# Monthly charges histogram
plt.figure(figsize=(8, 5))
plt.hist(df["MonthlyCharges"], bins=30)
plt.xlabel("Monthly Charges")
plt.ylabel("Number of Customers")
plt.title("Distribution of Monthly Charges")
plt.tight_layout()
plt.savefig("plots/monthly_charges_distribution.png", dpi=300, bbox_inches="tight")
plt.show()

# Tenure histogram
plt.figure(figsize=(8, 5))
plt.hist(df["tenure"], bins=30)
plt.xlabel("Tenure")
plt.ylabel("Number of Customers")
plt.title("Distribution of Customer Tenure")
plt.tight_layout()
plt.savefig("plots/tenure_distribution.png", dpi=300, bbox_inches="tight")
plt.show()


print("All plots were saved inside the 'plots' folder.")
print("All tables were saved inside the 'results' folder.")
