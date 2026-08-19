import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score
)

from fairlearn.metrics import MetricFrame
from scipy.stats import ks_2samp


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = "data/iris_location.csv"
OUTPUT_DIR = "week9_outputs"

FEATURES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]

TARGET = "species"
SENSITIVE_ATTRIBUTE = "location"

RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_FILE)

print("=" * 70)
print("WEEK 9 - EXPLAINABILITY, FAIRNESS AND DRIFT")
print("=" * 70)

print("\nDataset shape:")
print(df.shape)

print("\nDataset columns:")
print(df.columns.tolist())

print("\nLocation distribution:")
print(df[SENSITIVE_ATTRIBUTE].value_counts().sort_index())


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X = df[FEATURES]
y = df[TARGET]
location = df[SENSITIVE_ATTRIBUTE]

X_train, X_test, y_train, y_test, location_train, location_test = (
    train_test_split(
        X,
        y,
        location,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )
)


# ============================================================
# TRAIN CLASSIFIER
# ============================================================

print("\n" + "=" * 70)
print("MODEL TRAINING")
print("=" * 70)

print("\nTraining features:")
print(FEATURES)

print("\nSensitive attribute excluded from training:")
print(SENSITIVE_ATTRIBUTE)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_STATE
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)


# ============================================================
# OVERALL PERFORMANCE
# ============================================================

overall_accuracy = accuracy_score(
    y_test,
    predictions
)

overall_precision = precision_score(
    y_test,
    predictions,
    average="weighted",
    zero_division=0
)

overall_recall = recall_score(
    y_test,
    predictions,
    average="weighted",
    zero_division=0
)

print("\nOverall model performance:")
print(f"Accuracy : {overall_accuracy:.4f}")
print(f"Precision: {overall_precision:.4f}")
print(f"Recall   : {overall_recall:.4f}")


# ============================================================
# TASK 2 - FAIRLEARN
# ============================================================

print("\n" + "=" * 70)
print("TASK 2 - FAIRNESS ANALYSIS WITH FAIRLEARN")
print("=" * 70)


def accuracy_metric(y_true, y_pred):
    return accuracy_score(
        y_true,
        y_pred
    )


def precision_metric(y_true, y_pred):
    return precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )


def recall_metric(y_true, y_pred):
    return recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )


metric_frame = MetricFrame(
    metrics={
        "accuracy": accuracy_metric,
        "precision": precision_metric,
        "recall": recall_metric
    },
    y_true=y_test,
    y_pred=predictions,
    sensitive_features=location_test
)

print("\nMetrics by location:")
print(metric_frame.by_group)

print("\nOverall metrics:")
print(metric_frame.overall)

print("\nDifference between groups:")
print(metric_frame.difference())

print("\nRatio between groups:")
print(metric_frame.ratio())


metric_frame.by_group.to_csv(
    f"{OUTPUT_DIR}/fairness_by_location.csv"
)


# ============================================================
# TASK 3 - SHAP
# ============================================================

print("\n" + "=" * 70)
print("TASK 3 - SHAP EXPLAINABILITY")
print("=" * 70)

print("\nCreating full-dataset SHAP explanation...")

# Assignment specifically asks for full dataset explanation
X_full = df[FEATURES]

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_full)

class_names = list(model.classes_)

print("\nClasses:")
print(class_names)

print("\nSHAP output shape:")
if isinstance(shap_values, list):
    for i, values in enumerate(shap_values):
        print(
            class_names[i],
            values.shape
        )
else:
    print(shap_values.shape)


# ============================================================
# CREATE CLASS-SPECIFIC SHAP SUMMARY PLOTS
# ============================================================

for class_index, class_name in enumerate(class_names):

    print(
        f"\nGenerating SHAP summary plot for {class_name}..."
    )

    if isinstance(shap_values, list):

        values = shap_values[class_index]

    else:

        # Modern SHAP multiclass format:
        # samples x features x classes
        values = shap_values[:, :, class_index]

    plt.figure()

    shap.summary_plot(
        values,
        X_full,
        feature_names=FEATURES,
        show=False
    )

    plt.title(
        f"SHAP Summary Plot - {class_name}"
    )

    plt.tight_layout()

    output_path = (
        f"{OUTPUT_DIR}/shap_{class_name}.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Saved: {output_path}"
    )


# ============================================================
# TASK 4 - DATA DRIFT
# ============================================================

print("\n" + "=" * 70)
print("TASK 4 - DATA DRIFT")
print("=" * 70)

print(
    "\nCreating simulated production dataset..."
)

production = X.copy()

# Simulate distribution changes
production["petal_length"] = (
    production["petal_length"] + 1.0
)

production["sepal_length"] = (
    production["sepal_length"] + 0.3
)

production_file = (
    f"{OUTPUT_DIR}/production_simulated.csv"
)

production.to_csv(
    production_file,
    index=False
)

print(
    f"Saved simulated production data: {production_file}"
)


# ============================================================
# KOLMOGOROV-SMIRNOV DRIFT TEST
# ============================================================

drift_results = []

for feature in FEATURES:

    statistic, p_value = ks_2samp(
        X[feature],
        production[feature]
    )

    drift_detected = p_value < 0.05

    drift_results.append(
        {
            "feature": feature,
            "ks_statistic": statistic,
            "p_value": p_value,
            "drift_detected": drift_detected
        }
    )


drift_df = pd.DataFrame(
    drift_results
)

print("\nDrift results:")
print(
    drift_df.to_string(index=False)
)

drift_df.to_csv(
    f"{OUTPUT_DIR}/drift_results.csv",
    index=False
)


# ============================================================
# DRIFT DISTRIBUTION PLOTS
# ============================================================

print("\nGenerating drift plots...")

for feature in FEATURES:

    plt.figure(figsize=(8, 5))

    plt.hist(
        X[feature],
        bins=15,
        alpha=0.6,
        label="Training"
    )

    plt.hist(
        production[feature],
        bins=15,
        alpha=0.6,
        label="Simulated Production"
    )

    plt.xlabel(feature)
    plt.ylabel("Frequency")

    plt.title(
        f"Training vs Production: {feature}"
    )

    plt.legend()

    plt.tight_layout()

    output_path = (
        f"{OUTPUT_DIR}/drift_{feature}.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Saved: {output_path}"
    )


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("WEEK 9 ANALYSIS COMPLETED")
print("=" * 70)

print("\nGenerated files:")

for filename in sorted(
    os.listdir(OUTPUT_DIR)
):
    print(
        f" - {filename}"
    )