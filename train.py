import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


DATA_PATH = "data/iris.csv"
MODEL_PATH = "models/iris_model.joblib"
METRICS_PATH = "metrics/metrics.json"


def load_data():
    df = pd.read_csv(DATA_PATH)

    X = df.drop("species", axis=1)
    y = df["species"]

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


def train():
    print("=" * 50)
    print("Loading Dataset...")
    X_train, X_test, y_train, y_test = load_data()

    print(f"Training Samples : {len(X_train)}")
    print(f"Testing Samples  : {len(X_test)}")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    print("\nTraining Model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    os.makedirs("models", exist_ok=True)
    os.makedirs("metrics", exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    metrics = {
        "accuracy": round(float(accuracy), 4),
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "total_samples": len(X_train) + len(X_test)
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=4)

    print("\nTraining Completed Successfully!")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Model saved to : {MODEL_PATH}")
    print(f"Metrics saved to : {METRICS_PATH}")
    print("=" * 50)


if __name__ == "__main__":
    train()