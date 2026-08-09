import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

mlflow.set_experiment("IRIS_MLSecOps")

datasets = {
    "0": "data/iris.csv",
    "5": "data/iris_5.csv",
    "10": "data/iris_10.csv",
    "50": "data/iris_50.csv"
}

os.makedirs("models", exist_ok=True)

for poison_level, dataset in datasets.items():

    print("=" * 60)
    print(f"Training using {dataset}")

    df = pd.read_csv(dataset)

    X = df.drop("species", axis=1)
    y = df["species"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    with mlflow.start_run(run_name=f"{poison_level}_percent_poison"):

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test,
            predictions,
            average="weighted"
        )
        recall = recall_score(
            y_test,
            predictions,
            average="weighted"
        )
        f1 = f1_score(
            y_test,
            predictions,
            average="weighted"
        )

        mlflow.log_param(
            "poisoning_level",
            poison_level
        )

        mlflow.log_metric(
            "accuracy",
            accuracy
        )

        mlflow.log_metric(
            "precision",
            precision
        )

        mlflow.log_metric(
            "recall",
            recall
        )

        mlflow.log_metric(
            "f1_score",
            f1
        )

        mlflow.sklearn.log_model(
            model,
            "model"
        )

        model_path = f"models/model_{poison_level}.joblib"

        joblib.dump(model, model_path)

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")

print("=" * 60)
print("Finished all MLflow runs.")