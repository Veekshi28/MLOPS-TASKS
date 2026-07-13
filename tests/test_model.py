import json
import joblib
import pandas as pd

from sklearn.metrics import accuracy_score

DATA_PATH = "data/iris.csv"
MODEL_PATH = "models/iris_model.joblib"
METRICS_PATH = "metrics/metrics.json"


def test_model_exists():
    model = joblib.load(MODEL_PATH)
    assert model is not None


def test_model_accuracy():
    df = pd.read_csv(DATA_PATH)

    X = df.drop("species", axis=1)
    y = df["species"]

    model = joblib.load(MODEL_PATH)
    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)

    assert accuracy >= 0.90


def test_metrics_file():
    with open(METRICS_PATH) as f:
        metrics = json.load(f)

    assert "accuracy" in metrics
    assert metrics["accuracy"] >= 0.90