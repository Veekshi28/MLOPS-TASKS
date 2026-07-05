from feast import FeatureStore
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

print("=" * 60)
print("Training using Feast Offline Store")
print("=" * 60)

# Connect to Feast Repository
store = FeatureStore(repo_path="feature_repo/feature_repo")

# Read entity dataframe directly from parquet
entity_df = pd.read_parquet(
    "feature_repo/feature_repo/data/iris_data_adapted_for_feast.parquet"
)[["iris_id", "event_timestamp"]]

# Fetch historical features from Feast
training_df = store.get_historical_features(
    entity_df=entity_df,
    features=[
        "iris_features:sepal_length",
        "iris_features:sepal_width",
        "iris_features:petal_length",
        "iris_features:petal_width",
    ],
).to_df()

# Read labels
labels = pd.read_parquet(
    "feature_repo/feature_repo/data/iris_data_adapted_for_feast.parquet"
)[["iris_id", "event_timestamp", "species"]]

training_df = training_df.merge(
    labels,
    on=["iris_id", "event_timestamp"],
)

print("\nTraining Dataset")
print(training_df.head())

X = training_df[
    [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]
]

y = training_df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

model = RandomForestClassifier(random_state=42)

model.fit(X_train, y_train)

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/iris_model.joblib")

print("\nAccuracy :", round(accuracy, 4))
print("Model saved to models/iris_model.joblib")
print("=" * 60)