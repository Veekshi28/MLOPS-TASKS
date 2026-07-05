from feast import FeatureStore
import pandas as pd
import joblib

print("=" * 60)
print("Online Feature Retrieval using Feast")
print("=" * 60)

store = FeatureStore(repo_path="feature_repo/feature_repo")

model = joblib.load("models/iris_model.joblib")

online_features = store.get_online_features(
    features=[
        "iris_features:sepal_length",
        "iris_features:sepal_width",
        "iris_features:petal_length",
        "iris_features:petal_width",
    ],
    entity_rows=[
    {"iris_id":1001},
    {"iris_id":1002},
    {"iris_id":1003},
],
).to_dict()

print("\nRetrieved Features")

print(online_features)

X = pd.DataFrame(
    {
        "sepal_length": [online_features["sepal_length"][0]],
        "sepal_width": [online_features["sepal_width"][0]],
        "petal_length": [online_features["petal_length"][0]],
        "petal_width": [online_features["petal_width"][0]],
    }
)

prediction = model.predict(X)

print("\nPrediction :", prediction[0])

print("=" * 60)