import pandas as pd
import joblib
from google.cloud import storage

BUCKET_NAME = "mlops-course-500310-week1-unique"

client = storage.Client()

bucket = client.bucket(BUCKET_NAME)

blobs = list(bucket.list_blobs(prefix="artifacts/"))

folders = []

for blob in blobs:
    parts = blob.name.split("/")

    if len(parts) > 2:
        folders.append(parts[1])

latest_folder = sorted(list(set(folders)))[-1]

print("Using model from:", latest_folder)

blob = bucket.blob(
    f"artifacts/{latest_folder}/model.joblib"
)

blob.download_to_filename("latest_model.joblib")

model = joblib.load("latest_model.joblib")

data = pd.read_csv("data/iris.csv")

X = data.iloc[:, :-1]

preds = model.predict(X)

pd.DataFrame(preds).to_csv(
    "latest_predictions.csv",
    index=False
)

print("Inference complete")