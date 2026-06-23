import pandas as pd
import joblib
import json
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from google.cloud import storage


# CONFIG
BUCKET_NAME = "mlops-course-500310-week1-unique"

# LOAD DATA
data = pd.read_csv("data/iris.csv")

X = data.iloc[:, :-1]
y = data.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# TRAIN MODEL
model = DecisionTreeClassifier()
model.fit(X_train, y_train)
preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)


# TIMESTAMP
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
local_folder = f"artifacts/{timestamp}"

import os
os.makedirs(local_folder, exist_ok=True)


# SAVE MODEL
joblib.dump(model, f"{local_folder}/model.joblib")

# SAVE PREDICTIONS
pd.DataFrame(preds, columns=["prediction"]).to_csv(
    f"{local_folder}/predictions.csv",
    index=False
)

# SAVE METRICS
metrics = {
    "accuracy": float(acc)
}
with open(f"{local_folder}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)


# UPLOAD TO GCS
client = storage.Client()
bucket = client.bucket(BUCKET_NAME)

for file_name in [
    "model.joblib",
    "predictions.csv",
    "metrics.json"
]:
    blob = bucket.blob(
        f"artifacts/{timestamp}/{file_name}"
    )

    blob.upload_from_filename(
        f"{local_folder}/{file_name}"
    )

print("Training complete")
print("Timestamp:", timestamp)
print("Accuracy:", acc)