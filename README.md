# IRIS ML Pipeline on Vertex AI/Agent Platform

## Objective

Build an end-to-end IRIS classification pipeline using Google Cloud Platform (GCP), Vertex AI Workbench, and Google Cloud Storage (GCS).

## Files

### train.py

* Loads IRIS dataset
* Splits data into train and test sets
* Trains Decision Tree Classifier
* Generates predictions
* Saves model.joblib
* Saves metrics.json
* Uploads artifacts to GCS using timestamp-based folders

### inference.py

* Fetches latest trained model from GCS
* Loads evaluation data
* Performs inference
* Generates predictions

### iris_pipeline.ipynb

Notebook used for initial experimentation and setup.

## GCS Structure

artifacts/

* timestamp_1/
* timestamp_2/

Each folder contains:

* model.joblib
* predictions.csv
* metrics.json

## Technologies Used

* Python
* Scikit-learn
* Google Cloud Storage
* Vertex AI Workbench
* JupyterLab
