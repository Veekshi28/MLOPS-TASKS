# MLOps Week 3 Assignment
## Integrating Feast Feature Store into the IRIS Pipeline

### IITM BS Roll Number
**22f3000448**

---

# Objective

The objective of this assignment is to integrate the Feast Feature Store into the IRIS Machine Learning Pipeline.

Unlike the previous assignment, where Data Version Control (DVC) was used to version datasets and models, this assignment introduces a Feature Store to ensure that both model training and model inference use the exact same feature definitions, thereby eliminating training-serving skew.

---

# Learning Objectives

- Initialize a Feast Feature Repository
- Configure Feast with a local SQLite backend
- Define Entity, File Source and Feature View
- Register feature definitions
- Materialize features into the online store
- Retrieve historical features for model training
- Retrieve online features for inference
- Train and predict using Feast instead of directly reading datasets

---

# Project Structure

```
22f3000448_MLOPS_WEEKLY_ASSIGNMENT
│
├── README.md
├── requirements.txt
├── train.py
├── predict.py
│
├── models
│   └── iris_model.joblib
│
├── feature_repo
│   └── feature_repo
│       ├── feature_store.yaml
│       ├── example_repo.py
│       ├── __init__.py
│       ├── data
│       │   ├── iris_data_adapted_for_feast.csv
│       │   ├── iris_data_adapted_for_feast.parquet
│       │   ├── registry.db
│       │   └── online_store.db
│       └── __pycache__
│
└── .gitignore
```

---

# Environment

- Python 3.12
- Feast 0.46.0
- Scikit-learn 1.5.2
- Pandas 2.2.3
- PyArrow 17.0.0
- Joblib 1.4.2

---

# Task 1
## Initialize Feast Feature Repository

Initialized a new Feast Feature Repository.

```
feast init feature_repo
```

Configured Feast to use

- Local Provider
- SQLite Online Store
- Local Registry

---

# Task 2
## Define Entity, Data Source and Feature View

Created an Entity named

```
iris
```

Created a FileSource pointing to the adapted IRIS dataset.

Created a FeatureView named

```
iris_features
```

Features included

- sepal_length
- sepal_width
- petal_length
- petal_width

The dataset also contains

- iris_id
- event_timestamp
- created_timestamp
- species

The timestamp columns were added to satisfy Feast's requirements for historical feature retrieval and online materialization.

---

# Task 3
## Register Feature Definitions

Applied the Feast repository.

```
feast apply
```

Successfully created

- Project
- Entity
- Feature View
- SQLite Online Store

---

## Materialize Features

Materialized historical features into the online store.

```
feast materialize \
"2025-09-17T10:40:17+00:00" \
"2025-10-01T10:40:17+00:00"
```

Materialization completed successfully.

---

# Task 4
## Train Model using Feast Offline Store

Instead of reading the CSV directly, the training pipeline retrieves features from Feast using

```
get_historical_features()
```

Workflow

```
Feature Store
        │
        ▼
Historical Feature Retrieval
        │
        ▼
Training DataFrame
        │
        ▼
Train/Test Split
        │
        ▼
Random Forest Classifier
        │
        ▼
Model Saved
```

Model

- Random Forest Classifier

Training Accuracy

```
1.0000
```

Output

```
models/iris_model.joblib
```

---

# Task 5
## Online Feature Retrieval and Inference

Loaded the trained model

Retrieved features from Feast Online Store using

```
get_online_features()
```

Fetched features using

```
iris_id
```

Performed prediction using the retrieved online features.

Example Prediction

```
Prediction : versicolor
```

This demonstrates that inference also uses Feast rather than directly accessing the dataset.

---

# Feast Workflow

```
Raw Dataset
      │
      ▼
Feature Store
      │
      ├──────────────┐
      ▼              ▼
Offline Store    Online Store
      │              │
      ▼              ▼
Training       Real-time Inference
```

---

# Technologies Used

- Python
- Feast Feature Store
- SQLite
- Pandas
- Scikit-learn
- Joblib
- PyArrow
- Git
- GitHub
- Google Cloud Platform

---

# Assignment Outcome

Successfully completed

- Feast Repository Initialization
- SQLite Backend Configuration
- Entity Definition
- File Source Definition
- Feature View Definition
- Feast Apply
- Feature Materialization
- Historical Feature Retrieval
- Offline Model Training
- Online Feature Retrieval
- Model Inference

The IRIS Machine Learning Pipeline now uses Feast as the centralized feature store, ensuring consistent feature definitions for both training and inference.

---

# Commands Executed

Initialize Feast

```
feast init feature_repo
```

Register Feature Definitions

```
feast apply
```

Materialize Features

```
feast materialize \
"2025-09-17T10:40:17+00:00" \
"2025-10-01T10:40:17+00:00"
```

Train Model

```
python train.py
```

Run Inference

```
python predict.py
```

---

# Conclusion

This assignment demonstrates the integration of the Feast Feature Store into an end-to-end Machine Learning pipeline.

Using Feast enables a single source of truth for feature engineering, ensuring that both offline model training and online inference consume identical feature definitions, thereby reducing training-serving skew and improving production readiness.
