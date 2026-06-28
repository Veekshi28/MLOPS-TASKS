# MLOps Week 2 Assignment – Integrating DVC into the IRIS Pipeline

## Student Information

* **Roll Number:** 22f3000448
* **Course:** MLOps
* **Assignment:** Week 2 – Integrating DVC into the IRIS Pipeline

---

## Assignment Objective

This project demonstrates how Data Version Control (DVC) can be integrated into a Machine Learning workflow to version datasets and model artifacts while storing large files in Google Cloud Storage (GCS).

The project satisfies the following assignment requirements:

* Initialize DVC inside a Git repository
* Configure Google Cloud Storage as the DVC remote
* Track datasets and trained models using DVC
* Create multiple versions of data and models
* Restore previous versions using Git and DVC checkout
* Maintain a reproducible machine learning workflow

---

## Project Structure

```text
.
├── data/
│   ├── iris.csv.dvc
│   └── .gitignore
│
├── models/
│   ├── iris_model.joblib.dvc
│   └── .gitignore
│
├── metrics/
│   └── metrics.json
│
├── train.py
├── augment_data.py
├── requirements.txt
├── README.md
│
├── .dvc/
├── .dvcignore
└── .gitignore
```

---

## Technologies Used

* Python
* DVC
* Git
* Google Cloud Storage
* Scikit-learn
* Pandas
* Joblib

---

## Machine Learning Pipeline

1. Load IRIS dataset
2. Split into training and testing sets
3. Train Random Forest Classifier
4. Evaluate model accuracy
5. Save trained model
6. Save evaluation metrics
7. Track data and model using DVC

---

## Dataset Versions

| Version   | Dataset Size |
| --------- | -----------: |
| Version 1 |  150 samples |
| Version 2 |  160 samples |
| Version 3 |  170 samples |

The additional samples were created by simulating new incoming data through dataset augmentation.

---

## DVC Workflow

Initialize DVC

```bash
dvc init
```

Track dataset

```bash
dvc add data/iris.csv
```

Track model

```bash
dvc add models/iris_model.joblib
```

Push artifacts

```bash
dvc push
```

Restore previous version

```bash
git checkout <commit>
dvc checkout
```

---

## Remote Storage

Google Cloud Storage is configured as the default DVC remote to store datasets and model artifacts.

---

## Reproducibility

Clone repository

```bash
git clone <repository-url>
```

Install dependencies

```bash
pip install -r requirements.txt
```

Pull DVC artifacts

```bash
dvc pull
```

Train model

```bash
python train.py
```
---
