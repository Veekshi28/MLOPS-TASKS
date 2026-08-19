# IRIS Classifier Model Card

## Model Overview

This model is a Random Forest classifier designed to classify
IRIS flowers into setosa, versicolor, and virginica.

The model is used as an educational example for demonstrating
machine learning explainability, fairness evaluation,
data drift monitoring, and responsible ML governance.

## Intended Use

The model is intended for educational and experimental purposes.

It should not be used for safety-critical or high-impact
production decisions without additional validation.

## Training Data

The model uses the IRIS dataset with four features:

- sepal length
- sepal width
- petal length
- petal width

The location attribute is included only for fairness analysis
and is explicitly excluded from model training.

## Model

Algorithm:

Random Forest Classifier

Number of estimators:

100

Random state:

42

## Performance

The model is evaluated using:

- Accuracy
- Precision
- Recall

Fairness metrics are also calculated separately for location
groups 0 and 1 using Fairlearn MetricFrame.

The detailed results are available in:

`week9_outputs/fairness_by_location.csv`

## Explainability

SHAP is used to explain model predictions.

Class-specific SHAP summary plots are generated for:

- Setosa
- Versicolor
- Virginica

The virginica explanation is available at:

`week9_outputs/shap_virginica.png`

## Fairness

Location is treated as a sensitive attribute.

Location is randomly assigned and is not used as a training
feature.

Fairness is evaluated by comparing accuracy, precision, and
recall between location groups.

Because location is randomly assigned, approximately similar
performance is expected between the groups.

Small differences can occur because the dataset is small.

## Drift Monitoring

A simulated production dataset is created by shifting feature
distributions.

The Kolmogorov-Smirnov two-sample test is used to compare
training and simulated production distributions.

Results are available in:

`week9_outputs/drift_results.csv`

## Limitations

The IRIS dataset is small and primarily educational.

The randomly assigned location attribute does not represent
a real demographic attribute.

Therefore, the fairness analysis demonstrates the mechanics
of fairness auditing rather than proving fairness in a real
demographic population.

The simulated production distribution is also artificial and
does not represent actual production traffic.

## Governance

For a production ML system, governance should include:

- training-data provenance
- model versioning
- performance monitoring
- fairness monitoring
- explainability reports
- drift monitoring
- model documentation
- audit trails
- defined model limitations
- approval and review procedures