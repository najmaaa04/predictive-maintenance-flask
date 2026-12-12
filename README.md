# Predictive Maintenance System using Machine Learning and Flask

## Problem Statement
Unexpected machine failures cause downtime and repair costs. This project analyses machine operating
conditions and sensor readings to estimate the risk of failure, so maintenance can be planned early.

## Dataset
File: `ai4i-predictive-maintenance.csv`

| Column | Description |
|---|---|
| UDI, Product ID | Identifiers (not used) |
| Type | Product quality: L, M or H |
| Air temperature [K] | Surrounding air temperature |
| Process temperature [K] | Temperature of the process |
| Rotational speed [rpm] | Spindle speed |
| Torque [Nm] | Rotational force |
| Tool wear [min] | Minutes the tool has been used |
| Machine failure | **Target**: 1 = failure, 0 = normal |
| TWF, HDF, PWF, OSF, RNF | Failure types (excluded to prevent data leakage) |

## Methodology
1. **Data cleaning:** checked missing values, duplicates, outliers and inconsistent labels. Outliers were
   kept because extreme readings are real operating conditions.
2. **EDA:** ten visualizations covering class imbalance, sensor distributions and relationships with failure.
3. **Feature engineering:** temperature difference, mechanical power, and tool wear x torque.
4. **Preprocessing:** median imputation and scaling for numeric features, one-hot encoding for Type,
   all inside a scikit-learn pipeline fitted only on training data.
5. **Split:** 80% training, 20% testing, stratified by the target.
6. **Models:** Logistic Regression, Decision Tree, Random Forest and Artificial Neural Network (MLP).
7. **Tuning:** randomized search with 5-fold stratified cross-validation, scored by PR-AUC.
8. **Threshold:** chosen for the best F2 score on training data, giving more weight to recall.

## Model Comparison
Test set results:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | | | | | | |
| Decision Tree | | | | | | |
| Random Forest | | | | | | |
| ANN | | | | | | |

**Final model:** _add model name_. It had the highest cross-validated PR-AUC.

**Trade-off:** a missed failure can cause a breakdown, while a false alarm costs an extra inspection.
The threshold therefore favours recall. Lowering it catches more failures but raises more false alarms.

## Application Features
- Dashboard with dataset statistics and model evaluation results
- Single machine prediction with failure probability and risk category
- Batch prediction from a CSV file
- Input validation and error messages

Risk categories: **High** (at or above the threshold), **Medium** (at least half the threshold),
**Low** (below that).

## Setup Instructions
    git clone https://github.com/YOUR-USERNAME/predictive-maintenance-flask.git
    cd predictive-maintenance-flask
    python -m venv venv
    venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
    pip install -r requirements.txt

## How to Run
    python app.py

Open http://127.0.0.1:5000 in a browser. Use `sample_batch.csv` to try batch prediction.

## Project Structure
    app.py                          Flask routes
    predictor.py                    Model loading, validation and prediction
    features.py                     Feature engineering
    model.pkl                       Trained pipeline (preprocessing and model)
    metadata.json                   Threshold, statistics and metrics
    predictive_maintenance.ipynb    EDA, training and evaluation
    requirements.txt                Dependencies
    templates/                      HTML pages
    static/                         CSS
    screenshots/                    Application screenshots

## Screenshots
![Dashboard](screenshots/dashboard.png)
![Single prediction](screenshots/single_prediction.png)
![Batch results](screenshots/batch_results.png)
![Validation error](screenshots/validation_error.png)
