# Predictive Maintenance System

A machine learning project with a Flask web app that estimates whether a machine is likely to fail,
based on its operating conditions. I built it as part of my Data Science internship.

## The problem
A sudden breakdown stops production and is costly to repair. If risky machines can be spotted from
their sensor readings, they can be checked before they fail.

## Data
The dataset (`ai4i-predictive-maintenance.csv`) has the product type (L, M, H), air and process
temperature, rotational speed, torque and tool wear. The target is `Machine failure`.

I left out the ID columns and the five failure-type columns (TWF, HDF, PWF, OSF, RNF). The failure
types are only known once a machine has failed, so using them would leak the answer to the model.

## Approach
- Checked for missing values, duplicates and inconsistent rows. Outliers were kept, since extreme
  readings can be real warning signs.
- Explored the data with ten charts. Failures are rare, so accuracy alone says little.
- Added three features: temperature difference, power, and tool wear x torque.
- Split the data 80/20 (stratified) and kept all preprocessing inside a scikit-learn pipeline.
- Tuned Logistic Regression, Decision Tree, Random Forest and a neural network (MLP) using 5-fold
  cross-validation with PR-AUC.

## Results
The final model is the one with the best cross-validated PR-AUC. Its alarm threshold favours recall,
because missing a failure is usually worse than an unnecessary inspection. The trade-off is more
false alarms.

Scores for all four models are shown on the app's dashboard and in the notebook.

## The app
- Dashboard with dataset figures and model scores
- Failure prediction for a single machine
- Batch prediction from a CSV file
- Low, Medium and High risk categories
- Checks for invalid input

## Running it
    git clone https://github.com/najmaaa04/predictive-maintenance-flask.git
    cd predictive-maintenance-flask
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    python app.py

Then open http://127.0.0.1:5000. `sample_batch.csv` can be used to try batch prediction.
On macOS or Linux, activate with `source venv/bin/activate`.

## Files
- `predictive_maintenance.ipynb`: analysis and model training
- `app.py`: web routes
- `predictor.py`: input checks and prediction
- `features.py`: derived features
- `model.pkl`, `metadata.json`: saved model, threshold and scores
- `templates/`, `static/`: web pages and styling

## Screenshots
![Dashboard](screenshots/dashboard.png)
![Single prediction](screenshots/single_prediction.png)
![Batch results](screenshots/batch_results.png)

