# Telecom Customer Churn Prediction

A machine learning project that estimates how likely a telecom customer is to
leave the provider (churn), with a command-line scoring script, a Streamlit web
app and basic data drift monitoring.

**Live app:** https://churn-prediction-ad202.streamlit.app

## Quick start for evaluators

You need **Python 3.12** and an internet connection for the one-time install.
Open a terminal in the project folder (the folder that contains `main.py`).

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

Linux / macOS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

After activating the environment, `python main.py` is all you need. No model is
trained; the script loads the saved one and scores two sample datasets.

## Problem statement

Losing a customer usually costs more than trying to keep one. Given a
customer's account details, the project predicts whether they are likely to
churn, so that retention offers can be targeted.

## Dataset

IBM Telco Customer Churn (`data/raw/`): 7,043 customers, 19 input features,
target `Churn` (about 27% "Yes").

- Demographics: gender, SeniorCitizen, Partner, Dependents
- Account: tenure, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges
- Services: PhoneService, MultipleLines, InternetService, OnlineSecurity,
  OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies

## Workflow

1. **Cleaning** (`src/data_prep.py`): blank `TotalCharges` becomes 0, `SeniorCitizen`
   becomes Yes/No, "No internet/phone service" becomes "No", `customerID` is dropped.
2. **EDA** (`notebooks/01_eda.ipynb`).
3. **Split:** stratified 80/20 (5,634 train / 1,409 test), seed 42.
4. **Feature engineering** (`src/features.py`): `tenure_group`, `avg_charge`,
   `num_services`, `has_support`, `is_autopay`.
5. **Preprocessing:** scaling for numeric columns, one-hot encoding for categories.
6. **Modelling** (`notebooks/02_features.ipynb`): cross-validation, tuning,
   threshold selection, evaluation and saving the model.

The saved file `models/best_pipeline.joblib` holds the whole pipeline
(features, preprocessing, XGBoost) and the decision threshold.

```
19 raw columns -> feature engineering -> preprocessing -> XGBoost
               -> churn probability -> churn if probability >= 0.563
```

## Algorithms and model selection

Logistic Regression, Decision Tree, Random Forest and XGBoost were compared
with 5-fold cross-validation on the training data. Class imbalance is handled
with class weights (no SMOTE).

XGBoost and Random Forest were then tuned with a randomized search. XGBoost was
chosen for the highest cross-validated ROC-AUC (0.849, against 0.848 for the
tuned Random Forest). The margin is very small, and the untuned Logistic
Regression also scored about 0.848.

The threshold (0.563439667224884) was picked from out-of-fold predictions on the
training data: the best precision with recall of at least 0.75.

## Evaluation results (test set, 1,409 customers)

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.556 | 0.766 | 0.542 | 0.754 | 0.631 | 0.846 | 0.660 |
| Decision Tree | 0.551 | 0.766 | 0.541 | 0.781 | 0.639 | 0.835 | 0.621 |
| Random Forest | 0.539 | 0.775 | 0.555 | 0.770 | 0.645 | 0.845 | 0.651 |
| **XGBoost (chosen)** | 0.563 | 0.766 | 0.542 | 0.767 | 0.635 | 0.847 | 0.664 |

The final model catches 287 of 374 churners (87 missed) and also flags 243
customers who stayed. Random Forest scores slightly higher on test accuracy,
precision and F1; the model was not re-picked using test results.

## Running `main.py`

```bash
python main.py                              # the two bundled samples
python main.py path/to/a.csv path/to/b.csv  # your own files
```

Each sample has 200 real customers from the **test split** (no training rows,
no overlap between the two). To rebuild them: `python scripts/make_sample_data.py`.

| Sample | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| `data/sample_dataset_1.csv` | 0.735 | 0.500 | 0.736 | 0.595 | 0.809 |
| `data/sample_dataset_2.csv` | 0.730 | 0.493 | 0.660 | 0.565 | 0.830 |

These are lower than the full test set figures. Small samples vary, so use the
full test set results above to judge the model.

**Your own CSV files** need the 19 feature columns listed under Dataset, with
the same spelling. Raw IBM values and cleaned values are both accepted.
`customerID` and `Churn` (Yes/No or 1/0) are optional; metrics are printed only
when `Churn` is present. Unknown category values or invalid numbers are reported
as errors.

### Output files

| File | Contents |
|---|---|
| `outputs/predictions_dataset_1.csv` | predictions for the first dataset |
| `outputs/predictions_dataset_2.csv` | predictions for the second dataset |

Columns: `customerID`, `actual_churn` (1 = churned), `churn_probability`,
`predicted_churn` (1 = churn), `threshold`. The first two appear only if the
input has them. The files are overwritten on each run.

## Running the Streamlit app

With the environment activated:

```bash
streamlit run app/streamlit_app.py
```

Then open http://localhost:8501. Tabs:

- **Predict:** enter customer details and get a churn probability
- **Model results:** test metrics and model comparison
- **Insights:** SHAP and feature importance figures
- **Monitoring:** PSI drift check of logged inputs against training data

## Drift monitoring

Each prediction made in the app is logged to `monitoring/predictions_log.csv`.
PSI is computed once there are at least 30 rows. PSI 0.1 or less is OK, above
0.1 is Watch, above 0.25 is Alert. To run it on its own:
`python monitoring/drift.py`. `main.py` does not write to this log.

## Project structure

```
main.py                 command-line scoring (start here)
app/                    Streamlit app and tab modules
src/                    config, data cleaning, feature engineering
models/                 saved pipeline and threshold
data/
  raw/                  original IBM dataset
  processed/            cleaned data and train/test split
  reference/            training data used by the app and monitoring
  sample_dataset_1.csv  sample inputs for main.py
  sample_dataset_2.csv
outputs/                prediction files written by main.py
notebooks/              01_eda, 02_features
monitoring/             PSI drift check
reports/                metrics, model comparison, figures
scripts/                rebuilds the sample datasets
final_report.md         project report
requirements.txt        needed to run main.py and the app
requirements-dev.txt    extra tools for the notebooks
```

## Technologies

Python 3.12, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, joblib,
Streamlit, Matplotlib. The notebooks also use Jupyter, seaborn and SciPy
(`pip install -r requirements-dev.txt`).

## Limitations

- About 46% of customers flagged as churners did not churn.
- Results come from one public dataset and a single train/test split.
- The dataset is a snapshot, so it does not show *when* a customer will leave.
- Gender and SeniorCitizen are model inputs; fairness across groups was not evaluated.
- Predicted probabilities come from a class-weighted model and are not calibrated:
  treat them as risk scores, not exact chances.
- Feature importance and SHAP show associations, not causes. The SHAP figure is a
  saved image; the app does not compute explanations per customer.
- PSI detects changes in inputs, not drops in accuracy.
- On Streamlit Cloud the prediction log is temporary and can reset.
- The saved model is a pickle file: use the pinned library versions, and only
  load model files you trust.
- The notebooks were last run on Python 3.14; the app and `main.py` were tested
  on Python 3.12.
