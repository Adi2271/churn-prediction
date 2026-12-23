# Telecom Customer Churn Prediction

Predicts whether a telecom customer is likely to churn, using the IBM Telco
Customer Churn dataset, with a Streamlit app and basic drift monitoring.

## How it works

```
19 raw columns -> feature engineering -> preprocessing -> XGBoost
               -> churn probability -> compare with threshold (0.563)
```

The saved file `models/best_pipeline.joblib` holds both the pipeline and the threshold.

## Results (test set, 1409 customers)

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.556 | 0.766 | 0.542 | 0.754 | 0.631 | 0.846 | 0.660 |
| Decision Tree | 0.551 | 0.766 | 0.541 | 0.781 | 0.639 | 0.835 | 0.621 |
| Random Forest | 0.539 | 0.775 | 0.555 | 0.770 | 0.645 | 0.845 | 0.651 |
| **XGBoost (chosen)** | 0.563 | 0.766 | 0.542 | 0.767 | 0.635 | 0.847 | 0.664 |

- XGBoost was chosen by cross-validation. The models perform very similarly on the test set.
- It catches about 77% of churners. About 54% of customers it flags actually churn.
- The threshold was picked from out-of-fold predictions on the training data
  (best precision with recall >= 0.75), not from the test set.
- Class imbalance is handled with class weights (no SMOTE).
- Split: 5634 train / 1409 test, seed 42.

## App tabs

- **Predict:** enter customer details and get a churn probability
- **Results:** test metrics and model comparison
- **Insights:** SHAP and feature importance plots
- **Monitoring:** PSI drift check of logged inputs against training data

## Run locally (Windows, Python 3.12)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

**Live app:** https://churn-prediction-ad202.streamlit.app

## Drift monitoring

Each prediction is logged to `monitoring/predictions_log.csv`. PSI is computed
once there are at least 30 rows.

| PSI | Flag |
|---|---|
| 0.1 or less | OK |
| above 0.1 | Watch |
| above 0.25 | Alert |

Run it on its own with `python monitoring/drift.py`.

On Streamlit Cloud the disk is temporary, so the log can reset on restart.

## Project structure

```
app/          Streamlit app and tab modules
src/          config, data preparation, features
monitoring/   drift check
models/       saved pipeline
reports/      metrics, comparison table, figures
data/         reference data for the app and monitoring
```

