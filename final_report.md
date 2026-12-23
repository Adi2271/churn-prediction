# Final Report: Telecom Customer Churn Prediction

## 1. Objective
Predict which telecom customers are likely to churn, so they can be targeted
for retention before they leave.

## 2. Data
IBM Telco Customer Churn dataset: 7043 customers, 19 input columns, target `Churn`.
Split into 5634 training and 1409 test rows (seed 42). 374 test customers
(about 27%) churned, so the classes are imbalanced.

## 3. Method
1. Data cleaning and exploratory analysis.
2. Engineered features: `tenure_group`, `avg_charge`, `num_services`,
   `has_support`, `is_autopay`.
3. A single pipeline (features, preprocessing, classifier), so training and the
   app process raw data the same way.
4. Compared Logistic Regression, Decision Tree, Random Forest and XGBoost.
5. Handled imbalance with class weights (no SMOTE).

## 4. Model and threshold choice
XGBoost was chosen by cross-validation. The threshold (0.563) was picked from
out-of-fold training predictions: best precision with recall of at least 0.75.
The test set was not used to choose the model or threshold.

## 5. Results (test set)

| Metric | Value |
|---|---|
| ROC-AUC | 0.847 |
| PR-AUC | 0.664 |
| Precision | 0.542 |
| Recall | 0.767 |
| F1 | 0.635 |
| Accuracy | 0.766 |

| | Predicted stay | Predicted churn |
|---|---|---|
| **Actually stayed** | 792 | 243 |
| **Actually churned** | 87 | 287 |

The model catches 287 of 374 churners and misses 87. It also flags 243 customers
who stayed. This suits cases where a retention offer costs less than losing a customer.

The four models are close (ROC-AUC 0.835 to 0.847). Random Forest has slightly
higher test accuracy, precision and F1, but the model was not re-picked on test results.

## 6. Deployment and monitoring
A Streamlit app provides prediction, results, insights and monitoring tabs.
Inputs are logged, and PSI compares them with the training data once 30 rows exist.

## 7. Limitations
- About 46% of flagged customers did not churn.
- The threshold was chosen on training out-of-fold predictions, and test recall
  and precision may differ on new data.
- A single public dataset and one train/test split.
- PSI detects changes in inputs, not drops in model accuracy.
- The prediction log is temporary on Streamlit Cloud.

## 8. Future work
- Choose the threshold using actual retention and churn costs.
- Track real outcomes to measure accuracy over time.