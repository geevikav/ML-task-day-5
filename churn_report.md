# Customer Churn Prediction – Final Report

## 1. Problem
The objective is to predict whether a telecom customer is likely to leave the company. This helps the business identify customers at risk and take retention actions.

## 2. Data
The Telco Customer Churn dataset was used. It contains customer information, services, contract details, tenure, monthly charges and churn status.

## 3. Method
- Performed data cleaning and exploratory data analysis.
- Created additional customer features.
- Built Logistic Regression, Random Forest and XGBoost pipelines.
- Used RandomizedSearchCV to tune Logistic Regression and Random Forest.
- Selected Logistic Regression as the best model.
- Selected a classification threshold of 0.307 to target at least 75% recall.

## 4. Results
Final evaluation on the held-out test dataset:

- ROC-AUC: 0.842
- F1 Score: 0.624
- Churn Recall: 0.75
- True Negatives: 787
- False Positives: 248
- False Negatives: 92
- True Positives: 282

## 5. Limitations
- The model may produce false positive predictions.
- Customer behaviour may change over time.
- The model uses historical data and may not capture every reason for churn.
- Predictions should not be treated as certain outcomes.

## 6. Recommendations
- Contact customers identified as likely to churn.
- Offer suitable retention plans and customer support.
- Investigate customer satisfaction with internet services and contracts.
- Monitor model performance and retrain when new data becomes available.