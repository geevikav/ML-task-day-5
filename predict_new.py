import pandas as pd
import numpy as np
import joblib

def create_features(data):
    data = data.copy()

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"],
        errors="coerce"
    )

    data["tenure_group"] = pd.cut(
        data["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"]
    )

    data["spend_per_month"] = (
        data["TotalCharges"] / data["tenure"].replace(0, np.nan)
    )

    data["spend_per_month"] = data["spend_per_month"].fillna(
        data["MonthlyCharges"]
    )

    service_columns = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    data["total_services"] = (
        (data[service_columns] == "Yes").sum(axis=1)
        + (data["InternetService"] != "No").astype(int)
    )

    data["is_long_term"] = data["Contract"].isin(
        ["One year", "Two year"]
    ).map({True: "Yes", False: "No"})

    return data


model = joblib.load("churn_model.pkl")

new_customers = pd.read_csv("new_customers.csv")

new_customers_fe = create_features(new_customers)

probabilities = model.predict_proba(new_customers_fe)[:, 1]

predictions = (probabilities >= 0.307).astype(int)

results = new_customers.copy()

results["churn_probability"] = probabilities
results["churn_prediction"] = predictions

results["churn_prediction"] = results["churn_prediction"].map({
    0: "No",
    1: "Yes"
})

results.to_csv("predictions.csv", index=False)

print("Predictions saved successfully!")
print(results[["churn_probability", "churn_prediction"]])