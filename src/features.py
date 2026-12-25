
import numpy as np
import pandas as pd


def engineer_features(df):

    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, np.inf],
        labels=["0-12", "13-24", "25-48", "49+"]
    ).astype(object)

    df["SpendPerMonth"] = (
        df["TotalCharges"] /
        df["tenure"].replace(0, np.nan)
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

    df["ServiceCount"] = (
        df[service_columns] == "Yes"
    ).sum(axis=1)

    df["IsNewCustomer"] = (
        df["tenure"] <= 12
    ).astype(int)

    df["HasSupportServices"] = (
        (df["TechSupport"] == "Yes") |
        (df["OnlineSecurity"] == "Yes")
    ).astype(int)

    df = df.drop(
        columns=["customerID", "Churn"],
        errors="ignore"
    )

    return df
