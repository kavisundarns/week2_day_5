
import argparse
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from features import engineer_features


BASE = Path(__file__).resolve().parent.parent


def predict(input_file, output_file):

    bundle = joblib.load(
        BASE / "models" / "final_churn_model.joblib"
    )

    model = bundle["model"]
    threshold = bundle["threshold"]
    features = bundle["features"]

    df = pd.read_csv(input_file)

    X = engineer_features(df)[features]

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    result = pd.DataFrame({
        "CustomerID": df["customerID"],
        "Churn Probability": probabilities,
        "Predicted Churn": np.where(
            predictions == 1, "Yes", "No"
        ),
        "Retention Priority": np.where(
            predictions == 1, "High", "Normal"
        )
    })

    output_file = Path(output_file)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(output_file, index=False)

    print(result.to_string(index=False))
    print("Predictions saved:", output_file)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default=str(BASE / "data" / "new_customers.csv")
    )

    parser.add_argument(
        "--output",
        default=str(
            BASE / "second_half" / "reports" /
            "task4" / "predictions.csv"
        )
    )

    args = parser.parse_args()

    predict(args.input, args.output)
