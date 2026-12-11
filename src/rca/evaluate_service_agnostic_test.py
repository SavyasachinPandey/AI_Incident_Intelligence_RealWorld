
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "rca" / "service_agnostic_v1"
MODEL_DIR = ROOT / "models" / "rca" / "service_agnostic_v1"

SERVICES = [
    "checkoutservice",
    "currencyservice",
    "emailservice",
    "productcatalogservice",
    "recommendationservice",
]

META_COLUMNS = [
    "case_id",
    "target_service",
    "fault_type",
    "repetition",
    "split",
    "candidate_service",
    "is_root_cause",
]


def evaluate_dataset(name):
    print("\n" + "=" * 65)
    print("FINAL TEST EVALUATION:", name.upper())
    print("=" * 65)

    data_path = DATA_DIR / f"rca_candidates_{name}.parquet"
    model_path = MODEL_DIR / name / "model.joblib"
    feature_path = MODEL_DIR / name / "feature_columns.json"

    df = pd.read_parquet(data_path)
    df = df[df["split"] == "test"].copy().reset_index(drop=True)

    model = joblib.load(model_path)

    with open(feature_path, "r") as f:
        features = json.load(f)

    if len(features) != 49:
        raise ValueError(f"Expected 49 features, found {len(features)}")

    if len(df) != 150:
        raise ValueError(f"Expected 150 test rows, found {len(df)}")

    if df["case_id"].nunique() != 30:
        raise ValueError("Expected 30 independent test cases")

    if not (df.groupby("case_id")["is_root_cause"].sum() == 1).all():
        raise ValueError("Each test case must have exactly one positive candidate")

    if not set(features).issubset(df.columns):
        raise ValueError("Model feature columns do not match dataset")

    X_test = df[features].apply(pd.to_numeric, errors="coerce")

    # Use the already-trained model. No fitting or tuning.
    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = df[
        ["case_id", "target_service", "candidate_service", "fault_type"]
    ].copy()

    predictions["root_cause_probability"] = probabilities

    # Select one highest-probability candidate per incident.
    predictions = predictions.sort_values(
        ["case_id", "root_cause_probability", "candidate_service"],
        ascending=[True, False, True],
    )

    case_results = predictions.groupby(
        "case_id", as_index=False
    ).first()

    y_true = case_results["target_service"]
    y_pred = case_results["candidate_service"]

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=SERVICES,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=SERVICES,
        target_names=SERVICES,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=SERVICES,
    )

    print("Independent test cases:", len(case_results))
    print("Candidate rows:", len(df))
    print("Accuracy:", round(accuracy, 4))
    print("Macro-F1:", round(macro_f1, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=SERVICES,
            target_names=SERVICES,
            zero_division=0,
        )
    )

    print("Confusion Matrix (actual rows, predicted columns):")
    print(pd.DataFrame(
        matrix,
        index=SERVICES,
        columns=SERVICES,
    ))

    output_dir = MODEL_DIR / name
    output_dir.mkdir(parents=True, exist_ok=True)

    case_results.to_csv(
        output_dir / "test_case_predictions.csv",
        index=False,
    )

    report_data = {
        "dataset": name,
        "evaluation": "final_test",
        "model": "LogisticRegression",
        "independent_test_cases": int(len(case_results)),
        "candidate_rows": int(len(df)),
        "feature_count": len(features),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": SERVICES,
        "test_used_for_model_selection": False,
        "model_retrained": False,
    }

    with open(output_dir / "final_test_report.json", "w") as f:
        json.dump(report_data, f, indent=2)

    print("\nSaved:")
    print(output_dir / "test_case_predictions.csv")
    print(output_dir / "final_test_report.json")


def main():
    evaluate_dataset("early")
    evaluate_dataset("full")

    print("\nFINAL TEST EVALUATION COMPLETE.")
    print("No model retraining or hyperparameter tuning was performed.")


if __name__ == "__main__":
    main()
