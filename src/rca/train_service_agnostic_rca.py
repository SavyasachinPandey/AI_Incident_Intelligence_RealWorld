
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "rca" / "service_agnostic_v1"
OUTPUT_DIR = ROOT / "models" / "rca" / "service_agnostic_v1"

DATASETS = ["early", "full"]

META_COLUMNS = [
    "case_id",
    "target_service",
    "fault_type",
    "repetition",
    "split",
    "candidate_service",
    "is_root_cause",
]

EXCLUDED_FEATURES = [
    "diskio_mean_mean",
    "diskio_mean_max_abs",
    "diskio_delta_mean",
    "diskio_delta_max_abs",
]

C_VALUES = [1.0, 0.1, 0.01, 0.001]

SEED = 42


def load_dataset(name):
    path = DATA_DIR / f"rca_candidates_{name}.parquet"
    df = pd.read_parquet(path)

    features = [
        c for c in df.columns
        if c not in META_COLUMNS and c not in EXCLUDED_FEATURES
    ]

    X = df[features].apply(pd.to_numeric, errors="coerce")

    if X.shape[1] != 49:
        raise ValueError(
            f"Expected 49 features after exclusions, got {X.shape[1]}"
        )

    return df, X, features


def case_sample_weights(df):
    counts = df.groupby("case_id")["case_id"].transform("count")
    return 1.0 / counts.to_numpy()


def build_model(C):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=C,
            max_iter=3000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=SEED,
        )),
    ])


def case_level_predictions(df, probabilities):
    result = df[
        ["case_id", "target_service", "candidate_service"]
    ].copy()

    result["probability"] = probabilities

    rows = []

    for case_id, group in result.groupby("case_id"):
        group = group.sort_values(
            "probability", ascending=False
        )

        rows.append({
            "case_id": case_id,
            "actual": group["target_service"].iloc[0],
            "predicted": group["candidate_service"].iloc[0],
            "top_candidate_probability": group["probability"].iloc[0],
        })

    return pd.DataFrame(rows)


def evaluate(model, df, X):
    probabilities = model.predict_proba(X)[:, 1]

    cases = case_level_predictions(df, probabilities)

    accuracy = accuracy_score(
        cases["actual"], cases["predicted"]
    )

    macro_f1 = f1_score(
        cases["actual"],
        cases["predicted"],
        average="macro",
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "cases": cases,
    }


def train_one_dataset(name):
    print("\n" + "=" * 65)
    print("DATASET:", name.upper())
    print("=" * 65)

    df, X, features = load_dataset(name)

    train_mask = df["split"] == "train"
    val_mask = df["split"] == "validation"

    train_df = df.loc[train_mask].reset_index(drop=True)
    val_df = df.loc[val_mask].reset_index(drop=True)

    X_train = X.loc[train_mask].reset_index(drop=True)
    X_val = X.loc[val_mask].reset_index(drop=True)

    if train_df["case_id"].nunique() != 30:
        raise ValueError("Training split must contain 30 cases.")

    if val_df["case_id"].nunique() != 30:
        raise ValueError("Validation split must contain 30 cases.")

    if not (train_df.groupby("case_id")["is_root_cause"].sum() == 1).all():
        raise ValueError("Training cases must have exactly one positive.")

    if not (val_df.groupby("case_id")["is_root_cause"].sum() == 1).all():
        raise ValueError("Validation cases must have exactly one positive.")

    weights = case_sample_weights(train_df)

    print("Training cases:", train_df["case_id"].nunique())
    print("Validation cases:", val_df["case_id"].nunique())
    print("Training rows:", len(train_df))
    print("Validation rows:", len(val_df))
    print("Features:", len(features))
    print("Excluded Disk I/O features:", len(EXCLUDED_FEATURES))

    selection_results = []
    best_C = None
    best_f1 = -1.0

    for C in C_VALUES:
        model = build_model(C)

        model.fit(
            X_train,
            train_df["is_root_cause"].astype(int),
            classifier__sample_weight=weights,
        )

        result = evaluate(model, val_df, X_val)

        selection_results.append({
            "C": C,
            "validation_accuracy": result["accuracy"],
            "validation_macro_f1": result["macro_f1"],
        })

        print(
            f"C={C:<7} "
            f"Validation Accuracy={result['accuracy']:.4f} "
            f"Macro-F1={result['macro_f1']:.4f}"
        )

        if result["macro_f1"] > best_f1:
            best_f1 = result["macro_f1"]
            best_C = C

    print("\nSelected C:", best_C)
    print("Best validation Macro-F1:", round(best_f1, 4))

    # Refit selected model on training cases only.
    final_model = build_model(best_C)

    final_model.fit(
        X_train,
        train_df["is_root_cause"].astype(int),
        classifier__sample_weight=weights,
    )

    final_val = evaluate(final_model, val_df, X_val)

    output_dir = OUTPUT_DIR / name
    output_dir.mkdir(parents=True, exist_ok=True)

    import joblib

    joblib.dump(final_model, output_dir / "model.joblib")

    with open(output_dir / "feature_columns.json", "w") as f:
        json.dump(features, f, indent=2)

    val_predictions = final_val["cases"]
    val_predictions.to_csv(
        output_dir / "validation_case_predictions.csv",
        index=False,
    )

    report = {
        "dataset": name,
        "model": "LogisticRegression",
        "selection_metric": "validation_case_macro_f1",
        "selected_C": best_C,
        "validation_accuracy": final_val["accuracy"],
        "validation_macro_f1": final_val["macro_f1"],
        "training_cases": int(train_df["case_id"].nunique()),
        "validation_cases": int(val_df["case_id"].nunique()),
        "training_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "feature_count": len(features),
        "excluded_features": EXCLUDED_FEATURES,
        "regularization_candidates": selection_results,
        "validation_classification_report": classification_report(
            val_predictions["actual"],
            val_predictions["predicted"],
            output_dict=True,
            zero_division=0,
        ),
        "validation_confusion_matrix": confusion_matrix(
            val_predictions["actual"],
            val_predictions["predicted"],
        ).tolist(),
        "test_evaluated": False,
    }

    with open(output_dir / "training_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\nSaved model:", output_dir / "model.joblib")
    print("Validation Accuracy:", round(final_val["accuracy"], 4))
    print("Validation Macro-F1:", round(final_val["macro_f1"], 4))
    print("Test set NOT evaluated.")


def main():
    for name in DATASETS:
        train_one_dataset(name)

    print("\nSERVICE-AGNOSTIC RCA TRAINING COMPLETE.")


if __name__ == "__main__":
    main()
