
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data/processed/rca_balanced")

MODEL_DIR = Path("outputs/models/rca_balanced")
REPORT_DIR = Path("outputs/reports/rca_balanced")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "validation", "test"]

RANDOM_STATE = 42

MODEL_CONFIG = {
    "C": 1.0,
    "max_iter": 4000,
    "class_weight": "balanced",
    "solver": "lbfgs",
    "random_state": RANDOM_STATE,
}


# ============================================================
# LOAD DATA
# ============================================================

def load_split(split):

    X = load_npz(DATA_DIR / f"X_{split}.npz")

    metadata = pd.read_parquet(
        DATA_DIR / f"{split}_metadata.parquet"
    )

    if X.shape[0] != len(metadata):
        raise ValueError(
            f"{split}: feature and metadata row mismatch."
        )

    required = [
        "case_id",
        "target_service",
        "fault_type",
    ]

    if metadata[required].isnull().any().any():
        raise ValueError(
            f"{split}: null case IDs or target labels."
        )

    if X.shape[1] != 5284:
        raise ValueError(
            f"{split}: unexpected feature count {X.shape[1]}."
        )

    return X, metadata


def load_all_data():

    print("Loading balanced RCA data...")

    data = {}

    for split in SPLITS:

        X, metadata = load_split(split)

        data[split] = {
            "X": X,
            "metadata": metadata,
        }

        print(
            f"{split.upper()} | "
            f"Windows: {X.shape[0]} | "
            f"Features: {X.shape[1]} | "
            f"Cases: {metadata['case_id'].nunique()}"
        )

    # Verify case-level split integrity.
    case_sets = {
        split: set(
            data[split]["metadata"]["case_id"]
        )
        for split in SPLITS
    }

    for i, first in enumerate(SPLITS):

        for second in SPLITS[i + 1:]:

            overlap = case_sets[first] & case_sets[second]

            if overlap:
                raise ValueError(
                    f"Case leakage: {first}/{second}: {overlap}"
                )

    print("\nCase-level split integrity: PASS")

    return data


# ============================================================
# CASE-LEVEL PROBABILITY AGGREGATION
# ============================================================

def aggregate_case_predictions(
    metadata,
    probabilities,
    encoder,
    target,
):

    probability_columns = [
        f"prob_{label}"
        for label in encoder.classes_
    ]

    frame = metadata[
        ["case_id", target]
    ].reset_index(drop=True).copy()

    probability_df = pd.DataFrame(
        probabilities,
        columns=probability_columns,
    )

    frame = pd.concat(
        [frame, probability_df],
        axis=1,
    )

    case_rows = []

    for case_id, group in frame.groupby(
        "case_id",
        sort=False,
    ):

        true_labels = group[target].unique()

        if len(true_labels) != 1:
            raise ValueError(
                f"Inconsistent labels in case {case_id}"
            )

        # Average window probabilities to obtain case probability.
        mean_probabilities = (
            group[probability_columns]
            .mean()
            .to_numpy()
        )

        predicted_index = int(
            np.argmax(mean_probabilities)
        )

        predicted_label = encoder.inverse_transform(
            [predicted_index]
        )[0]

        row = {
            "case_id": case_id,
            "actual": true_labels[0],
            "predicted": predicted_label,
        }

        for index, column in enumerate(probability_columns):

            row[column] = float(
                mean_probabilities[index]
            )

        case_rows.append(row)

    return pd.DataFrame(case_rows)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    labels,
):

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision_weighted": float(
            precision_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),

        "recall_weighted": float(
            recall_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),

        "f1_weighted": float(
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=labels,
        ).tolist(),

        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
    }


# ============================================================
# TRAIN, SAVE, RELOAD AND EVALUATE ONE TARGET
# ============================================================

def train_target(data, target):

    print("\n" + "=" * 60)
    print("TARGET:", target)
    print("=" * 60)

    # Fit encoder using training labels only.
    encoder = LabelEncoder()

    y_train = encoder.fit_transform(
        data["train"]["metadata"][target]
    )

    # Validation and test classes must exist in training.
    y_validation = encoder.transform(
        data["validation"]["metadata"][target]
    )

    y_test = encoder.transform(
        data["test"]["metadata"][target]
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model = LogisticRegression(
        **MODEL_CONFIG
    )

    print("\nTraining Logistic Regression...")

    model.fit(
        data["train"]["X"],
        y_train,
    )

    print("Training complete.")

    # --------------------------------------------------------
    # SAVE MODEL AND ENCODER
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR / f"{target}_logistic_regression.joblib"
    )

    encoder_path = (
        MODEL_DIR / f"{target}_label_encoder.joblib"
    )

    joblib.dump(
        model,
        model_path,
    )

    joblib.dump(
        encoder,
        encoder_path,
    )

    print("\nSaved model:", model_path)
    print("Saved encoder:", encoder_path)

    # --------------------------------------------------------
    # RELOAD SAVED MODEL AND ENCODER
    # --------------------------------------------------------

    print("\nReloading saved model from disk...")

    loaded_model = joblib.load(model_path)

    loaded_encoder = joblib.load(encoder_path)

    if not hasattr(loaded_model, "predict_proba"):
        raise RuntimeError(
            "Loaded model does not support predict_proba."
        )

    if not np.array_equal(
        loaded_model.classes_,
        np.arange(len(loaded_encoder.classes_)),
    ):
        raise RuntimeError(
            "Model and label encoder classes mismatch."
        )

    if not np.array_equal(
        encoder.classes_,
        loaded_encoder.classes_,
    ):
        raise RuntimeError(
            "Reloaded encoder classes do not match training encoder."
        )

    print("Model reload: PASS")
    print("Encoder reload: PASS")

    # Use ONLY the reloaded objects from this point onward.
    model = loaded_model
    encoder = loaded_encoder

    # --------------------------------------------------------
    # EVALUATION USING RELOADED MODEL
    # --------------------------------------------------------

    report = {
        "target": target,
        "model": "Balanced Logistic Regression",
        "config": MODEL_CONFIG,
        "classes": encoder.classes_.tolist(),
        "primary_metric": "case_level_weighted_f1",
        "evaluation_source": "Reloaded saved model",
        "model_reload": "PASS",
        "encoder_reload": "PASS",
        "splits": {},
    }

    for split, y_true in [
        ("train", y_train),
        ("validation", y_validation),
        ("test", y_test),
    ]:

        X = data[split]["X"]

        metadata = data[split]["metadata"]

        # Window-level prediction from reloaded model.
        probabilities = model.predict_proba(X)

        y_pred = np.argmax(
            probabilities,
            axis=1,
        )

        window_metrics = calculate_metrics(
            y_true,
            y_pred,
            labels=np.arange(len(encoder.classes_)),
        )

        # Case-level probability aggregation.
        case_predictions = aggregate_case_predictions(
            metadata,
            probabilities,
            encoder,
            target,
        )

        y_case_true = encoder.transform(
            case_predictions["actual"]
        )

        y_case_pred = encoder.transform(
            case_predictions["predicted"]
        )

        case_metrics = calculate_metrics(
            y_case_true,
            y_case_pred,
            labels=np.arange(len(encoder.classes_)),
        )

        report["splits"][split] = {
            "windows": int(len(metadata)),
            "cases": int(metadata["case_id"].nunique()),
            "window_level": window_metrics,
            "case_level": case_metrics,
        }

        # Save case-level predictions.
        case_predictions.to_csv(
            REPORT_DIR / f"{target}_{split}_case_predictions.csv",
            index=False,
        )

        print(f"\n{split.upper()} RESULTS")

        print(
            "Window F1:",
            round(window_metrics["f1_weighted"], 4),
        )

        print(
            "Case F1:",
            round(case_metrics["f1_weighted"], 4),
        )

        print(
            "Case Accuracy:",
            round(case_metrics["accuracy"], 4),
        )

    # --------------------------------------------------------
    # SAVE EVALUATION REPORT
    # --------------------------------------------------------

    report_path = (
        REPORT_DIR / f"{target}_evaluation.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
        )

    print("\nEvaluation report:", report_path)
    print("Reloaded model evaluation complete:", target)

    return report


# ============================================================
# MAIN
# ============================================================

def main():

    data = load_all_data()

    service_report = train_target(
        data,
        "target_service",
    )

    fault_report = train_target(
        data,
        "fault_type",
    )

    final_report = {
        "experiment": "Balanced RCA Logistic Regression",
        "split_strategy": (
            "Randomized within each service-fault combination"
        ),
        "primary_metric": "case_level_weighted_f1",
        "evaluation_source": "Reloaded saved models",
        "service_prediction": service_report,
        "fault_prediction": fault_report,
    }

    final_report_path = (
        REPORT_DIR / "balanced_rca_final_report.json"
    )

    with open(
        final_report_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            final_report,
            f,
            indent=2,
        )

    print("\n" + "=" * 60)
    print("BALANCED RCA TRAINING AND RELOAD TEST COMPLETE")
    print("=" * 60)

    print("Both saved models reloaded and evaluated successfully.")

    print("Models:", MODEL_DIR.resolve())
    print("Reports:", REPORT_DIR.resolve())

    print("\nFINAL STATUS: PASS")


if __name__ == "__main__":
    main()
