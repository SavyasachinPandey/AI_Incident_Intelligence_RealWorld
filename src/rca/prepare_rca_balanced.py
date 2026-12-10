from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import hstack, save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

INPUT_FILE = Path(
    "data/processed/rca/multimodal_rca_windows_clean.parquet"
)

OUTPUT_DIR = Path("data/processed/rca_balanced")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "validation", "test"]

METADATA_COLUMNS = [
    "case_id",
    "target_service",
    "fault_type",
    "repetition",
    "inject_time",
    "window_start",
]

TEXT_COLUMN = "log_text"

MAX_MISSING_RATE = 0.50

TFIDF_CONFIG = {
    "max_features": 5000,
    "ngram_range": (1, 2),
    "min_df": 2,
    "sublinear_tf": True,
    "dtype": np.float32,
}


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("Loading original RCA dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_parquet(INPUT_FILE)

    required_columns = (
        METADATA_COLUMNS
        + [TEXT_COLUMN]
    )

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Required columns missing: {missing}"
        )

    if df[METADATA_COLUMNS].isnull().any().any():
        raise ValueError(
            "Null values found in required metadata."
        )

    print("Dataset shape:", df.shape)

    return df


# ============================================================
# CASE-LEVEL SPLIT
# ============================================================

def create_balanced_split(df):

    print("\nCreating randomized case-level split...")

    case_info = (
        df[[
            "case_id",
            "target_service",
            "fault_type",
            "repetition",
        ]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # Every case must have exactly one metadata combination.
    if case_info["case_id"].duplicated().any():
        raise ValueError(
            "A case_id has inconsistent metadata."
        )

    # Each service-fault combination must have 3 repetitions.
    combination_counts = (
        case_info.groupby(
            ["target_service", "fault_type"]
        )
        .size()
    )

    if not (combination_counts == 3).all():
        raise ValueError(
            "Expected exactly 3 cases per service-fault combination."
        )

    if len(case_info) != 90:
        raise ValueError(
            f"Expected 90 cases, found {len(case_info)}."
        )

    # Randomize repetitions independently within each combination.
    rng = np.random.default_rng(RANDOM_STATE)

    case_info["split"] = ""

    for _, indices in case_info.groupby(
        ["target_service", "fault_type"],
        sort=True
    ).groups.items():

        indices = list(indices)

        rng.shuffle(indices)

        case_info.loc[indices, "split"] = SPLITS

    # Every combination must appear once in every split.
    split_check = (
        case_info.groupby(
            ["target_service", "fault_type", "split"]
        )
        .size()
    )

    if len(split_check) != 90 or not (split_check == 1).all():
        raise ValueError(
            "Balanced split verification failed."
        )

    # Attach split to every window.
    df = df.merge(
        case_info[["case_id", "split"]],
        on="case_id",
        how="left",
        validate="many_to_one",
    )

    if df["split"].isnull().any():
        raise ValueError(
            "Some windows were not assigned to a split."
        )

    print("\nCASE DISTRIBUTION")

    for split in SPLITS:

        subset = case_info[
            case_info["split"] == split
        ]

        repetitions = (
            subset["repetition"]
            .value_counts()
            .sort_index()
            .to_dict()
        )

        print(
            f"{split} | Cases: {len(subset)} "
            f"| Repetitions: {repetitions}"
        )

    return df, case_info


# ============================================================
# FEATURE SELECTION
# ============================================================

def select_numeric_features(df):

    excluded = set(METADATA_COLUMNS + [
        TEXT_COLUMN,
        "split",
    ])

    numeric_columns = [
        col for col in df.columns
        if (
            col.startswith("log_")
            or col.startswith("metric_")
            or col.startswith("trace_")
        )
        and col not in excluded
    ]

    if not numeric_columns:
        raise ValueError(
            "No numeric log/metric/trace features found."
        )

    # Convert invalid values to NaN.
    df[numeric_columns] = (
        df[numeric_columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )

    return df, numeric_columns


# ============================================================
# PREPARE NUMERIC FEATURES
# ============================================================

def prepare_numeric_features(df, numeric_columns):

    print("\nNUMERIC FEATURES")

    train_df = df[df["split"] == "train"]

    # Missingness filtering is fitted on TRAIN only.
    missing_rates = train_df[
        numeric_columns
    ].isnull().mean()

    retained_columns = missing_rates[
        missing_rates <= MAX_MISSING_RATE
    ].index.tolist()

    dropped_columns = [
        col for col in numeric_columns
        if col not in retained_columns
    ]

    if not retained_columns:
        raise ValueError(
            "No numeric features retained after filtering."
        )

    print("Before:", len(numeric_columns))
    print("Retained:", len(retained_columns))
    print("Dropped:", len(dropped_columns))

    # Fit imputer on TRAIN only.
    imputer = SimpleImputer(
        strategy="median"
    )

    train_numeric = imputer.fit_transform(
        train_df[retained_columns]
    )

    # Fit scaler on TRAIN only.
    scaler = StandardScaler()

    train_numeric = scaler.fit_transform(
        train_numeric
    ).astype(np.float32)

    numeric_matrices = {
        "train": train_numeric
    }

    for split in ["validation", "test"]:

        split_df = df[df["split"] == split]

        transformed = imputer.transform(
            split_df[retained_columns]
        )

        transformed = scaler.transform(
            transformed
        ).astype(np.float32)

        numeric_matrices[split] = transformed

    joblib.dump(
        imputer,
        OUTPUT_DIR / "numeric_imputer.joblib"
    )

    joblib.dump(
        scaler,
        OUTPUT_DIR / "numeric_scaler.joblib"
    )

    with open(
        OUTPUT_DIR / "numeric_feature_columns.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            {
                "retained": retained_columns,
                "dropped": dropped_columns,
            },
            f,
            indent=2,
        )

    return numeric_matrices, retained_columns, dropped_columns


# ============================================================
# PREPARE TEXT FEATURES
# ============================================================

def prepare_text_features(df):

    print("\nPreparing log text features...")

    train_text = (
        df.loc[df["split"] == "train", TEXT_COLUMN]
        .fillna("")
        .astype(str)
    )

    vectorizer = TfidfVectorizer(
        **TFIDF_CONFIG
    )

    # Fit vocabulary on TRAIN only.
    train_text_matrix = vectorizer.fit_transform(
        train_text
    )

    text_matrices = {
        "train": train_text_matrix
    }

    for split in ["validation", "test"]:

        split_text = (
            df.loc[df["split"] == split, TEXT_COLUMN]
            .fillna("")
            .astype(str)
        )

        text_matrices[split] = (
            vectorizer.transform(split_text)
        )

    joblib.dump(
        vectorizer,
        OUTPUT_DIR / "tfidf_vectorizer.joblib"
    )

    print(
        "TF-IDF vocabulary:",
        len(vectorizer.vocabulary_)
    )

    return text_matrices


# ============================================================
# SAVE SPLIT MATRICES AND METADATA
# ============================================================

def save_outputs(
    df,
    numeric_matrices,
    text_matrices,
    retained_columns,
    dropped_columns,
    case_info,
):

    print("\nSaving prepared RCA datasets...")

    report = {
        "random_state": RANDOM_STATE,
        "split_strategy": (
            "Randomized independently within each "
            "target_service-fault_type combination; "
            "one case per combination per split."
        ),
        "one_case_per_combination_per_split": True,
        "numeric_features_before": (
            len(retained_columns) + len(dropped_columns)
        ),
        "numeric_features_retained": len(retained_columns),
        "numeric_features_dropped": len(dropped_columns),
        "tfidf_vocabulary_size": None,
        "splits": {},
    }

    for split in SPLITS:

        split_df = (
            df[df["split"] == split]
            .sort_values(["case_id", "window_start"])
            .reset_index(drop=True)
        )

        numeric_matrix = numeric_matrices[split]
        text_matrix = text_matrices[split]

        if numeric_matrix.shape[0] != len(split_df):
            raise ValueError(
                f"{split}: numeric row mismatch."
            )

        if text_matrix.shape[0] != len(split_df):
            raise ValueError(
                f"{split}: text row mismatch."
            )

        # Combine numeric and TF-IDF features.
        combined_matrix = hstack(
            [
                text_matrix,
                # Convert dense numeric data to sparse.
                __import__("scipy").sparse.csr_matrix(
                    numeric_matrix
                ),
            ],
            format="csr",
        ).astype(np.float32)

        save_npz(
            OUTPUT_DIR / f"X_{split}.npz",
            combined_matrix,
        )

        metadata_columns = [
            "case_id",
            "target_service",
            "fault_type",
            "repetition",
            "window_start",
        ]

        split_metadata = split_df[
            metadata_columns
        ].copy()

        split_metadata.to_parquet(
            OUTPUT_DIR / f"{split}_metadata.parquet",
            index=False,
        )

        case_count = split_df["case_id"].nunique()

        report["splits"][split] = {
            "windows": int(len(split_df)),
            "cases": int(case_count),
            "repetitions": {
                str(k): int(v)
                for k, v in (
                    case_info[
                        case_info["split"] == split
                    ]["repetition"]
                    .value_counts()
                    .sort_index()
                    .items()
                )
            },
            "numeric_features": int(len(retained_columns)),
            "text_features": int(text_matrix.shape[1]),
            "total_features": int(combined_matrix.shape[1]),
        }

        print(
            f"{split.upper()} | "
            f"Windows: {len(split_df)} | "
            f"Cases: {case_count} | "
            f"Features: {combined_matrix.shape[1]}"
        )

    report["tfidf_vocabulary_size"] = int(
        text_matrices["train"].shape[1]
    )

    report["case_overlap"] = {
        "train_validation": 0,
        "train_test": 0,
        "validation_test": 0,
    }

    with open(
        OUTPUT_DIR / "preparation_report.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
        )

    print("\nBALANCED RCA PREPARATION COMPLETE")
    print("Output:", OUTPUT_DIR.resolve())
    print(
        "Report:",
        (OUTPUT_DIR / "preparation_report.json").resolve()
    )


# ============================================================
# MAIN
# ============================================================

def main():

    df = load_data()

    df, case_info = create_balanced_split(df)

    df, numeric_columns = select_numeric_features(df)

    numeric_matrices, retained, dropped = (
        prepare_numeric_features(
            df,
            numeric_columns,
        )
    )

    text_matrices = prepare_text_features(df)

    save_outputs(
        df,
        numeric_matrices,
        text_matrices,
        retained,
        dropped,
        case_info,
    )


if __name__ == "__main__":
    main()