
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer


ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = ROOT / "data" / "processed" / "logrobust" / "logrobust_sequences.parquet"
OUTPUT_DIR = ROOT / "data" / "processed" / "logrobust"

MODEL_FILE = OUTPUT_DIR / "tfidf_vectorizer.joblib"
REPORT_FILE = OUTPUT_DIR / "vectorization_report.json"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading sequence dataset...")
    df = pd.read_parquet(INPUT_FILE)

    required = {"case_id", "split", "window_label", "text"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df["text"].isna().any() or df["text"].str.strip().eq("").any():
        raise ValueError("Null or empty text found.")

    # Preserve dataset order and create stable row indices.
    df = df.reset_index(drop=True)

    train_mask = df["split"].eq("train")
    validation_mask = df["split"].eq("validation")
    test_mask = df["split"].eq("test")

    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise ValueError("One or more splits are empty.")

    print("Training windows:", int(train_mask.sum()))
    print("Validation windows:", int(validation_mask.sum()))
    print("Test windows:", int(test_mask.sum()))

    # Fit vocabulary ONLY on training text.
    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        sublinear_tf=True,
        strip_accents="unicode",
        dtype=np.float32,
    )

    print("\nFitting TF-IDF on training data...")
    X_train = vectorizer.fit_transform(df.loc[train_mask, "text"])

    print("Transforming validation data...")
    X_validation = vectorizer.transform(
        df.loc[validation_mask, "text"]
    )

    print("Transforming test data...")
    X_test = vectorizer.transform(
        df.loc[test_mask, "text"]
    )

    if X_train.shape[1] == 0:
        raise ValueError("TF-IDF produced zero features.")

    # Save independent matrices.
    save_npz(OUTPUT_DIR / "X_train.npz", X_train)
    save_npz(OUTPUT_DIR / "X_validation.npz", X_validation)
    save_npz(OUTPUT_DIR / "X_test.npz", X_test)

    # Save labels and metadata with matching row order.
    for split, mask in [
        ("train", train_mask),
        ("validation", validation_mask),
        ("test", test_mask),
    ]:
        subset = df.loc[
            mask,
            [
                "case_id",
                "target_service",
                "fault_type",
                "repetition",
                "window_start",
                "window_label",
            ],
        ].copy()

        subset = subset.reset_index(drop=True)
        subset.to_parquet(
            OUTPUT_DIR / f"{split}_metadata.parquet",
            index=False,
        )

    joblib.dump(vectorizer, MODEL_FILE)

    matrices = {
        "train": X_train,
        "validation": X_validation,
        "test": X_test,
    }

    report = {
        "method": "TF-IDF",
        "fit_split": "train_only",
        "max_features": 20000,
        "ngram_range": [1, 2],
        "min_df": 2,
        "max_df": 0.98,
        "splits": {},
    }

    for split, matrix in matrices.items():
        report["splits"][split] = {
            "windows": int(matrix.shape[0]),
            "features": int(matrix.shape[1]),
            "nonzero_values": int(matrix.nnz),
            "density": float(matrix.nnz / (matrix.shape[0] * matrix.shape[1])),
        }

    report["vocabulary_size"] = len(vectorizer.vocabulary_)
    report["vectorizer_file"] = str(MODEL_FILE.relative_to(ROOT))

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\nVECTORIZATION COMPLETE")
    print("-----------------------")

    for split, values in report["splits"].items():
        print(
            f"{split.upper()}: "
            f"shape={matrices[split].shape}, "
            f"nonzero={values['nonzero_values']}"
        )

    print("\nVocabulary size:", report["vocabulary_size"])
    print("Vectorizer:", MODEL_FILE)
    print("Report:", REPORT_FILE)
    print("\nPASS: Vocabulary fitted only on training data.")


if __name__ == "__main__":
    main()
