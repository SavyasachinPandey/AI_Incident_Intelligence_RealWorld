
from pathlib import Path
import json

import pandas as pd


# Project paths
ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = ROOT / "data" / "processed" / "log_ml" / "log_windows.parquet"
OUTPUT_DIR = ROOT / "data" / "processed" / "logrobust"

OUTPUT_FILE = OUTPUT_DIR / "logrobust_sequences.parquet"
REPORT_FILE = OUTPUT_DIR / "split_report.json"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading existing log windows...")
    df = pd.read_parquet(INPUT_FILE)

    required_columns = {
        "case_id",
        "target_service",
        "fault_type",
        "repetition",
        "window_start",
        "window_label",
        "log_count",
        "unique_messages",
        "unique_containers",
        "container_counts",
        "text",
    }

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df[list(required_columns)].isna().any().any():
        raise ValueError("Null values found in required columns.")

    if df["text"].str.strip().eq("").any():
        raise ValueError("Empty text windows found.")

    # Assign splits by repetition
    split_map = {
        3: "train",
        2: "validation",
        1: "test",
    }

    df["split"] = df["repetition"].map(split_map)

    if df["split"].isna().any():
        raise ValueError("Unexpected repetition value found.")

    # Preserve natural sequence lengths; do not create fake windows.
    df = df.sort_values(
        ["case_id", "window_start"]
    ).reset_index(drop=True)

    # Verify no duplicate windows
    if df.duplicated(["case_id", "window_start"]).any():
        raise ValueError("Duplicate case-window records found.")

    # Verify each case belongs to exactly one split
    split_counts = df.groupby("case_id")["split"].nunique()

    if not split_counts.eq(1).all():
        raise ValueError("A case appears in multiple splits.")

    # Save independent sequence dataset
    df.to_parquet(OUTPUT_FILE, index=False)

    # Build split report
    case_info = (
        df.groupby(["split", "case_id"], as_index=False)
        .agg(
            target_service=("target_service", "first"),
            fault_type=("fault_type", "first"),
            repetition=("repetition", "first"),
            total_windows=("window_start", "count"),
            normal_windows=("window_label", lambda x: int((x == 0).sum())),
            anomalous_windows=("window_label", lambda x: int((x == 1).sum())),
        )
    )

    report = {
        "dataset": "LogRobust-inspired text sequence experiment",
        "input_file": str(INPUT_FILE.relative_to(ROOT)),
        "output_file": str(OUTPUT_FILE.relative_to(ROOT)),
        "split_strategy": {
            "train": "repetition 3",
            "validation": "repetition 2",
            "test": "repetition 1",
        },
        "total_cases": int(df["case_id"].nunique()),
        "total_windows": int(len(df)),
        "window_labels": {
            str(k): int(v)
            for k, v in df["window_label"].value_counts().sort_index().items()
        },
        "splits": {},
    }

    for split in ["train", "validation", "test"]:
        subset = df[df["split"] == split]
        cases = case_info[case_info["split"] == split]

        report["splits"][split] = {
            "cases": int(subset["case_id"].nunique()),
            "windows": int(len(subset)),
            "normal_windows": int((subset["window_label"] == 0).sum()),
            "anomalous_windows": int((subset["window_label"] == 1).sum()),
            "sequence_length_distribution": {
                str(k): int(v)
                for k, v in cases["total_windows"].value_counts().sort_index().items()
            },
        }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\nSEQUENCE DATASET CREATED")
    print("------------------------")
    print("Output:", OUTPUT_FILE)
    print("Report:", REPORT_FILE)
    print("Total cases:", report["total_cases"])
    print("Total windows:", report["total_windows"])

    print("\nSPLIT SUMMARY")
    for split, values in report["splits"].items():
        print(
            f"{split.upper()}: "
            f"{values['cases']} cases, "
            f"{values['windows']} windows, "
            f"{values['normal_windows']} normal, "
            f"{values['anomalous_windows']} anomalous"
        )

    print("\nPASS: Original dataset was not modified.")


if __name__ == "__main__":
    main()
