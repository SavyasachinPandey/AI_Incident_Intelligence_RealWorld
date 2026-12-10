
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "rcaeval_re2ob"
MANIFEST = ROOT / "data" / "processed" / "case_manifest.csv"
OUTPUT = ROOT / "data" / "processed" / "log_ml"

WINDOW_SECONDS = 30

def main():
    manifest = pd.read_csv(MANIFEST)
    records = []

    print("LOG ML DATASET PREPARATION")
    print("=" * 60)

    for _, case in manifest.iterrows():
        case_id = case["case_id"]
        path = RAW / case_id / "logs.parquet"

        if not path.exists():
            print(f"Missing: {case_id}")
            continue

        logs = pd.read_parquet(path)
        logs["timestamp"] = pd.to_numeric(
            logs["timestamp"], errors="coerce"
        )
        logs = logs.dropna(subset=["timestamp", "message"])
        logs["timestamp"] = logs["timestamp"].astype("int64")
        logs["message"] = logs["message"].astype(str)
        logs["container_name"] = logs["container_name"].fillna("unknown")

        inject_time = int(case["inject_time"])
        logs["window_start"] = (
            inject_time
            + np.floor(
                (logs["timestamp"] - inject_time) / WINDOW_SECONDS
            ) * WINDOW_SECONDS
        ).astype("int64")

        grouped = logs.groupby("window_start", sort=True)

        for window_start, group in grouped:
            label = int(window_start >= inject_time)

            messages = group["message"].tolist()
            records.append({
                "case_id": case_id,
                "target_service": case["target_service"],
                "fault_type": case["fault_type"],
                "repetition": int(case["repetition"]),
                "window_start": int(window_start),
                "window_label": label,
                "log_count": len(group),
                "unique_messages": group["message"].nunique(),
                "unique_containers": group["container_name"].nunique(),
                "container_counts": group["container_name"].value_counts().to_dict(),
                "text": " ".join(messages)
            })

        print(f"Processed: {case_id}")

    result = pd.DataFrame(records)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    result.to_parquet(OUTPUT / "log_windows.parquet", index=False)
    result.drop(columns=["container_counts"]).to_csv(
        OUTPUT / "log_windows.csv", index=False
    )

    print("\nDATASET SUMMARY")
    print("-" * 60)
    print("Total windows:", len(result))
    print("Cases:", result["case_id"].nunique())
    print("\nLabels:")
    print(result["window_label"].value_counts().sort_index())
    print("\nSplit counts:")
    print(result["repetition"].value_counts().sort_index())
    print("\nSaved to:", OUTPUT)

if __name__ == "__main__":
    main()
