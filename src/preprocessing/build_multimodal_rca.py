
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data" / "raw" / "rcaeval_re2ob"
MANIFEST = ROOT / "data" / "processed" / "case_manifest.csv"
LOG_DATA = ROOT / "data" / "processed" / "log_ml" / "log_windows.parquet"
OUTPUT = ROOT / "data" / "processed" / "rca"
OUTPUT_FILE = OUTPUT / "multimodal_rca_windows_clean.parquet"

WINDOW_SECONDS = 30

REQUIRED_MANIFEST = {
    "case_id", "target_service", "fault_type",
    "repetition", "inject_time",
}

SERVICE_ALIASES = {
    "frontendservice": "frontend",
    "frontend-external": "frontend",
    "frontend_external": "frontend",
}


def normalize_service(value):
    value = str(value).strip().lower()
    return SERVICE_ALIASES.get(value, value)


def numeric_features(frame, prefix, excluded):
    columns = [
        c for c in frame.columns
        if c not in excluded
    ]

    result = frame[columns].apply(
        pd.to_numeric, errors="coerce"
    )

    result = result.replace(
        [np.inf, -np.inf], np.nan
    )

    result.columns = [
        f"{prefix}_{c}" for c in result.columns
    ]

    return result


def aggregate_metrics(case_id, path, inject_time):
    metrics = pd.read_parquet(path)

    if "time" not in metrics.columns:
        raise ValueError(f"{case_id}: metrics missing time")

    metrics["time"] = pd.to_numeric(
        metrics["time"], errors="coerce"
    )

    metrics = metrics.dropna(subset=["time"]).copy()

    if metrics.empty:
        raise ValueError(f"{case_id}: metrics are empty")

    metrics["window_start"] = (
        inject_time
        + np.floor(
            (metrics["time"] - inject_time) / WINDOW_SECONDS
        ) * WINDOW_SECONDS
    ).astype("int64")

    raw_features = numeric_features(
        metrics,
        "metric",
        {"time", "window_start"},
    )

    metrics = pd.concat(
        [metrics[["window_start"]], raw_features],
        axis=1,
    )

    grouped = metrics.groupby("window_start").agg(
        ["mean", "max", "std"]
    )

    grouped.columns = [
        f"{column}_{stat}"
        for column, stat in grouped.columns
    ]

    grouped = grouped.reset_index()

    return grouped


def aggregate_traces(case_id, path, inject_time):
    traces = pd.read_parquet(path)

    required = {
        "startTimeMillis", "duration",
        "serviceName", "statusCode",
    }

    missing = required - set(traces.columns)

    if missing:
        raise ValueError(
            f"{case_id}: trace columns missing: {sorted(missing)}"
        )

    traces["timestamp"] = (
        pd.to_numeric(
            traces["startTimeMillis"], errors="coerce"
        ) / 1000.0
    )

    traces["duration"] = pd.to_numeric(
        traces["duration"], errors="coerce"
    )

    traces["statusCode"] = pd.to_numeric(
        traces["statusCode"], errors="coerce"
    )

    traces = traces.dropna(
        subset=["timestamp", "duration", "serviceName"]
    ).copy()

    if traces.empty:
        raise ValueError(f"{case_id}: traces are empty")

    traces["window_start"] = (
        inject_time
        + np.floor(
            (traces["timestamp"] - inject_time) / WINDOW_SECONDS
        ) * WINDOW_SECONDS
    ).astype("int64")

    traces["serviceName"] = (
        traces["serviceName"]
        .map(normalize_service)
    )

    traces["trace_error"] = (
        traces["statusCode"].fillna(0) != 0
    ).astype(int)

    traces["trace_duration"] = traces["duration"]

    grouped = traces.groupby("window_start").agg(
        trace_count=("trace_duration", "size"),
        trace_duration_mean=("trace_duration", "mean"),
        trace_duration_max=("trace_duration", "max"),
        trace_duration_std=("trace_duration", "std"),
        trace_error_count=("trace_error", "sum"),
        trace_unique_services=("serviceName", "nunique"),
    ).reset_index()

    return grouped


def main():
    print("MULTIMODAL RCA DATASET BUILDER")
    print("=" * 60)

    manifest = pd.read_csv(MANIFEST)

    missing = REQUIRED_MANIFEST - set(manifest.columns)

    if missing:
        raise ValueError(
            f"Manifest columns missing: {sorted(missing)}"
        )

    if len(manifest) != 90:
        raise ValueError(
            f"Expected 90 cases, found {len(manifest)}"
        )

    if manifest["case_id"].duplicated().any():
        raise ValueError("Duplicate case IDs in manifest")

    logs = pd.read_parquet(LOG_DATA)

    required_log_columns = {
        "case_id", "window_start", "text",
        "log_count", "unique_messages",
        "unique_containers", "window_label",
    }

    missing = required_log_columns - set(logs.columns)

    if missing:
        raise ValueError(
            f"Log window columns missing: {sorted(missing)}"
        )

    if logs.duplicated(["case_id", "window_start"]).any():
        raise ValueError("Duplicate log case/window rows")

    records = []

    for index, case in manifest.iterrows():
        case_id = str(case["case_id"])
        case_dir = RAW / case_id

        print(
            f"[{index + 1}/{len(manifest)}] {case_id}"
        )

        for filename in [
            "logs.parquet",
            "metrics.parquet",
            "traces.parquet",
            "inject_time.txt",
        ]:
            if not (case_dir / filename).exists():
                raise FileNotFoundError(
                    f"{case_id}: missing {filename}"
                )

        inject_time = int(case["inject_time"])

        file_inject_time = int(
            (case_dir / "inject_time.txt")
            .read_text(encoding="utf-8").strip()
        )

        if file_inject_time != inject_time:
            raise ValueError(
                f"{case_id}: injection time mismatch"
            )

        case_logs = logs[
            logs["case_id"].astype(str) == case_id
        ].copy()

        if case_logs.empty:
            raise ValueError(
                f"{case_id}: no log windows"
            )

        metric_data = aggregate_metrics(
            case_id,
            case_dir / "metrics.parquet",
            inject_time,
        )

        trace_data = aggregate_traces(
            case_id,
            case_dir / "traces.parquet",
            inject_time,
        )

        merged = case_logs.merge(
            metric_data,
            on="window_start",
            how="left",
            validate="one_to_one",
        )

        merged = merged.merge(
            trace_data,
            on="window_start",
            how="left",
            validate="one_to_one",
        )

        metric_columns = [
            c for c in merged.columns
            if c.startswith("metric_")
        ]

        trace_columns = [
            c for c in merged.columns
            if c.startswith("trace_")
        ]

        if not metric_columns or not trace_columns:
            raise ValueError(
                f"{case_id}: missing modality features"
            )

        if merged[metric_columns].isna().all(axis=1).any():
            raise ValueError(
                f"{case_id}: log windows without metric evidence"
            )

        # Sparse traces are valid: no span in a window means
        # zero observed trace activity for that window.
        merged[trace_columns] = (
            merged[trace_columns].fillna(0)
        )

        merged["case_id"] = case_id
        merged["target_service"] = str(
            case["target_service"]
        )
        merged["fault_type"] = str(case["fault_type"])
        merged["repetition"] = int(case["repetition"])
        merged["inject_time"] = inject_time

        merged["window_start"] = (
            merged["window_start"].astype("int64")
        )

        merged["window_label"] = (
            merged["window_label"].astype("int8")
        )

        records.append(merged)

    result = pd.concat(
        records, ignore_index=True
    )

    if result.duplicated(
        ["case_id", "window_start"]
    ).any():
        raise ValueError(
            "Duplicate rows after multimodal merge"
        )

    if result[
        ["case_id", "target_service", "fault_type",
         "repetition", "window_start", "text"]
    ].isna().any().any():
        raise ValueError(
            "Null values in required metadata"
        )

    if result.empty:
        raise ValueError("Generated dataset is empty")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    result.to_parquet(
        OUTPUT_FILE, index=False
    )

    summary = {
        "cases": int(result["case_id"].nunique()),
        "windows": int(len(result)),
        "features": int(len(result.columns)),
        "window_seconds": WINDOW_SECONDS,
        "modalities": ["logs", "metrics", "traces"],
        "repetitions": {
            str(k): int(v)
            for k, v in result["repetition"]
            .value_counts().sort_index().items()
        },
        "window_labels": {
            str(k): int(v)
            for k, v in result["window_label"]
            .value_counts().sort_index().items()
        },
        "metric_features": len([
            c for c in result.columns
            if c.startswith("metric_")
        ]),
        "trace_features": len([
            c for c in result.columns
            if c.startswith("trace_")
        ]),
        "label_note": (
            "window_label is post-injection temporal supervision, "
            "not independently verified anomaly ground truth."
        ),
    }

    with open(
        OUTPUT / "multimodal_build_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2)

    print("\nBUILD SUMMARY")
    print(json.dumps(summary, indent=2))
    print("\nSaved:", OUTPUT_FILE)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
