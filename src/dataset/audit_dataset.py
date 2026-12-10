
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw/rcaeval_re2ob")
MANIFEST = Path("data/processed/case_manifest.csv")
OUTPUT = Path("outputs/reports/dataset_audit.csv")

def main():
    manifest = pd.read_csv(MANIFEST)
    results = []

    for _, case in manifest.iterrows():
        case_dir = RAW_DIR / case["case_id"]

        for modality in ["logs", "metrics", "traces"]:
            file_path = case_dir / f"{modality}.parquet"
            df = pd.read_parquet(file_path)

            results.append({
                "case_id": case["case_id"],
                "fault_type": case["fault_type"],
                "target_service": case["target_service"],
                "modality": modality,
                "rows": len(df),
                "columns": len(df.columns),
                "missing_values": int(df.isna().sum().sum()),
                "duplicate_rows": int(df.duplicated().sum()),
            })

    report = pd.DataFrame(results)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUTPUT, index=False)

    print("=" * 55)
    print("RCAEVAL DATASET AUDIT")
    print("=" * 55)
    print("Cases:", manifest["case_id"].nunique())
    print("Audit records:", len(report))
    print("\nMODALITY SUMMARY:")
    print(report.groupby("modality")[
        ["rows", "missing_values", "duplicate_rows"]
    ].sum().to_string())
    print("\nSaved:", OUTPUT)

if __name__ == "__main__":
    main()
