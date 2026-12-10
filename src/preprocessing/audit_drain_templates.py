
from pathlib import Path
import pandas as pd

from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig


# Project paths
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "rcaeval_re2ob"
OUTPUT_DIR = ROOT / "data" / "processed" / "log_ml"

OUTPUT_FILE = OUTPUT_DIR / "drain_template_audit.csv"

# Drain3 configuration
SIMILARITY_THRESHOLD = 0.7


def audit_scenario(scenario_path):
    log_file = scenario_path / "logs.parquet"

    if not log_file.exists():
        return None

    df = pd.read_parquet(log_file)

    if "message" not in df.columns:
        raise ValueError("Missing message column")

    if "container_name" not in df.columns:
        raise ValueError("Missing container_name column")

    config = TemplateMinerConfig()
    config.drain_sim_th = SIMILARITY_THRESHOLD

    miner = TemplateMiner(config=config)

    # Preserve original event order
    messages = df["message"].dropna()

    for message in messages:
        miner.add_log_message(str(message))

    clusters = list(miner.drain.id_to_cluster.values())

    total_logs = len(messages)
    total_templates = len(clusters)

    singleton_count = sum(c.size == 1 for c in clusters)
    low_frequency_count = sum(c.size <= 5 for c in clusters)
    high_frequency_count = sum(c.size > 100 for c in clusters)

    covered_logs = sum(c.size for c in clusters)

    return {
        "scenario": scenario_path.name,
        "service": scenario_path.name.split("_")[1],
        "fault": scenario_path.name.split("_")[2],
        "total_logs": total_logs,
        "total_containers": df["container_name"].nunique(),
        "total_templates": total_templates,
        "singleton_templates": singleton_count,
        "low_frequency_templates": low_frequency_count,
        "high_frequency_templates": high_frequency_count,
        "covered_logs": covered_logs,
        "coverage_percent": round(
            covered_logs / total_logs * 100, 2
        ) if total_logs else 0,
        "singleton_percent": round(
            singleton_count / total_templates * 100, 2
        ) if total_templates else 0,
        "low_frequency_percent": round(
            low_frequency_count / total_templates * 100, 2
        ) if total_templates else 0,
        "status": "SUCCESS"
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scenarios = sorted(
        p for p in RAW_DIR.iterdir()
        if p.is_dir() and p.name.startswith("re2ob_")
    )

    print("=" * 65)
    print("DRAIN3 TEMPLATE AUDIT")
    print("Similarity threshold:", SIMILARITY_THRESHOLD)
    print("Total scenarios:", len(scenarios))
    print("=" * 65)

    results = []

    for index, scenario in enumerate(scenarios, start=1):
        print(
            f"\n[{index}/{len(scenarios)}] "
            f"Processing: {scenario.name}"
        )

        try:
            result = audit_scenario(scenario)

            if result is not None:
                results.append(result)

                print(
                    "Logs:", result["total_logs"],
                    "| Templates:", result["total_templates"],
                    "| Singletons:", result["singleton_templates"],
                    "| Coverage:", result["coverage_percent"], "%"
                )
            else:
                print("SKIPPED: logs.parquet not found")

        except Exception as error:
            print("ERROR:", str(error))

            results.append({
                "scenario": scenario.name,
                "service": scenario.name.split("_")[1],
                "fault": scenario.name.split("_")[2],
                "status": "FAILED",
                "error": str(error)
            })

    if not results:
        print("\nNo results generated.")
        return

    report = pd.DataFrame(results)
    report.to_csv(OUTPUT_FILE, index=False)

    successful = report[
        report["status"] == "SUCCESS"
    ]

    print("\n" + "=" * 65)
    print("AUDIT SUMMARY")
    print("=" * 65)

    print("Scenarios discovered:", len(scenarios))
    print("Successful:", len(successful))
    print("Failed:", len(report) - len(successful))

    if not successful.empty:
        print(
            "Average templates:",
            round(successful["total_templates"].mean(), 2)
        )
        print(
            "Average singleton percentage:",
            round(successful["singleton_percent"].mean(), 2), "%"
        )
        print(
            "Average low-frequency percentage:",
            round(successful["low_frequency_percent"].mean(), 2), "%"
        )
        print(
            "Average coverage:",
            round(successful["coverage_percent"].mean(), 2), "%"
        )

    print("\nReport saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
