
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "outputs/reports/propagation_v2/propagation_results_v2.csv"
OUTPUT = ROOT / "outputs/reports/llm_explanations"


FAULT_ACTIONS = {
    "delay": [
        "Inspect slow requests and operations in the root cause service.",
        "Review latency trends and identify operations contributing to response time.",
        "Check dependency response times and investigate possible delays."
    ],
    "cpu": [
        "Inspect CPU utilization and identify resource-intensive processes.",
        "Review workload changes and unusually high processing activity.",
        "Monitor CPU usage to determine whether utilization stabilizes."
    ],
    "memory": [
        "Inspect memory utilization and identify continuously increasing consumption.",
        "Investigate possible memory leaks and excessive object retention.",
        "Monitor memory usage over time."
    ],
    "disk": [
        "Inspect disk utilization and available storage capacity.",
        "Review disk I/O latency and storage-intensive operations.",
        "Check logs for storage errors or resource exhaustion."
    ],
    "network": [
        "Inspect network latency and packet-loss indicators.",
        "Review connectivity between communicating services.",
        "Monitor network response times and connection stability."
    ],
    "loss": [
        "Inspect request failures and communication errors.",
        "Review network connectivity and timeout settings.",
        "Monitor request success rates."
    ],
    "crash": [
        "Inspect application logs and error traces.",
        "Check process health, restart events and resource availability.",
        "Verify service recovery and monitor for repeated crashes."
    ],
    "socket": [
        "Inspect socket errors and connection timeouts.",
        "Review connection limits, connection reuse and network connectivity.",
        "Monitor connection failures."
    ]
}


def build_factual_explanation(incident):

    root = incident["root_cause"]
    fault = incident["fault_type"]
    confidence = incident["root_cause_confidence"]
    affected = incident["affected_services"]

    explanation = (
        f"The model predicts a {fault} fault in {root} "
        f"with {confidence:.2%} prediction confidence."
    )

    if affected:
        services = ", ".join(
            item["service"] for item in affected
        )

        explanation += (
            f" Metric evidence identifies observations for {services}. "
            "However, actual metric values are unavailable, so the "
            "magnitude and operational impact of these observations "
            "cannot be confirmed."
        )
    else:
        explanation += (
            " No metric-supported downstream service observations "
            "were identified for this incident."
        )

    return explanation


# The RCA model uses short labels (e.g. "mem"); map them to FAULT_ACTIONS keys.
FAULT_ALIASES = {
    "mem": "memory",
}


def get_recommendations(fault_type, root_cause, affected):

    fault = str(fault_type).strip().lower()
    fault = FAULT_ALIASES.get(fault, fault)

    actions = FAULT_ACTIONS.get(
        fault,
        [
            "Inspect service logs and operational metrics.",
            "Review service errors and resource utilization.",
            "Monitor the service for persistent abnormal behaviour."
        ]
    )

    recommendations = [
        f"Investigate the predicted {fault_type} issue in {root_cause}.",
        *actions
    ]

    for item in affected:
        recommendations.append(
            f"Monitor {item['service']} and review the observed metrics: "
            f"{item['observed_metrics']}."
        )

    return list(dict.fromkeys(recommendations))


def generate_report(incident):

    affected = incident["affected_services"]

    # Deterministic explanation: no LLM rewriting or invented facts.
    explanation = build_factual_explanation(incident)

    recommendations = get_recommendations(
        incident["fault_type"],
        incident["root_cause"],
        affected
    )

    report = [
        "AI INCIDENT INTELLIGENCE - INCIDENT REPORT",
        "=" * 55,
        "",
        "1. INCIDENT SUMMARY",
        f"Incident ID: {incident['case_id']}",
        f"Predicted Root Cause: {incident['root_cause']}",
        f"Predicted Fault Type: {incident['fault_type']}",
        f"Prediction Confidence: {incident['root_cause_confidence']:.2%}",
        "",
        "2. INCIDENT EXPLANATION",
        explanation,
        "",
        "3. METRIC-SUPPORTED AFFECTED SERVICES"
    ]

    if affected:
        for item in affected:
            report.append(f"\nService: {item['service']}")
            report.append(f"Observed Metrics: {item['observed_metrics']}")
    else:
        report.append("No metric-supported downstream services identified.")

    report.extend([
        "",
        "4. RECOMMENDED ACTIONS"
    ])

    for index, action in enumerate(recommendations, start=1):
        report.append(f"{index}. {action}")

    report.extend([
        "",
        "NOTE",
        "- Root cause and fault type are model predictions, not confirmed diagnoses.",
        "- Prediction confidence is not proof of incident correctness.",
        "- Metric observations do not independently prove service failure.",
        "- Recommended actions are investigation steps, not confirmed fixes."
    ])

    return "\n".join(report)


def main():

    if not RESULTS.exists():
        raise FileNotFoundError(f"Results not found: {RESULTS}")

    df = pd.read_csv(RESULTS)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    root_rows = df[
        df["classification"] == "PREDICTED_ROOT_CAUSE"
    ]

    generated = 0
    failed = 0

    for _, root in root_rows.iterrows():

        case_id = root["case_id"]

        downstream = df[
            (df["case_id"] == case_id)
            & (df["classification"] == "EVIDENCE_SUPPORTED_IMPACT")
        ]

        affected = [
            {
                "service": row["service"],
                "observed_metrics": row["metric_evidence"]
            }
            for _, row in downstream.iterrows()
        ]

        incident = {
            "case_id": case_id,
            "root_cause": root["root_cause"],
            "fault_type": root["fault_type"],
            "root_cause_confidence": float(
                root["root_cause_confidence"]
            ),
            "affected_services": affected
        }

        print(f"\n[{generated + failed + 1}/{len(root_rows)}] {case_id}")

        try:
            report = generate_report(incident)

            (OUTPUT / f"{case_id}.txt").write_text(
                report,
                encoding="utf-8"
            )

            generated += 1
            print("Report saved.")

        except Exception as error:
            failed += 1
            print(f"Report error: {error}")

    print("\nINCIDENT REPORT GENERATION COMPLETE")
    print(f"Generated: {generated}")
    print(f"Failed: {failed}")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
