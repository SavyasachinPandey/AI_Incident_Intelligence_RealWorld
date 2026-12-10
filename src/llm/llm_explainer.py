
from pathlib import Path
import argparse
import json
import os
import urllib.error
import urllib.request

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "outputs/reports/propagation_v2/propagation_results_v2.csv"
OUTPUT = ROOT / "outputs/reports/llm_explanations"

# Local LLM settings (Ollama). Override with environment variables.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "120"))

LLM_SYSTEM_PROMPT = (
    "You are an incident analyst writing for an on-call engineer. "
    "Rewrite the factual incident summary you are given into a clear "
    "explanation of 3 to 5 sentences. Use only the facts provided. "
    "Do not invent metric values, timestamps, causes, or services. "
    "Make clear that the root cause and fault type are model predictions, "
    "not confirmed diagnoses. Reply with the explanation text only."
)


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


def ollama_available():
    """Return True if a local Ollama server responds."""

    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3):
            return True
    except (urllib.error.URLError, OSError, ValueError):
        return False


def generate_llm_explanation(incident, factual_explanation):
    """Ask the local Ollama model to rewrite the factual explanation.

    Raises RuntimeError if Ollama cannot be reached or returns nothing.
    """

    facts = {
        "incident_id": incident["case_id"],
        "predicted_root_cause_service": incident["root_cause"],
        "predicted_fault_type": incident["fault_type"],
        "prediction_confidence": f"{incident['root_cause_confidence']:.2%}",
        "metric_supported_affected_services": [
            {
                "service": item["service"],
                "observed_metrics": str(item["observed_metrics"])
            }
            for item in incident["affected_services"]
        ],
        "factual_summary": factual_explanation,
    }

    payload = json.dumps({
        "model": OLLAMA_MODEL,
        "system": LLM_SYSTEM_PROMPT,
        "prompt": "Incident facts (JSON):\n" + json.dumps(facts, indent=2),
        "stream": False,
        "options": {"temperature": 0.2},
    }).encode("utf-8")

    request = urllib.request.Request(
        f"{OLLAMA_URL}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ollama returned HTTP {error.code}: {detail}. "
            f"Is the model pulled? Try: ollama pull {OLLAMA_MODEL}"
        ) from error
    except (urllib.error.URLError, OSError) as error:
        raise RuntimeError(
            f"Could not reach Ollama at {OLLAMA_URL}. "
            "Is it running? Try: ollama serve"
        ) from error
    except (ValueError, UnicodeDecodeError) as error:
        raise RuntimeError(
            "Ollama returned an invalid JSON or text response."
        ) from error

    if not isinstance(body, dict):
        raise RuntimeError("Ollama returned an unexpected response format.")

    text = str(body.get("response", "")).strip()

    if not text:
        raise RuntimeError("Ollama returned an empty response.")

    return text


def generate_report(incident, use_llm=False):
    """Build the incident report.

    With use_llm=True the explanation is written by a local Ollama model.
    If Ollama fails, the deterministic template explanation is used instead
    and the report says so.
    """

    affected = incident["affected_services"]

    # Deterministic explanation built only from model outputs.
    explanation = build_factual_explanation(incident)
    explanation_source = "Template (deterministic)"

    if use_llm:
        try:
            explanation = generate_llm_explanation(incident, explanation)
            explanation_source = f"Local LLM (Ollama, {OLLAMA_MODEL})"
        except Exception as error:
            # Keep report generation available even if Ollama returns an
            # unexpected response or a client-side parsing error occurs.
            explanation = build_factual_explanation(incident)
            explanation_source = (
                f"Template (deterministic). LLM unavailable: {error}"
            )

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
        f"Source: {explanation_source}",
        "",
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

    parser = argparse.ArgumentParser(
        description="Generate incident reports from propagation results."
    )
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Write explanations with a local Ollama model "
             "(falls back to the template if Ollama is unavailable).",
    )
    args = parser.parse_args()

    if args.llm and not ollama_available():
        print(
            f"Warning: Ollama not reachable at {OLLAMA_URL}; "
            "using template explanations."
        )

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
            report = generate_report(incident, use_llm=args.llm)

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
