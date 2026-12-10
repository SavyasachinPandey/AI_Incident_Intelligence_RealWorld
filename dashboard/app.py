
from pathlib import Path
import sys
import json

import pandas as pd
import plotly.express as px
import streamlit as st


# =========================================================
# 1. PROJECT PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPORT_DIR = ROOT / "outputs" / "reports" / "propagation_v2"

ANOMALY_FILE = REPORT_DIR / "log_anomaly_predictions_v2.parquet"
RCA_FILE = REPORT_DIR / "rca_predictions_v2.parquet"
PROPAGATION_FILE = REPORT_DIR / "propagation_results_v2.csv"

RCA_EVALUATION_FILE = (
    ROOT / "outputs" / "reports" / "rca_balanced"
    / "balanced_rca_final_report.json"
)


# =========================================================
# 2. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Incident Intelligence",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 3. PROFESSIONAL COLOUR THEME
# =========================================================

st.markdown("""
<style>
.stApp {
    background: #F3F6FC;
    color: #24324A;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

h1 {
    color: #172B4D !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #243B60 !important;
    font-weight: 700 !important;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #172B4D, #243F68);
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E1E8F2;
    border-top: 4px solid #2878E5;
    border-radius: 13px;
    padding: 16px;
    box-shadow: 0 3px 12px rgba(30, 55, 90, 0.06);
}

div[data-testid="stMetricLabel"] {
    color: #64748B !important;
}

div[data-testid="stMetricValue"] {
    color: #172B4D !important;
    font-weight: 800;
}

.stButton > button {
    background: #2878E5;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    padding: 9px 18px;
}

.stButton > button:hover {
    background: #175FC2;
    color: white;
    border: none;
}

div[data-testid="stExpander"] {
    background: white;
    border: 1px solid #E1E8F2;
    border-radius: 10px;
}

div[data-testid="stDataFrame"] {
    border-radius: 10px;
}

hr {
    border-color: #DCE5F1;
}

.small-note {
    color: #64748B;
    font-size: 13px;
}

.section-card {
    background: white;
    border: 1px solid #E1E8F2;
    border-radius: 12px;
    padding: 17px;
    margin-bottom: 12px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. HELPER FUNCTIONS
# =========================================================

def load_parquet(path):
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


def load_csv(path):
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def load_json(path):
    if path.exists():
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    return {}


@st.cache_data
def load_data():
    return (
        load_parquet(ANOMALY_FILE),
        load_parquet(RCA_FILE),
        load_csv(PROPAGATION_FILE),
        load_json(RCA_EVALUATION_FILE)
    )


def get_value(data, *keys, default=None):
    current = data

    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]

    return current


def first_available(data, keys):
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None


def format_percent(value):
    if value is None:
        return "N/A"

    try:
        value = float(value)
        if value <= 1:
            value *= 100
        return f"{value:.2f}%"
    except (ValueError, TypeError):
        return "N/A"


def safe_text(value, default="Not available"):
    if value is None or pd.isna(value):
        return default
    return str(value)


def get_case_ids(*frames):
    values = set()

    for frame in frames:
        if not frame.empty and "case_id" in frame.columns:
            values.update(frame["case_id"].dropna().astype(str))

    return sorted(values)


def get_case_rows(frame, case_id):
    if frame.empty or "case_id" not in frame.columns:
        return pd.DataFrame()

    return frame[frame["case_id"].astype(str) == str(case_id)]


def get_anomaly_count(df):
    if df.empty or "anomaly_prediction" not in df.columns:
        return 0

    values = df["anomaly_prediction"]

    numeric = pd.to_numeric(values, errors="coerce")

    if numeric.notna().any():
        return int((numeric > 0).sum())

    return int(
        values.astype(str).str.lower().isin(
            ["1", "true", "anomaly", "anomalous", "yes"]
        ).sum()
    )


def display_metric(label, value, help_text=None):
    st.metric(label, value, help=help_text)


def metric_evidence_text(value):
    if value is None:
        return "No metric evidence recorded."

    if isinstance(value, (list, dict)):
        return json.dumps(value, indent=2, ensure_ascii=False)

    return str(value)


# =========================================================
# 5. LOAD PROJECT DATA
# =========================================================

try:
    anomalies, rca, propagation, evaluation = load_data()
except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


# =========================================================
# 6. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown("# 🚨 AI INCIDENT")
st.sidebar.markdown("### INTELLIGENCE")
st.sidebar.caption("Microservices Incident Analysis")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Anomaly Detection",
        "Root Cause Analysis",
        "Failure Propagation",
        "Incident Report"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("**Analysis Pipeline**")
st.sidebar.markdown("🟠 Anomaly Detection")
st.sidebar.markdown("🟣 Root Cause Analysis")
st.sidebar.markdown("🟢 Failure Propagation")
st.sidebar.markdown("🔵 Incident Explanation")

st.sidebar.divider()
st.sidebar.caption("AI Incident Intelligence | Research Prototype")


# =========================================================
# 7. COMMON DATA
# =========================================================

case_ids = get_case_ids(anomalies, rca, propagation)

total_incidents = len(case_ids)
total_anomalies = get_anomaly_count(anomalies)

service_eval = get_value(
    evaluation,
    "service_prediction", "splits", "test", "case_level",
    default={}
) or {}

fault_eval = get_value(
    evaluation,
    "fault_prediction", "splits", "test", "case_level",
    default={}
) or {}

service_accuracy = first_available(
    service_eval,
    ["top1_accuracy", "accuracy"]
)

service_f1 = first_available(
    service_eval,
    ["weighted_f1", "f1", "macro_f1"]
)

fault_accuracy = first_available(
    fault_eval,
    ["top1_accuracy", "accuracy"]
)

fault_f1 = first_available(
    fault_eval,
    ["weighted_f1", "f1", "macro_f1"]
)


# =========================================================
# 8. HEADER
# =========================================================

st.title("🚨 AI Incident Intelligence")
st.markdown(
    "Anomaly Detection  ·  Root Cause Analysis  ·  "
    "Failure Propagation  ·  Incident Explanation"
)
st.divider()


# =========================================================
# PAGE 1: OVERVIEW
# =========================================================

if page == "Overview":

    st.subheader("System Overview")
    st.caption("A quick view of incident analysis and model performance.")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        display_metric("Total Incidents", total_incidents)

    with c2:
        display_metric("Anomaly Records", total_anomalies)

    with c3:
        display_metric(
            "RCA Service Accuracy",
            format_percent(service_accuracy)
        )

    with c4:
        display_metric(
            "RCA Fault Accuracy",
            format_percent(fault_accuracy)
        )

    st.divider()

    st.subheader("System Pipeline")

    p1, p2, p3, p4 = st.columns(4)

    with p1:
        st.markdown("### 🟠 Anomaly")
        st.caption("Detect abnormal telemetry patterns.")

    with p2:
        st.markdown("### 🟣 Root Cause")
        st.caption("Predict the probable faulty service.")

    with p3:
        st.markdown("### 🟢 Propagation")
        st.caption("Assess downstream impact using evidence.")

    with p4:
        st.markdown("### 🔵 Explanation")
        st.caption("Generate an understandable incident report.")

    st.divider()

    st.subheader("Model Evaluation")

    evaluation_rows = [
        {
            "Module": "RCA - Root Service",
            "Test Accuracy": format_percent(service_accuracy),
            "Test F1": format_percent(service_f1)
        },
        {
            "Module": "RCA - Fault Type",
            "Test Accuracy": format_percent(fault_accuracy),
            "Test F1": format_percent(fault_f1)
        }
    ]

    st.dataframe(
        pd.DataFrame(evaluation_rows),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Evaluation values above are from the saved RCA test report. "
        "Propagation accuracy is not displayed because a separate "
        "independent evaluation score is not being loaded here."
    )

    st.subheader("Incident Data")

    if not anomalies.empty and "anomaly_prediction" in anomalies.columns:
        anomaly_counts = (
            anomalies["anomaly_prediction"]
            .astype(str)
            .value_counts()
            .rename_axis("Prediction")
            .reset_index(name="Records")
        )

        fig = px.pie(
            anomaly_counts,
            names="Prediction",
            values="Records",
            hole=0.55,
            title="Anomaly Prediction Distribution",
            color_discrete_sequence=["#2878E5", "#F59E0B", "#8B5CF6"]
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Anomaly prediction data is unavailable.")


# =========================================================
# PAGE 2: ANOMALY DETECTION
# =========================================================

elif page == "Anomaly Detection":

    st.subheader("🟠 Anomaly Detection")
    st.caption("Review anomaly predictions from the saved model output.")

    if anomalies.empty:
        st.warning("Anomaly prediction file not found or empty.")
    else:
        total = len(anomalies)
        detected = get_anomaly_count(anomalies)
        normal = max(total - detected, 0)

        c1, c2, c3 = st.columns(3)

        with c1:
            display_metric("Total Records", total)

        with c2:
            display_metric("Anomalies Detected", detected)

        with c3:
            display_metric("Normal Records", normal)

        st.divider()

        if "target_service" in anomalies.columns:
            chart_data = (
                anomalies.assign(
                    Prediction=anomalies["anomaly_prediction"].astype(str)
                )
                .groupby(["target_service", "Prediction"])
                .size()
                .reset_index(name="Records")
            )

            fig = px.bar(
                chart_data,
                x="target_service",
                y="Records",
                color="Prediction",
                barmode="group",
                title="Predictions by Service",
                color_discrete_sequence=["#2878E5", "#F59E0B"]
            )

            st.plotly_chart(fig, use_container_width=True)

        if "anomaly_probability" in anomalies.columns:
            st.subheader("Anomaly Confidence")

            probability = pd.to_numeric(
                anomalies["anomaly_probability"],
                errors="coerce"
            ).dropna()

            if not probability.empty:
                fig = px.histogram(
                    x=probability,
                    nbins=25,
                    title="Anomaly Probability Distribution",
                    labels={"x": "Anomaly Probability"},
                    color_discrete_sequence=["#F59E0B"]
                )
                st.plotly_chart(fig, use_container_width=True)

        st.subheader("Prediction Records")

        display_columns = [
            col for col in [
                "case_id",
                "target_service",
                "fault_type",
                "anomaly_prediction",
                "anomaly_probability"
            ]
            if col in anomalies.columns
        ]

        if display_columns:
            st.dataframe(
                anomalies[display_columns],
                use_container_width=True,
                hide_index=True
            )

        st.caption(
            "This page displays saved anomaly predictions. "
            "It does not retrain or modify the anomaly model."
        )


# =========================================================
# PAGE 3: ROOT CAUSE ANALYSIS
# =========================================================

elif page == "Root Cause Analysis":

    st.subheader("🟣 Root Cause Analysis")
    st.caption("Model evaluation and predicted root cause details.")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        display_metric("Service Accuracy", format_percent(service_accuracy))

    with c2:
        display_metric("Service F1", format_percent(service_f1))

    with c3:
        display_metric("Fault Accuracy", format_percent(fault_accuracy))

    with c4:
        display_metric("Fault F1", format_percent(fault_f1))

    st.divider()

    if rca.empty:
        st.warning("RCA prediction file not found or empty.")
    else:
        if "predicted_root_cause" in rca.columns:
            st.subheader("Predicted Root Cause Distribution")

            counts = (
                rca["predicted_root_cause"]
                .fillna("Unknown")
                .value_counts()
                .rename_axis("Root Cause")
                .reset_index(name="Incidents")
            )

            fig = px.bar(
                counts,
                x="Root Cause",
                y="Incidents",
                color="Root Cause",
                title="Predicted Root Causes",
                color_discrete_sequence=px.colors.qualitative.Bold
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Inspect an Incident")

        available_cases = sorted(
            rca["case_id"].dropna().astype(str).unique()
        ) if "case_id" in rca.columns else []

        if available_cases:
            selected_case = st.selectbox(
                "Select Incident",
                available_cases,
                key="rca_case"
            )

            selected = get_case_rows(rca, selected_case)

            if not selected.empty:
                record = selected.iloc[0]

                c1, c2 = st.columns(2)

                with c1:
                    st.markdown("#### Probable Root Service")
                    st.success(
                        safe_text(record.get("predicted_root_cause"))
                    )

                    st.metric(
                        "Root Cause Confidence",
                        format_percent(record.get("root_cause_confidence"))
                    )

                with c2:
                    st.markdown("#### Predicted Fault Type")
                    st.warning(
                        safe_text(record.get("predicted_fault_type"))
                    )

                    st.metric(
                        "Fault Confidence",
                        format_percent(record.get("fault_type_confidence"))
                    )

                st.caption(f"Incident ID: {selected_case}")

        st.info(
            "RCA output represents a model prediction, not a confirmed "
            "operational root cause."
        )


# =========================================================
# PAGE 4: FAILURE PROPAGATION
# =========================================================

elif page == "Failure Propagation":

    st.subheader("🟢 Failure Propagation")
    st.caption("Evidence-based assessment of potentially affected services.")

    if propagation.empty:
        st.warning("Propagation results file not found or empty.")
    else:
        if "classification" not in propagation.columns:
            st.error("The propagation file has no classification column.")
            st.stop()

        counts = propagation["classification"].value_counts()

        c1, c2, c3 = st.columns(3)

        with c1:
            display_metric(
                "Evidence-Supported",
                int(counts.get("EVIDENCE_SUPPORTED_IMPACT", 0))
            )

        with c2:
            display_metric(
                "Topology Only",
                int(counts.get("TOPOLOGY_ONLY", 0))
            )

        with c3:
            display_metric(
                "Insufficient Evidence",
                int(counts.get("INSUFFICIENT_EVIDENCE", 0))
            )

        st.divider()

        available_cases = sorted(
            propagation["case_id"].dropna().astype(str).unique()
        ) if "case_id" in propagation.columns else []

        if not available_cases:
            st.warning("No incident IDs are available.")
        else:
            selected_case = st.selectbox(
                "Select Incident",
                available_cases,
                key="propagation_case"
            )

            selected = get_case_rows(propagation, selected_case)

            root_rows = selected[
                selected["classification"] == "PREDICTED_ROOT_CAUSE"
            ]

            supported = selected[
                selected["classification"] == "EVIDENCE_SUPPORTED_IMPACT"
            ]

            topology = selected[
                selected["classification"] == "TOPOLOGY_ONLY"
            ]

            insufficient = selected[
                selected["classification"] == "INSUFFICIENT_EVIDENCE"
            ]

            st.markdown("### Incident Root")

            if not root_rows.empty:
                root = root_rows.iloc[0]

                root_service = safe_text(
                    root.get("root_cause"),
                    safe_text(root.get("service"))
                )

                st.markdown(
                    f"""
                    <div class="section-card"
                         style="border-left: 5px solid #8B5CF6;">
                        <h3>🟣 {root_service}</h3>
                        <p>Predicted root service</p>
                        <b>Fault:</b> {safe_text(root.get("fault_type"))}
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.warning("Predicted root row is not available.")
                root_service = "Not available"

            st.markdown("### Downstream Impact Assessment")

            st.markdown("#### 🟢 Evidence-Supported Impacts")

            if supported.empty:
                st.info("No downstream impact has sufficient supporting evidence.")
            else:
                for _, row in supported.iterrows():
                    service = safe_text(row.get("service"))

                    with st.expander(f"🟢 {service}"):
                        st.markdown("**Metric Evidence**")
                        st.code(
                            metric_evidence_text(
                                row.get("metric_evidence")
                            )
                        )

                        if "trace_relationship" in row.index:
                            st.markdown("**Trace Relationship**")
                            st.write(
                                safe_text(row.get("trace_relationship"))
                            )

            st.markdown("#### 🟡 Topology-Only Possible Impacts")

            if topology.empty:
                st.info("No topology-only services recorded.")
            else:
                services = topology["service"].dropna().astype(str).tolist()
                st.write(", ".join(services))

                st.caption(
                    "These services are suggested by dependency topology; "
                    "they are not confirmed impacts."
                )

            st.markdown("#### ⚪ Insufficient Evidence")

            if insufficient.empty:
                st.info("No services are currently marked insufficient.")
            else:
                services = insufficient["service"].dropna().astype(str).tolist()
                st.write(", ".join(services))

            st.divider()

            st.caption(
                "A predicted root cause and a topology relationship do not "
                "prove that a service failed. Only evidence-supported "
                "classifications have supporting telemetry evidence."
            )


# =========================================================
# PAGE 5: INCIDENT REPORT
# =========================================================

elif page == "Incident Report":

    st.subheader("🔵 Incident Explanation")
    st.caption("Generate an incident report using the existing explanation module.")

    if propagation.empty:
        st.warning("Propagation data is required to prepare an incident report.")
    else:
        available_cases = sorted(
            propagation["case_id"].dropna().astype(str).unique()
        ) if "case_id" in propagation.columns else []

        if not available_cases:
            st.warning("No incident IDs are available.")
        else:
            selected_case = st.selectbox(
                "Select Incident",
                available_cases,
                key="report_case"
            )

            selected = get_case_rows(propagation, selected_case)

            root_rows = selected[
                selected["classification"] == "PREDICTED_ROOT_CAUSE"
            ]

            supported = selected[
                selected["classification"] == "EVIDENCE_SUPPORTED_IMPACT"
            ]

            if not root_rows.empty:
                root = root_rows.iloc[0]

                root_service = safe_text(
                    root.get("root_cause"),
                    safe_text(root.get("service"))
                )

                fault_type = safe_text(root.get("fault_type"))

                try:
                    confidence = float(root.get("root_cause_confidence", 0))
                except (ValueError, TypeError):
                    confidence = 0.0

                affected_services = []

                for _, row in supported.iterrows():
                    affected_services.append({
                        "service": safe_text(row.get("service")),
                        "observed_metrics": metric_evidence_text(
                            row.get("metric_evidence")
                        )
                    })

                incident = {
                    "case_id": selected_case,
                    "root_cause": root_service,
                    "fault_type": fault_type,
                    "root_cause_confidence": confidence,
                    "affected_services": affected_services
                }

                st.markdown("### Incident Summary")

                c1, c2, c3 = st.columns(3)

                with c1:
                    display_metric("Root Service", root_service)

                with c2:
                    display_metric("Fault Type", fault_type)

                with c3:
                    display_metric(
                        "Root Confidence",
                        format_percent(confidence)
                    )

                st.markdown("### Evidence-Supported Services")

                if affected_services:
                    st.dataframe(
                        pd.DataFrame(affected_services),
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info("No evidence-supported downstream services.")

                st.divider()

                use_llm = st.toggle(
                    "Use local LLM (Ollama)",
                    value=False,
                    help=(
                        "Writes the explanation with a local Ollama model. "
                        "Falls back to the template if Ollama is not running."
                    )
                )

                if st.button("✨ Generate Incident Explanation"):
                    try:
                        from src.llm.llm_explainer import generate_report

                        spinner_text = (
                            "Generating incident report with local LLM..."
                            if use_llm
                            else "Generating incident report..."
                        )

                        with st.spinner(spinner_text):
                            report = generate_report(incident, use_llm=use_llm)

                        st.session_state["incident_report"] = report
                        st.session_state["incident_report_case"] = selected_case

                    except Exception as error:
                        st.error(f"Report generation failed: {error}")

                if (
                    "incident_report" in st.session_state
                    and st.session_state.get("incident_report_case") == selected_case
                ):
                    st.markdown("### Generated Incident Report")

                    report = st.session_state["incident_report"]

                    if isinstance(report, str):
                        st.markdown(report)
                        report_text = report

                    elif isinstance(report, (dict, list)):
                        st.json(report)
                        report_text = json.dumps(
                            report,
                            indent=2,
                            ensure_ascii=False,
                            default=str
                        )

                    else:
                        report_text = str(report)
                        st.write(report_text)

                    st.download_button(
                        "⬇️ Download Incident Report",
                        data=report_text,
                        file_name=f"incident_{selected_case}.txt",
                        mime="text/plain"
                    )

                st.info(
                    "The explanation is based on predicted root cause and "
                    "available evidence. Review generated statements before "
                    "treating them as confirmed facts."
                )

            else:
                st.warning(
                    "No PREDICTED_ROOT_CAUSE record exists for this incident. "
                    "A report cannot be prepared reliably."
                )


# =========================================================
# 9. FOOTER
# =========================================================

st.divider()
st.caption(
    "AI Incident Intelligence | ML-based incident analysis | "
    "Predictions require evidence-based verification"
)
