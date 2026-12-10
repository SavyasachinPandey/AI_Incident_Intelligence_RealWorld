
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import networkx as nx

from scipy.sparse import csr_matrix, hstack
from torch.nn.utils.rnn import pack_padded_sequence

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw/rcaeval_re2ob"

LOG_DATA = ROOT / "data/processed/log_ml/log_windows.parquet"
RCA_DATA = ROOT / "data/processed/rca/multimodal_rca_windows_clean.parquet"

LOG_VECTOR = ROOT / "data/processed/logrobust/tfidf_vectorizer.joblib"
LOG_MODEL = ROOT / "models/logrobust/best_model.pt"

RCA_DIR = ROOT / "data/processed/rca_balanced"
RCA_MODEL_DIR = ROOT / "outputs/models/rca_balanced"

OUTPUT = ROOT / "outputs/reports/propagation_v2"
OUTPUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

HIDDEN_SIZE = 64
DROPOUT = 0.3

VALIDATION_REPETITION = 2


class BiLSTMAttention(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.input_projection = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
        )

        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=HIDDEN_SIZE,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        self.attention = nn.Linear(HIDDEN_SIZE * 2, 1)

        self.classifier = nn.Sequential(
            nn.Linear(HIDDEN_SIZE * 2, 64),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(64, 2),
        )

    def forward(self, x, lengths):

        x = self.input_projection(x)

        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        packed_output, _ = self.lstm(packed)

        output, _ = torch.nn.utils.rnn.pad_packed_sequence(
            packed_output,
            batch_first=True,
        )

        scores = self.attention(output).squeeze(-1)

        mask = (
            torch.arange(output.size(1), device=output.device)[None, :]
            < lengths.to(output.device)[:, None]
        )

        scores = scores.masked_fill(~mask, -1e9)

        weights = torch.softmax(
            scores,
            dim=1,
        ).unsqueeze(-1)

        return self.classifier(output * weights)


class PropagationEngine:

    def __init__(self):

        print("Loading saved models and preprocessors...")

        # --------------------------------
        # LogRobust model
        # --------------------------------

        self.log_vectorizer = joblib.load(LOG_VECTOR)

        checkpoint = torch.load(
            LOG_MODEL,
            map_location=DEVICE,
            weights_only=True,
        )

        self.log_model = BiLSTMAttention(
            checkpoint["input_size"]
        ).to(DEVICE)

        self.log_model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.log_model.eval()

        # --------------------------------
        # RCA preprocessors
        # --------------------------------

        self.rca_vectorizer = joblib.load(
            RCA_DIR / "tfidf_vectorizer.joblib"
        )

        self.imputer = joblib.load(
            RCA_DIR / "numeric_imputer.joblib"
        )

        self.scaler = joblib.load(
            RCA_DIR / "numeric_scaler.joblib"
        )

        with open(
            RCA_DIR / "numeric_feature_columns.json",
            encoding="utf-8",
        ) as f:

            self.numeric_columns = json.load(f)["retained"]

        # --------------------------------
        # RCA models
        # --------------------------------

        self.target_model = joblib.load(
            RCA_MODEL_DIR / "target_service_logistic_regression.joblib"
        )

        self.target_encoder = joblib.load(
            RCA_MODEL_DIR / "target_service_label_encoder.joblib"
        )

        self.fault_model = joblib.load(
            RCA_MODEL_DIR / "fault_type_logistic_regression.joblib"
        )

        self.fault_encoder = joblib.load(
            RCA_MODEL_DIR / "fault_type_label_encoder.joblib"
        )

        print("All saved models loaded successfully.")

    # ================================================
    # LOG ANOMALY DETECTION
    # ================================================

    def predict_log_anomalies(self, logs):

        print("Running LogRobust inference...")

        logs = logs.sort_values(
            ["case_id", "window_start"]
        ).reset_index(drop=True)

        logs["anomaly_probability"] = 0.0
        logs["anomaly_prediction"] = 0

        for case_id, group in logs.groupby(
            "case_id",
            sort=False,
        ):

            texts = (
                group["text"]
                .fillna("")
                .astype(str)
                .tolist()
            )

            matrix = self.log_vectorizer.transform(texts)

            sequence = matrix.toarray().astype(np.float32)

            x = (
                torch.from_numpy(sequence)
                .unsqueeze(0)
                .to(DEVICE)
            )

            lengths = torch.tensor(
                [len(sequence)],
                dtype=torch.long,
            )

            with torch.no_grad():

                logits = self.log_model(
                    x,
                    lengths,
                )

                probabilities = torch.softmax(
                    logits,
                    dim=-1,
                )[0]

            probabilities = (
                probabilities[:len(group), 1]
                .cpu()
                .numpy()
            )

            predictions = (
                probabilities >= 0.5
            ).astype(int)

            logs.loc[
                group.index,
                "anomaly_probability",
            ] = probabilities

            logs.loc[
                group.index,
                "anomaly_prediction",
            ] = predictions

        return logs

    # ================================================
    # MULTIMODAL ROOT CAUSE ANALYSIS
    # ================================================

    def predict_root_cause(self, rca):

        print("Running multimodal RCA inference...")

        missing = [
            column
            for column in self.numeric_columns
            if column not in rca.columns
        ]

        if missing:

            raise ValueError(
                f"RCA numeric features missing: {missing[:10]}"
            )

        text_matrix = self.rca_vectorizer.transform(
            rca["log_text"].fillna("").astype(str)
        )

        numeric = rca[
            self.numeric_columns
        ].replace(
            [np.inf, -np.inf],
            np.nan,
        )

        numeric = self.imputer.transform(numeric)

        numeric = self.scaler.transform(numeric)

        X = hstack(
            [
                text_matrix,
                csr_matrix(numeric),
            ],
            format="csr",
            dtype=np.float32,
        )

        if X.shape[1] != self.target_model.n_features_in_:

            raise ValueError(
                f"RCA feature mismatch: {X.shape[1]}"
            )

        target_prob = self.target_model.predict_proba(X)

        fault_prob = self.fault_model.predict_proba(X)

        target_index = target_prob.argmax(axis=1)

        fault_index = fault_prob.argmax(axis=1)

        result = rca[
            ["case_id", "window_start"]
        ].copy()

        result["predicted_root_cause"] = (
            self.target_encoder.inverse_transform(
                target_index
            )
        )

        result["root_cause_confidence"] = (
            target_prob.max(axis=1)
        )

        result["predicted_fault_type"] = (
            self.fault_encoder.inverse_transform(
                fault_index
            )
        )

        result["fault_type_confidence"] = (
            fault_prob.max(axis=1)
        )

        return result

    # ================================================
    # TRACE DEPENDENCY GRAPH
    # ================================================

    def build_trace_graph(self, case_id):

        trace_file = RAW / case_id / "traces.parquet"

        graph = nx.DiGraph()

        if not trace_file.exists():
            return graph

        traces = pd.read_parquet(trace_file)

        required = {
            "traceID",
            "spanID",
            "parentSpanID",
            "serviceName",
        }

        if not required.issubset(traces.columns):
            return graph

        spans = traces[
            [
                "traceID",
                "spanID",
                "parentSpanID",
                "serviceName",
            ]
        ].dropna(
            subset=[
                "traceID",
                "spanID",
                "serviceName",
            ]
        ).copy()

        spans["traceID"] = spans["traceID"].astype(str)
        spans["spanID"] = spans["spanID"].astype(str)

        spans["parentSpanID"] = (
            spans["parentSpanID"]
            .fillna("")
            .astype(str)
        )

        spans["serviceName"] = (
            spans["serviceName"].astype(str)
        )

        graph.add_nodes_from(
            spans["serviceName"].unique()
        )

        parent_spans = spans[
            [
                "traceID",
                "spanID",
                "serviceName",
            ]
        ].rename(
            columns={
                "spanID": "parentSpanID",
                "serviceName": "parent_service",
            }
        )

        child_spans = spans[
            spans["parentSpanID"] != ""
        ]

        relationships = child_spans.merge(
            parent_spans,
            on=[
                "traceID",
                "parentSpanID",
            ],
            how="inner",
        )

        for row in relationships.itertuples(index=False):

            parent_service = row.parent_service
            child_service = row.serviceName

            if parent_service != child_service:

                graph.add_edge(
                    parent_service,
                    child_service,
                )

        return graph

    # ================================================
    # RAW METRIC EVIDENCE
    # ================================================

    @staticmethod
    def metric_evidence(raw_metrics, service):

        prefix = f"{service}_"

        columns = [
            column
            for column in raw_metrics.columns
            if column.startswith(prefix)
        ]

        if not columns:
            return False, []

        raw_metrics = raw_metrics.sort_values(
            "time"
        )

        inject_time = int(
            raw_metrics["inject_time"].iloc[0]
        )

        baseline = raw_metrics[
            raw_metrics["time"] < inject_time
        ]

        incident = raw_metrics[
            raw_metrics["time"] >= inject_time
        ]

        if baseline.empty or incident.empty:
            return False, []

        detected = []

        for column in columns:

            before = pd.to_numeric(
                baseline[column],
                errors="coerce",
            ).replace(
                [np.inf, -np.inf],
                np.nan,
            ).dropna()

            after = pd.to_numeric(
                incident[column],
                errors="coerce",
            ).replace(
                [np.inf, -np.inf],
                np.nan,
            ).dropna()

            if len(before) < 3 or after.empty:
                continue

            median = float(before.median())
            current = float(after.median())

            mad = float(
                (before - median).abs().median()
            )

            if np.isfinite(mad) and mad >= 1e-9:

                scale = 1.4826 * mad

                robust_z = (
                    abs(current - median) / scale
                )

            else:

                std = float(before.std())

                if np.isfinite(std) and std >= 1e-9:

                    robust_z = (
                        abs(current - median) / std
                    )

                else:

                    tolerance = max(
                        abs(median) * 0.05,
                        1e-9,
                    )

                    robust_z = (
                        float("inf")
                        if abs(current - median) > tolerance
                        else 0.0
                    )

            if robust_z >= 3.0:

                detected.append(column)

        return bool(detected), detected

    # ================================================
    # MAJORITY-VOTE RCA AGGREGATION
    # ================================================

    @staticmethod
    def aggregate_predictions(case_rca):

        target_votes = case_rca.groupby(
            "predicted_root_cause"
        ).agg(
            windows=(
                "predicted_root_cause",
                "size",
            ),
            mean_confidence=(
                "root_cause_confidence",
                "mean",
            ),
        ).sort_values(
            [
                "windows",
                "mean_confidence",
            ],
            ascending=False,
        )

        fault_votes = case_rca.groupby(
            "predicted_fault_type"
        ).agg(
            windows=(
                "predicted_fault_type",
                "size",
            ),
            mean_confidence=(
                "fault_type_confidence",
                "mean",
            ),
        ).sort_values(
            [
                "windows",
                "mean_confidence",
            ],
            ascending=False,
        )

        root = target_votes.index[0]

        root_confidence = float(
            target_votes.iloc[0]["mean_confidence"]
        )

        root_vote_share = float(
            target_votes.iloc[0]["windows"]
            / len(case_rca)
        )

        fault = fault_votes.index[0]

        fault_confidence = float(
            fault_votes.iloc[0]["mean_confidence"]
        )

        fault_vote_share = float(
            fault_votes.iloc[0]["windows"]
            / len(case_rca)
        )

        return {
            "root": root,
            "root_confidence": root_confidence,
            "root_vote_share": root_vote_share,
            "fault": fault,
            "fault_confidence": fault_confidence,
            "fault_vote_share": fault_vote_share,
        }

    # ================================================
    # CASE-LEVEL PROPAGATION ANALYSIS
    # ================================================

    def analyze_case(
        self,
        case_id,
        logs,
        rca,
        anomaly_rows,
    ):

        graph = self.build_trace_graph(case_id)

        case_rca = rca[
            rca["case_id"] == case_id
        ].copy()

        case_logs = anomaly_rows[
            anomaly_rows["case_id"] == case_id
        ]

        if case_rca.empty:

            raise ValueError(
                f"No RCA windows for {case_id}"
            )

        if case_rca[
            [
                "predicted_root_cause",
                "predicted_fault_type",
            ]
        ].isna().any().any():

            raise ValueError(
                f"Missing RCA predictions for {case_id}"
            )

        # Load original raw metrics for this case.
        # RCA aggregated windows do not contain pre-injection baseline.

        metrics_file = RAW / case_id / "metrics.parquet"
        inject_file = RAW / case_id / "inject_time.txt"

        if not metrics_file.exists():
            raise FileNotFoundError(
                f"Raw metrics missing: {metrics_file}"
            )

        if not inject_file.exists():
            raise FileNotFoundError(
                f"Injection timestamp missing: {inject_file}"
            )

        raw_metrics = pd.read_parquet(metrics_file)

        if "time" not in raw_metrics.columns:
            raise ValueError(
                f"Raw metrics missing time column: {case_id}"
            )

        raw_metrics["time"] = pd.to_numeric(
            raw_metrics["time"],
            errors="coerce",
        )

        raw_metrics = raw_metrics.dropna(
            subset=["time"]
        ).copy()

        inject_time = int(
            inject_file.read_text(
                encoding="utf-8"
            ).strip()
        )

        raw_metrics["inject_time"] = inject_time

        predictions = self.aggregate_predictions(
            case_rca
        )

        root = predictions["root"]

        root_confidence = predictions[
            "root_confidence"
        ]

        root_vote_share = predictions[
            "root_vote_share"
        ]

        fault = predictions["fault"]

        fault_confidence = predictions[
            "fault_confidence"
        ]

        fault_vote_share = predictions[
            "fault_vote_share"
        ]

        anomaly_score = (
            float(
                case_logs[
                    "anomaly_probability"
                ].mean()
            )
            if not case_logs.empty
            else 0.0
        )

        anomaly_windows = (
            int(
                case_logs[
                    "anomaly_prediction"
                ].sum()
            )
            if not case_logs.empty
            else 0
        )

        reachable = (
            nx.descendants(graph, root)
            if root in graph
            else set()
        )

        rows = [
            {
                "case_id": case_id,
                "service": root,
                "classification": "PREDICTED_ROOT_CAUSE",
                "root_cause": root,
                "fault_type": fault,
                "root_cause_confidence": root_confidence,
                "root_cause_vote_share": root_vote_share,
                "fault_type_confidence": fault_confidence,
                "fault_type_vote_share": fault_vote_share,
                "anomaly_score": anomaly_score,
                "anomaly_windows": anomaly_windows,
                "metric_evidence": "",
                "trace_relationship": "ROOT",
            }
        ]

        for service in sorted(reachable):

            evidence, columns = self.metric_evidence(
                raw_metrics,
                service,
            )

            rows.append(
                {
                    "case_id": case_id,
                    "service": service,
                    "classification": (
                        "EVIDENCE_SUPPORTED_IMPACT"
                        if evidence
                        else "TOPOLOGY_ONLY"
                    ),
                    "root_cause": root,
                    "fault_type": fault,
                    "root_cause_confidence": root_confidence,
                    "root_cause_vote_share": root_vote_share,
                    "fault_type_confidence": fault_confidence,
                    "fault_type_vote_share": fault_vote_share,
                    "anomaly_score": anomaly_score,
                    "anomaly_windows": anomaly_windows,
                    "metric_evidence": ";".join(columns),
                    "trace_relationship": "DOWNSTREAM",
                }
            )

        return rows

    # ================================================
    # BATCH PIPELINE
    # ================================================

    def run(self):

        print("\nLoading prepared window datasets...")

        logs = pd.read_parquet(LOG_DATA)

        rca = pd.read_parquet(RCA_DATA)

        print("Original log windows:", len(logs))
        print("Original RCA windows:", len(rca))

        if "repetition" not in logs.columns:
            raise ValueError(
                "Log dataset missing repetition column"
            )

        if "repetition" not in rca.columns:
            raise ValueError(
                "RCA dataset missing repetition column"
            )

        logs = logs[
            logs["repetition"] == VALIDATION_REPETITION
        ].copy()

        rca = rca[
            rca["repetition"] == VALIDATION_REPETITION
        ].copy()

        print(
            "\nUsing validation repetition:",
            VALIDATION_REPETITION,
        )

        print("Validation log windows:", len(logs))
        print("Validation RCA windows:", len(rca))

        if logs.empty or rca.empty:
            raise ValueError(
                "No validation data available"
            )

        # Existing model inference

        logs = self.predict_log_anomalies(logs)

        rca_predictions = self.predict_root_cause(rca)

        rca = rca.merge(
            rca_predictions,
            on=[
                "case_id",
                "window_start",
            ],
            how="left",
            validate="one_to_one",
        )

        if rca[
            [
                "predicted_root_cause",
                "predicted_fault_type",
            ]
        ].isna().any().any():

            raise ValueError(
                "Some RCA windows have missing predictions"
            )

        # Both modalities must cover the same held-out cases. Do not
        # silently discard cases by taking an intersection.
        for name, frame in [("logs", logs), ("RCA", rca)]:
            if frame.duplicated(["case_id", "window_start"]).any():
                raise ValueError(
                    f"{name} contains duplicate case/window rows"
                )

        # Validate exact case/window alignment, not just matching case IDs.
        log_keys = set(
            zip(logs["case_id"].astype(str), logs["window_start"].astype(str))
        )
        rca_keys = set(
            zip(rca["case_id"].astype(str), rca["window_start"].astype(str))
        )

        if log_keys != rca_keys:
            only_logs = sorted(log_keys - rca_keys)
            only_rca = sorted(rca_keys - log_keys)
            raise ValueError(
                "Log/RCA case-window coverage mismatch. "
                f"Only in logs: {only_logs[:10]}; "
                f"only in RCA: {only_rca[:10]}"
            )

        cases = sorted(logs["case_id"].astype(str).unique())

        print(
            "\nAligned validation cases:",
            len(cases),
        )

        if not cases:
            raise ValueError(
                "No validation cases found"
            )

        # Propagation

        results = []

        for index, case_id in enumerate(
            cases,
            1,
        ):

            print(
                f"[{index}/{len(cases)}] {case_id}"
            )

            case_results = self.analyze_case(
                case_id,
                logs,
                rca,
                logs,
            )

            results.extend(case_results)

        output = pd.DataFrame(results)

        # Save outputs

        output_file = (
            OUTPUT / "propagation_results_v2.csv"
        )

        output.to_csv(
            output_file,
            index=False,
        )

        logs.to_parquet(
            OUTPUT / "log_anomaly_predictions_v2.parquet",
            index=False,
        )

        rca.to_parquet(
            OUTPUT / "rca_predictions_v2.parquet",
            index=False,
        )

        # Summary

        print("\n" + "=" * 60)
        print("PROPAGATION V2 COMPLETE")
        print("=" * 60)

        print(
            "Validation repetition:",
            VALIDATION_REPETITION,
        )

        print("Cases:", len(cases))
        print("Service results:", len(output))

        print("\nClassification:")

        print(
            output["classification"]
            .value_counts()
            .to_string()
        )

        print("\nDownstream metric evidence:")

        downstream = output[
            output["classification"] != "PREDICTED_ROOT_CAUSE"
        ]

        print(
            "Evidence-supported services:",
            int(
                (
                    downstream["classification"]
                    == "EVIDENCE_SUPPORTED_IMPACT"
                ).sum()
            ),
        )

        print(
            "Topology-only services:",
            int(
                (
                    downstream["classification"]
                    == "TOPOLOGY_ONLY"
                ).sum()
            ),
        )

        print("\nSaved:", output_file)


if __name__ == "__main__":

    engine = PropagationEngine()

    engine.run()
