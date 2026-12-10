# AI Incident Intelligence

An ML-based system for detecting anomalies in application logs, identifying root causes, analyzing failure propagation, and generating incident explanations.

## Overview

AI Incident Intelligence is designed to help understand application failures by analyzing operational data and presenting incident insights through a dashboard.

## Key Modules

1. **Log Anomaly Detection**
   - BiLSTM with Attention-based model.
   - Detects anomalous patterns in application logs.

2. **Root Cause Analysis (RCA)**
   - Balanced Logistic Regression.
   - Uses logs, metrics, and traces as evidence.
   - Predicts the likely fault type and target service.

3. **Failure Propagation Analysis**
   - Evidence-based propagation engine.
   - Identifies potentially affected downstream services.

4. **LLM Incident Explanation**
   - Generates structured incident reports from analysis results.
   - Optionally uses a local LLM (via [Ollama](https://ollama.com)) to write the explanation, constrained to the facts produced by the models above.
   - Falls back to a deterministic template when the LLM is off or unavailable.

5. **Interactive Dashboard**
   - Streamlit-based dashboard.
   - Presents anomaly, RCA, propagation, and explanation results.

## Architecture

```text
Application Logs
       |
       v
Log Anomaly Detection
(BiLSTM + Attention)
       |
       v
Logs + Metrics + Traces
       |
       v
Root Cause Analysis
(Balanced Logistic Regression)
       |
       v
Failure Propagation Analysis
       |
       v
Incident Explanation
       |
       v
Streamlit Dashboard
```

## Technology Stack

- Python
- PyTorch
- Scikit-learn
- Pandas
- NumPy
- Streamlit
- Plotly
- Parquet

## Project Structure

```text
AI_Incident_Intelligence_RealWorld/
│
├── dashboard/
│   └── app.py
│
├── data/
│   └── splits/
│       └── case_splits.csv
│
├── models/
│   └── logrobust/
│
├── outputs/
│   ├── models/
│   │   └── rca_balanced/
│   └── reports/
│
├── src/
│   ├── anomaly_detection/
│   │   └── logrobust/
│   ├── dataset/
│   ├── llm/
│   ├── preprocessing/
│   ├── propagation/
│   └── rca/
│
├── requirements.txt
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/SavyasachinPandey/AI_Incident_Intelligence_RealWorld.git
cd AI_Incident_Intelligence_RealWorld
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```cmd
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard reads the saved results in `outputs/reports/`, so it runs without the raw dataset.

## Local LLM Explanations (optional)

Incident explanations can be written by a local model through Ollama. No API key is needed and nothing leaves your machine.

1. Install Ollama from https://ollama.com.
2. Pull a model and make sure the server is running:

   ```bash
   ollama pull llama3.2
   ollama serve
   ```

3. In the dashboard, turn on **Use local LLM (Ollama)** before clicking **Generate Incident Explanation**.

To generate reports for all incidents from the command line:

```bash
python src/llm/llm_explainer.py          # template explanations
python src/llm/llm_explainer.py --llm    # local LLM explanations
```

Reports are saved to `outputs/reports/llm_explanations/`. Each report states whether its explanation came from the LLM or the template; if Ollama is not reachable, the template is used automatically.

Settings (environment variables):

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_MODEL` | `llama3.2` | Model name to use |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server address |
| `OLLAMA_TIMEOUT` | `120` | Request timeout in seconds |

## Models and Evaluation

The repository includes trained model artifacts and evaluation reports. Results on the held-out test split (30 incident cases):

| Task | Model | Test result |
|---|---|---|
| Log anomaly detection (per window) | BiLSTM + Attention | F1 0.945, precision 0.990, recall 0.904, false-positive rate 1.0% |
| Root-cause service (per case) | Balanced Logistic Regression | Weighted F1 0.966 |
| Root-cause fault type (per case) | Balanced Logistic Regression | Weighted F1 0.933 |

Both RCA models score 1.0 on the training split, and the test split has only 5 cases per class, so these figures should be read as indicative rather than definitive.

Full reports:

- `models/logrobust/test_evaluation_report.json`
- `outputs/reports/rca_balanced/balanced_rca_final_report.json`

## Dataset

The raw and processed datasets are excluded from this GitHub repository because of their size. The dataset split metadata (`data/splits/case_splits.csv`) and selected evaluation artifacts are included.

Re-running the preprocessing, training, or propagation scripts requires the raw data in `data/raw/` and the generated files in `data/processed/` (including the fitted vectorizers, imputer, and scaler), which are not part of this repository.

## Evaluation Scope and Current Limitations

The reported test metrics are offline results on the included evaluation artifacts; they are not a guarantee of production performance.

- The RCA split is case-disjoint, but it is randomized within each service/fault combination. It therefore evaluates held-out cases from combinations represented during training; it does not establish generalization to unseen service/fault combinations.
- The LogRobust report evaluates log windows from the configured test repetition. The current experiment does not establish generalization to entirely unseen incident families.
- The propagation script currently runs inference on validation repetition 2. Its classifications are evidence assessments, not a separately benchmarked propagation model; no independent propagation precision/recall/F1 report is currently provided.
- Propagation follows observed parent/child service relationships in traces and checks post-injection metric shifts against a pre-injection baseline. A topology relationship alone is not proof of an affected service.
- The LLM rewrites a structured factual summary and has a deterministic fallback. Automated factuality or hallucination scoring has not yet been performed; review LLM-generated text before operational use.
- The dashboard displays saved outputs. It does not currently ingest live telemetry or provide real-time incident detection.
- Raw and processed datasets are not included in this repository. Reproducing training and end-to-end propagation requires obtaining the original dataset and generating the documented intermediate artifacts locally.

## Future Improvements

- Real-time log and metric ingestion.
- Improved incident correlation.
- Richer LLM explanations using raw metric values and log excerpts.
- Production deployment and monitoring.

## Author

**Savyasachin Pandey**

AI Incident Intelligence — An ML-based approach to understanding and analyzing application incidents.
