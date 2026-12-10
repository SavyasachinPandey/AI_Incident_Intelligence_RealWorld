\# AI Incident Intelligence



An ML-based system for detecting anomalies in application logs, identifying root causes, analyzing failure propagation, and generating incident explanations.



\## Overview



AI Incident Intelligence is designed to help understand application failures by analyzing operational data and presenting incident insights through a dashboard.



\## Key Modules



1\. \*\*Log Anomaly Detection\*\*

&#x20;  - BiLSTM with Attention-based model.

&#x20;  - Detects anomalous patterns in application logs.



2\. \*\*Root Cause Analysis (RCA)\*\*

&#x20;  - Balanced Logistic Regression.

&#x20;  - Uses logs, metrics, and traces as evidence.

&#x20;  - Predicts the likely fault type and target service.



3\. \*\*Failure Propagation Analysis\*\*

&#x20;  - Evidence-based propagation engine.

&#x20;  - Identifies potentially affected downstream services.



4\. \*\*LLM Incident Explanation\*\*

&#x20;  - Generates structured incident explanations from analysis results.



5\. \*\*Interactive Dashboard\*\*

&#x20;  - Streamlit-based dashboard.

&#x20;  - Presents anomaly, RCA, propagation, and explanation results.



\## Architecture



```text

Application Logs

&#x20;      |

&#x20;      v

Log Anomaly Detection

(BiLSTM + Attention)

&#x20;      |

&#x20;      v

Logs + Metrics + Traces

&#x20;      |

&#x20;      v

Root Cause Analysis

(Balanced Logistic Regression)

&#x20;      |

&#x20;      v

Failure Propagation Analysis

&#x20;      |

&#x20;      v

Incident Explanation

&#x20;      |

&#x20;      v

Streamlit Dashboard

```



\## Technology Stack



\- Python

\- PyTorch

\- Scikit-learn

\- Pandas

\- NumPy

\- Streamlit

\- Parquet



\## Project Structure



```text

AI\_Incident\_Intelligence\_RealWorld/

│

├── dashboard/

│   └── app.py

│

├── data/

│   └── splits/

│       └── case\_splits.csv

│

├── models/

│   └── logrobust/

│

├── outputs/

│   ├── models/

│   │   └── rca\_balanced/

│   └── reports/

│

├── src/

│   ├── anomaly\_detection/

│   │   └── logrobust/

│   ├── dataset/

│   ├── llm/

│   ├── preprocessing/

│   ├── propagation/

│   └── rca/

│

└── .gitignore

```



\## Installation



Clone the repository:



```bash

git clone https://github.com/SavyasachinPandey/AI\_Incident\_Intelligence\_RealWorld.git

cd AI\_Incident\_Intelligence\_RealWorld

```



Create and activate a virtual environment:



```bash

python -m venv .venv

```



Windows:



```cmd

.venv\\Scripts\\activate

```



Install dependencies:



```bash

pip install torch pandas numpy scikit-learn streamlit pyarrow

```



\## Run Dashboard



```bash

streamlit run dashboard/app.py

```



\## Models and Evaluation



The repository includes trained model artifacts and evaluation reports for:



\- Log anomaly detection

\- Root cause fault-type prediction

\- Root cause target-service prediction

\- Failure propagation analysis



\## Dataset



The raw and processed datasets are excluded from this GitHub repository because of their size. The dataset split metadata and selected evaluation artifacts are included.



\## Future Improvements



\- Real-time log and metric ingestion.

\- Improved incident correlation.

\- Enhanced LLM-based explanations.

\- Production deployment and monitoring.



\## Author



\*\*Savyasachin Pandey\*\*



AI Incident Intelligence — An ML-based approach to understanding and analyzing application incidents.



