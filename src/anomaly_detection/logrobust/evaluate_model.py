
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from torch.nn.utils.rnn import (
    pad_sequence,
    pack_padded_sequence,
)
from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "data" / "processed" / "logrobust"
MODEL_FILE = ROOT / "models" / "logrobust" / "best_model.pt"
OUTPUT_DIR = ROOT / "models" / "logrobust"

PREDICTIONS_FILE = OUTPUT_DIR / "test_predictions.csv"
REPORT_FILE = OUTPUT_DIR / "test_evaluation_report.json"

BATCH_SIZE = 2
HIDDEN_SIZE = 64
DROPOUT = 0.3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


class CaseSequenceDataset(Dataset):
    def __init__(self, matrix, metadata):
        self.sequences = []
        self.labels = []
        self.metadata = []

        metadata = metadata.reset_index(drop=True)

        if matrix.shape[0] != len(metadata):
            raise ValueError("Feature and metadata rows do not match.")

        for case_id in metadata["case_id"].drop_duplicates():
            indices = np.flatnonzero(
                metadata["case_id"].to_numpy() == case_id
            )

            case_meta = metadata.iloc[indices]

            indices = indices[
                np.argsort(case_meta["window_start"].to_numpy())
            ]

            x = matrix[indices].toarray().astype(np.float32)
            y = metadata.iloc[indices]["window_label"].to_numpy(
                dtype=np.int64
            ).copy()

            self.sequences.append(torch.from_numpy(x))
            self.labels.append(torch.from_numpy(y))

            self.metadata.append(
                metadata.iloc[indices].reset_index(drop=True)
            )

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        return (
            self.sequences[index],
            self.labels[index],
            self.metadata[index],
        )


def collate_sequences(batch):
    sequences, labels, metadata = zip(*batch)

    lengths = torch.tensor(
        [len(x) for x in sequences],
        dtype=torch.long,
    )

    x_padded = pad_sequence(
        sequences,
        batch_first=True,
    )

    y_padded = pad_sequence(
        labels,
        batch_first=True,
        padding_value=-100,
    )

    return x_padded, y_padded, lengths, metadata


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

        self.attention = nn.Linear(
            HIDDEN_SIZE * 2,
            1,
        )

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

        weights = torch.softmax(scores, dim=1).unsqueeze(-1)

        attended = output * weights

        return self.classifier(attended)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)
    print("Loading untouched test data...")

    test_x = load_npz(DATA_DIR / "X_test.npz")

    test_meta = pd.read_parquet(
        DATA_DIR / "test_metadata.parquet"
    )

    dataset = CaseSequenceDataset(
        test_x,
        test_meta,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_sequences,
    )

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
        weights_only=True,
    )

    if checkpoint["input_size"] != test_x.shape[1]:
        raise ValueError("Model/test feature dimension mismatch.")

    model = BiLSTMAttention(
        input_size=checkpoint["input_size"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    all_predictions = []
    all_targets = []
    prediction_rows = []

    print("Running test predictions...")

    with torch.no_grad():
        for x, y, lengths, metadata_batch in loader:
            x = x.to(DEVICE)

            logits = model(x, lengths)

            probabilities = torch.softmax(
                logits,
                dim=-1,
            )

            predictions = logits.argmax(dim=-1)

            for i, length in enumerate(lengths):
                length = int(length)

                pred = predictions[i, :length].cpu().numpy()
                actual = y[i, :length].numpy()
                confidence = (
                    probabilities[i, :length, 1]
                    .cpu()
                    .numpy()
                )

                meta = metadata_batch[i]

                all_predictions.extend(pred.tolist())
                all_targets.extend(actual.tolist())

                for j in range(length):
                    prediction_rows.append({
                        "case_id": meta.iloc[j]["case_id"],
                        "target_service": meta.iloc[j]["target_service"],
                        "fault_type": meta.iloc[j]["fault_type"],
                        "window_start": int(meta.iloc[j]["window_start"]),
                        "actual_label": int(actual[j]),
                        "predicted_label": int(pred[j]),
                        "anomaly_probability": float(confidence[j]),
                    })

    y_true = np.array(all_targets)
    y_pred = np.array(all_predictions)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    report = {
        "model": "BiLSTM + Attention",
        "evaluation_split": "test",
        "test_cases": len(dataset),
        "test_windows": len(y_true),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "false_positive_rate": float(fpr),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["normal", "anomalous"],
            output_dict=True,
            zero_division=0,
        ),
    }

    pd.DataFrame(prediction_rows).to_csv(
        PREDICTIONS_FILE,
        index=False,
    )

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\nFINAL TEST RESULTS")
    print("------------------")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"FPR:       {fpr:.4f}")

    print("\nCONFUSION MATRIX")
    print(cm)

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["normal", "anomalous"],
            zero_division=0,
        )
    )

    print("Predictions:", PREDICTIONS_FILE)
    print("Report:", REPORT_FILE)
    print("\nPASS: Test set evaluated independently.")


if __name__ == "__main__":
    main()
