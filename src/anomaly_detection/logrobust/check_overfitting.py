from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from scipy.sparse import load_npz
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from src.anomaly_detection.logrobust.evaluate_model import (
    CaseSequenceDataset,
    collate_sequences,
    BiLSTMAttention,
    DEVICE,
)


ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "data" / "processed" / "logrobust"
MODEL_FILE = ROOT / "models" / "logrobust" / "best_model.pt"
TRAINING_REPORT = ROOT / "models" / "logrobust" / "training_report.json"

BATCH_SIZE = 2


def evaluate_split(model, split):
    matrix = load_npz(DATA_DIR / f"X_{split}.npz")
    metadata = pd.read_parquet(
        DATA_DIR / f"{split}_metadata.parquet"
    )

    dataset = CaseSequenceDataset(matrix, metadata)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_sequences,
    )

    all_predictions = []
    all_targets = []

    model.eval()

    with torch.no_grad():
        for x, y, lengths, _ in loader:
            x = x.to(DEVICE)

            logits = model(x, lengths)
            predictions = logits.argmax(dim=-1)

            for i, length in enumerate(lengths):
                all_predictions.extend(
                    predictions[i, :length].cpu().numpy()
                )

                all_targets.extend(
                    y[i, :length].cpu().numpy()
                )

    return {
        "windows": len(all_targets),
        "accuracy": accuracy_score(all_targets, all_predictions),
        "precision": precision_score(
            all_targets, all_predictions, zero_division=0
        ),
        "recall": recall_score(
            all_targets, all_predictions, zero_division=0
        ),
        "f1": f1_score(
            all_targets, all_predictions, zero_division=0
        ),
    }


def main():
    checkpoint = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
        weights_only=True,
    )

    model = BiLSTMAttention(
        input_size=checkpoint["input_size"]
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("=" * 65)
    print("LOGROBUST OVERFITTING ANALYSIS")
    print("=" * 65)

    results = {}

    for split in ["train", "validation", "test"]:
        results[split] = evaluate_split(model, split)

    report = json.loads(TRAINING_REPORT.read_text(encoding="utf-8"))

    print("\nPERFORMANCE COMPARISON")
    print("-" * 65)

    print(
        f"{'SPLIT':<15}"
        f"{'WINDOWS':>10}"
        f"{'ACCURACY':>12}"
        f"{'PRECISION':>12}"
        f"{'RECALL':>10}"
        f"{'F1':>10}"
    )

    for split, metrics in results.items():
        print(
            f"{split.upper():<15}"
            f"{metrics['windows']:>10}"
            f"{metrics['accuracy']:>12.4f}"
            f"{metrics['precision']:>12.4f}"
            f"{metrics['recall']:>10.4f}"
            f"{metrics['f1']:>10.4f}"
        )

    train_f1 = results["train"]["f1"]
    val_f1 = results["validation"]["f1"]
    test_f1 = results["test"]["f1"]

    print("\nGENERALIZATION GAPS")
    print("-" * 65)
    print(f"Train - Validation F1 gap: {(train_f1 - val_f1) * 100:.2f} percentage points")
    print(f"Validation - Test F1 gap:  {(val_f1 - test_f1) * 100:.2f} percentage points")
    print(f"Train - Test F1 gap:       {(train_f1 - test_f1) * 100:.2f} percentage points")

    print("\nCHECKPOINT INFORMATION")
    print("-" * 65)
    print("Best epoch:", checkpoint.get("epoch", "Not available"))
    print("Saved validation F1:", checkpoint.get("best_val_f1", "Not available"))

    print("\nINTERPRETATION")
    print("-" * 65)

    gap = train_f1 - val_f1

    if gap > 0.10:
        print("Possible overfitting: training F1 is considerably higher.")
    elif gap > 0.05:
        print("Some overfitting may be present. Investigate the performance gap.")
    else:
        print("No strong overfitting signal from the Train-Validation F1 gap.")

    print("\nNote: Test data is used only for final generalization diagnosis.")
    print("Do not tune the model using test results.")

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()