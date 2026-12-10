
from pathlib import Path
import json
import random

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from scipy.sparse import load_npz
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "processed" / "logrobust"
MODEL_DIR = ROOT / "models" / "logrobust"

MODEL_FILE = MODEL_DIR / "best_model.pt"
REPORT_FILE = MODEL_DIR / "training_report.json"

SEED = 42
BATCH_SIZE = 2
EPOCHS = 20
LEARNING_RATE = 0.001
HIDDEN_SIZE = 64
DROPOUT = 0.3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


class CaseSequenceDataset(Dataset):
    def __init__(self, matrix, metadata):
        self.sequences = []
        self.labels = []

        if matrix.shape[0] != len(metadata):
            raise ValueError("Feature and metadata row counts do not match.")

        metadata = metadata.reset_index(drop=True)

        for case_id in metadata["case_id"].drop_duplicates():
            indices = np.flatnonzero(
                metadata["case_id"].to_numpy() == case_id
            )

            case_metadata = metadata.iloc[indices]

            # Ensure chronological order
            indices = indices[
                np.argsort(case_metadata["window_start"].to_numpy())
            ]

            x = matrix[indices].toarray().astype(np.float32)
            y = metadata.iloc[indices]["window_label"].to_numpy(
                dtype=np.int64
            )

            if len(x) == 0:
                continue

            self.sequences.append(torch.from_numpy(x))
            self.labels.append(torch.from_numpy(y))

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        return self.sequences[index], self.labels[index]


def collate_sequences(batch):
    sequences, labels = zip(*batch)

    lengths = torch.tensor(
        [len(x) for x in sequences],
        dtype=torch.long
    )

    x_padded = pad_sequence(
        sequences,
        batch_first=True
    )

    y_padded = pad_sequence(
        labels,
        batch_first=True,
        padding_value=-100
    )

    return x_padded, y_padded, lengths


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
            1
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


def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    predictions = []
    targets = []

    with torch.no_grad():
        for x, y, lengths in loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            logits = model(x, lengths)

            loss = criterion(
                logits.reshape(-1, 2),
                y.reshape(-1),
            )

            total_loss += loss.item()

            pred = logits.argmax(dim=-1)

            for i, length in enumerate(lengths):
                predictions.extend(
                    pred[i, :length].cpu().numpy().tolist()
                )
                targets.extend(
                    y[i, :length].cpu().numpy().tolist()
                )

    score = f1_score(
        targets,
        predictions,
        zero_division=0,
    )

    return total_loss / max(1, len(loader)), score


def main():
    set_seed()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)
    print("Loading TF-IDF matrices and metadata...")

    train_x = load_npz(DATA_DIR / "X_train.npz")
    val_x = load_npz(DATA_DIR / "X_validation.npz")

    train_meta = pd.read_parquet(
        DATA_DIR / "train_metadata.parquet"
    )

    val_meta = pd.read_parquet(
        DATA_DIR / "validation_metadata.parquet"
    )

    vectorizer = joblib.load(
        DATA_DIR / "tfidf_vectorizer.joblib"
    )

    if train_x.shape[1] != len(vectorizer.vocabulary_):
        raise ValueError("TF-IDF vocabulary dimension mismatch.")

    if val_x.shape[1] != train_x.shape[1]:
        raise ValueError("Train/validation feature dimensions mismatch.")

    train_dataset = CaseSequenceDataset(
        train_x,
        train_meta
    )

    val_dataset = CaseSequenceDataset(
        val_x,
        val_meta
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_sequences,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_sequences,
    )

    print("Train cases:", len(train_dataset))
    print("Validation cases:", len(val_dataset))

    model = BiLSTMAttention(
        input_size=train_x.shape[1]
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        ignore_index=-100
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_val_f1 = -1.0
    history = []

    print("\nStarting model training...\n")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0

        for x, y, lengths in train_loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()

            logits = model(x, lengths)

            loss = criterion(
                logits.reshape(-1, 2),
                y.reshape(-1),
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            train_loss += loss.item()

        train_loss /= max(1, len(train_loader))

        val_loss, val_f1 = evaluate(
            model,
            val_loader,
            criterion,
        )

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_f1": val_f1,
        }

        history.append(record)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val F1: {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_size": train_x.shape[1],
                    "hidden_size": HIDDEN_SIZE,
                    "best_validation_f1": best_val_f1,
                    "epoch": epoch,
                },
                MODEL_FILE,
            )

    report = {
        "architecture": "BiLSTM + Attention",
        "seed": SEED,
        "device": str(DEVICE),
        "epochs": EPOCHS,
        "best_validation_f1": best_val_f1,
        "best_model": MODEL_FILE.relative_to(ROOT).as_posix(),
        "history": history,
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\nTRAINING COMPLETE")
    print("Best validation F1:", round(best_val_f1, 4))
    print("Model saved:", MODEL_FILE)
    print("Report saved:", REPORT_FILE)


if __name__ == "__main__":
    main()
