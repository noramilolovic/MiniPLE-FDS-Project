
import json
from pathlib import Path
import pandas as pd


# Locate the main project folder
ROOT = Path(__file__).resolve().parents[1]


# Paths to all experimental logs
RUNS = {
    "R0": ROOT / "baselines/3b/metrics.jsonl",
    "A": ROOT / "runs/A_warmup10/metrics.jsonl",
    "B": ROOT / "runs/B_lr15/metrics.jsonl",
    "C": ROOT / "runs/C_both/metrics.jsonl",
    "R0_seed1338": ROOT / "runs/control_1338/metrics.jsonl"
}


def load_metrics(file_path):
    records = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                records.append(record)

    return pd.DataFrame(records)


def load_validation(file_path):
    df = load_metrics(file_path)

    validation = df[
        (df["event"] == "validation")
        & (df["full_vocabulary"] == True)
    ].copy()

    validation = validation.sort_values("tokens")

    return validation


if __name__ == "__main__":

    for run_name, file_path in RUNS.items():

        validation = load_validation(file_path)

        print("\nRun:", run_name)
        print("Validation records:", len(validation))

        print(
            validation[
                ["step", "tokens", "loss", "perplexity"]
            ].tail(3).to_string(index=False)
        )
