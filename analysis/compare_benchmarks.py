
import json
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

FIGURES = ROOT / "analysis" / "figures"
TABLES = ROOT / "analysis" / "tables"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


# Evaluation files
RUNS = {
    "R0": ROOT / "baselines/3b/evaluation.json",
    "A": ROOT / "runs/A_warmup10/evaluation.json",
    "B": ROOT / "runs/B_lr15/evaluation.json",
    "C": ROOT / "runs/C_both/evaluation.json"
}


LABELS = {
    "R0": "R0 - Control",
    "A": "A - Longer warmup",
    "B": "B - Higher peak LR",
    "C": "C - Both changes"
}


COLORS = {
    "R0": "#555555",
    "A": "#E69F00",
    "B": "#009E73",
    "C": "#0072B2"
}


# Benchmark metrics specified by the assignment
TASKS = {
    "hellaswag": ("HellaSwag", "acc_norm"),
    "piqa": ("PIQA", "acc"),
    "arc_easy": ("ARC-Easy", "acc"),
    "arc_challenge": ("ARC-Challenge", "acc_norm")
}

EXPECTED_SAMPLES = {
    "hellaswag": 10042,
    "piqa": 1838,
    "arc_easy": 2376,
    "arc_challenge": 1172
}


records = []
reference_revisions = None


# Read evaluation files
for run, path in RUNS.items():

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    # Check evaluation conditions
    assert data["step"] == 18310, f"{run}: Wrong checkpoint step"
    assert data["zero_shot"] is True
    assert data["limit"] is None
    assert data["truncated_requests"] == 0

    if reference_revisions is None:
        reference_revisions = data["dataset_revisions"]
    else:
        assert data["dataset_revisions"] == reference_revisions

    for task, (name, metric) in TASKS.items():

        result = data["results"][task]

        accuracy = result[f"{metric},none"]
        stderr = result[f"{metric}_stderr,none"]

        samples = result.get("sample_len")

        if samples is not None:
            assert samples == EXPECTED_SAMPLES[task]

        records.append({
            "run": run,
            "benchmark": name,
            "metric": metric,
            "accuracy": accuracy,
            "standard_error": stderr,
            "accuracy_percent": accuracy * 100,
            "stderr_percent": stderr * 100,
            "samples": samples
        })


df = pd.DataFrame(records)


# Calculate differences relative to the control
baseline = df[df["run"] == "R0"].set_index(
    "benchmark"
)["accuracy_percent"]

df["change_vs_control_pp"] = (
    df["accuracy_percent"]
    - df["benchmark"].map(baseline)
)


# Save complete benchmark data
df.to_csv(
    TABLES / "benchmark_results.csv",
    index=False
)


# Create accuracy comparison table
comparison = df.pivot(
    index="benchmark",
    columns="run",
    values="accuracy_percent"
)

comparison = comparison.reindex(
    ["HellaSwag", "PIQA", "ARC-Easy", "ARC-Challenge"]
)

comparison = comparison[["R0", "A", "B", "C"]]

comparison.to_csv(
    TABLES / "benchmark_comparison.csv"
)


# Create grouped bar chart
benchmarks = comparison.index.tolist()

x = np.arange(len(benchmarks))

width = 0.19

fig, ax = plt.subplots(figsize=(12, 6))


for i, run in enumerate(RUNS):

    subset = df[df["run"] == run].set_index(
        "benchmark"
    ).loc[benchmarks]

    positions = x + (i - 1.5) * width

    ax.bar(
        positions,
        subset["accuracy_percent"],
        width=width,
        yerr=subset["stderr_percent"],
        capsize=3,
        color=COLORS[run],
        label=LABELS[run],
        error_kw={"elinewidth": 1}
    )


ax.set_xticks(x)
ax.set_xticklabels(benchmarks)

ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 75)

ax.set_title(
    "MiniPLE Track A: Zero-shot Benchmark Comparison",
    fontsize=15,
    fontweight="bold"
)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.10),
    ncol=4,
    frameon=False
)

fig.text(
    0.5, 0.02,
    "Error bars represent ±1 reported standard error.",
    ha="center",
    fontsize=10
)

fig.tight_layout(rect=[0, 0.06, 1, 1])


fig.savefig(
    FIGURES / "benchmark_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES / "benchmark_comparison.svg",
    bbox_inches="tight"
)


# Print results
print("\nBenchmark accuracy (%):\n")
print(comparison.round(4))

print("\nDifferences relative to control (percentage points):\n")

differences = df.pivot(
    index="benchmark",
    columns="run",
    values="change_vs_control_pp"
)

print(differences[["R0", "A", "B", "C"]].round(4))

print("\nTotal benchmark measurements:", len(df))

print("\nBenchmark comparison created successfully.")

plt.show()
