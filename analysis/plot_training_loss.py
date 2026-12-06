
import json
import pandas as pd
import matplotlib.pyplot as plt

from load_metrics import ROOT, RUNS


FIGURES = ROOT / "analysis" / "figures"
TABLES = ROOT / "analysis" / "tables"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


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


# Extract training records
records = []

for run in LABELS:

    with open(RUNS[run], "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            if record["event"] != "train":
                continue

            records.append({
                "run": run,
                "step": record["step"],
                "tokens": record["tokens"],
                "loss": record["loss"],
                "stage": record["stage"],
                "candidate_min": record["candidate_min"],
                "candidate_max": record["candidate_max"]
            })


df = pd.DataFrame(records)

df = df.sort_values(["run", "step"])

df["tokens_billions"] = df["tokens"] / 1e9


# Save all raw training records
df.to_csv(
    TABLES / "training_loss_curves.csv",
    index=False
)


# Exclude records that average different candidate counts
clean_df = df[
    df["candidate_min"] == df["candidate_max"]
].copy()

mixed_df = df[
    df["candidate_min"] != df["candidate_max"]
]

mixed_df.to_csv(
    TABLES / "mixed_candidate_records.csv",
    index=False
)


# Define the three training objectives
regimes = {
    10240: "Sampled softmax - 10,240 candidates",
    14336: "Sampled softmax - 14,336 candidates",
    32768: "Full softmax - 32,768 candidates"
}


# Create one graph per objective
fig, axes = plt.subplots(
    1, 3,
    figsize=(17, 5.5)
)


for ax, (candidates, title) in zip(axes, regimes.items()):

    for run in LABELS:

        subset = clean_df[
            (clean_df["run"] == run) &
            (clean_df["candidate_max"] == candidates)
        ]

        ax.plot(
            subset["tokens_billions"],
            subset["loss"],
            color=COLORS[run],
            label=LABELS[run],
            linewidth=1.3,
            alpha=0.85
        )

    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Consumed training tokens (billions)")
    ax.set_ylabel("Training loss")
    ax.grid(alpha=0.2)

    # Mark the data mixture boundary where applicable
    if candidates == 10240:

        ax.axvline(
            1499955200 / 1e9,
            color="gray",
            linestyle=":",
            label="Data mixture begins"
        )

        ax.set_xlim(0, 1.72)

    elif candidates == 14336:

        ax.set_xlim(1.70, 2.11)

    else:

        ax.set_xlim(2.09, 3.02)


handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=5,
    frameon=False
)

fig.suptitle(
    "MiniPLE Track A: Training Loss by Objective",
    fontsize=15,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0.10, 1, 0.93])


# Save the figures
fig.savefig(
    FIGURES / "training_loss_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES / "training_loss_comparison.svg",
    bbox_inches="tight"
)


# Print verification information
print("\nTraining records per run and candidate count:\n")

print(
    clean_df.groupby(
        ["run", "candidate_max"]
    ).size().unstack(fill_value=0)
)

print("\nTotal training records:", len(df))

print(
    "Mixed-candidate records excluded from plots:",
    len(mixed_df)
)

print("\nTraining loss plots created successfully.")

plt.show()
