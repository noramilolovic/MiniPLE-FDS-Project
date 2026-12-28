import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

FIGURES = ROOT / "analysis" / "figures"
TABLES = ROOT / "analysis" / "tables"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

RUNS = {
    "R0 - Supplied control": "baselines/3b/metrics.jsonl",
    "R0 - Seed 1338": "runs/control_1338/metrics.jsonl",
    "A - Longer warmup": "runs/A_warmup10/metrics.jsonl",
    "B - Higher peak LR": "runs/B_lr15/metrics.jsonl",
    "C - Both changes": "runs/C_both/metrics.jsonl",
}

COLORS = {
    "R0 - Supplied control": "#555555",
    "R0 - Seed 1338": "#999999",
    "A - Longer warmup": "#E69F00",
    "B - Higher peak LR": "#009E73",
    "C - Both changes": "#0072B2",
}

TARGET = 3.0082439556717873

all_data = []

for run, path in RUNS.items():

    with open(ROOT / path, encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    starts = [
        r for r in records
        if r.get("event") == "start"
    ]

    if len(starts) != 1 or starts[0].get("resume") is not None:
        raise ValueError(f"{run}: Check restart timing manually")

    start_time = starts[0]["time_unix"]

    for record in records:

        if (
            record.get("event") == "validation"
            and record.get("full_vocabulary") is True
        ):

            elapsed_hours = (
                record["time_unix"] - start_time
            ) / 3600

            all_data.append({
                "run": run,
                "step": record["step"],
                "tokens": record["tokens"],
                "elapsed_hours": elapsed_hours,
                "validation_ce": record["loss"],
            })

df = pd.DataFrame(all_data)

df.to_csv(
    TABLES / "validation_time_curves.csv",
    index=False
)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

for run in RUNS:

    data = df[df["run"] == run].sort_values("step")

    style = "--" if run == "R0 - Seed 1338" else "-"

    for ax in axes:
        ax.plot(
            data["elapsed_hours"],
            data["validation_ce"],
            label=run,
            color=COLORS[run],
            linestyle=style,
            linewidth=2
        )

axes[0].set_title("Full training trajectory")
axes[1].set_title("Final training stage")

axes[1].set_xlim(9, df["elapsed_hours"].max() + 0.2)
axes[1].set_ylim(2.99, 3.20)

for ax in axes:

    ax.axhline(
        TARGET,
        color="black",
        linestyle=":",
        label="Baseline final CE"
    )

    ax.set_xlabel("Elapsed time from trainer start (hours)")
    ax.set_ylabel("Full-vocabulary validation CE")
    ax.grid(alpha=0.2)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 0.065)
)

fig.suptitle(
    "MiniPLE Track A: Validation CE versus Elapsed Time",
    fontsize=16,
    fontweight="bold"
)

fig.text(
    0.5,
    0.025,
    "Descriptive timings only; hardware and runtime conditions are not matched.",
    ha="center",
    fontsize=10
)

fig.tight_layout(rect=[0, 0.16, 1, 0.93])

fig.savefig(
    FIGURES / "validation_time_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES / "validation_time_comparison.svg",
    bbox_inches="tight"
)

print("\nFINAL VALIDATION TIMINGS\n")

print(
    df.sort_values("step")
    .groupby("run")
    .tail(1)
    [["run", "elapsed_hours", "validation_ce"]]
    .to_string(index=False)
)

print("\nValidation time plot saved successfully.")

plt.show()