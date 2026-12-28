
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

STYLES = {
    "R0": "-",
    "A": "--",
    "B": "-",
    "C": "--"
}


# Read the actual learning rates from the logs
all_results = []
configurations = []

for run in LABELS:

    records = []

    with open(RUNS[run], "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            if record["event"] == "start":

                args = record["args"]
                schedule = record["schedule"]

                configurations.append({
                    "run": run,
                    "seed": args["seed"],
                    "adamw_peak_lr": args["lr"],
                    "muon_peak_lr": args["muon_lr"],
                    "warmup_steps": schedule["warmup_steps"],
                    "warmup_tokens": schedule["warmup_scheduled_tokens"],
                    "total_steps": schedule["total_steps"],
                    "total_tokens": schedule["total_scheduled_tokens"],
                    "data_fingerprint": schedule["data_fingerprint"]
                })

            elif record["event"] == "train":

                records.append({
                    "run": run,
                    "step": record["step"],
                    "tokens": record["tokens"],
                    "adamw_lr": record["lr"],
                    "muon_lr": record["muon_lr"]
                })

    df = pd.DataFrame(records)
    df = df.sort_values("step")

    df["tokens_billions"] = df["tokens"] / 1e9

    all_results.append(df)


results = pd.concat(all_results, ignore_index=True)
config_df = pd.DataFrame(configurations)


# Save the underlying data
results.to_csv(
    TABLES / "learning_rate_curves.csv",
    index=False
)

config_df.to_csv(
    TABLES / "experiment_configurations.csv",
    index=False
)


# Create the comparison figure
fig, axes = plt.subplots(2, 2, figsize=(14, 9))


for row, optimizer in enumerate(["adamw_lr", "muon_lr"]):

    for col in range(2):

        ax = axes[row, col]

        for run in LABELS:

            df = results[results["run"] == run]

            ax.plot(
                df["tokens_billions"],
                df[optimizer],
                label=LABELS[run],
                color=COLORS[run],
                linestyle=STYLES[run],
                linewidth=2
            )

        ax.set_xlabel("Consumed training tokens (billions)")
        ax.set_ylabel("Learning rate")
        ax.grid(alpha=0.2)

        ax.ticklabel_format(
            axis="y",
            style="sci",
            scilimits=(0, 0)
        )

        ax.axvline(
            10158080 / 1e9,
            color="gray",
            linestyle=":",
            alpha=0.6
        )

        ax.axvline(
            300154880 / 1e9,
            color="purple",
            linestyle=":",
            alpha=0.6
        )

        if col == 0:

            ax.axvline(
                2099937280 / 1e9,
                color="gray",
                linestyle="-.",
                alpha=0.8
            )

            ax.set_xlim(0, 3.02)

        else:

            ax.set_xlim(0, 0.35)


axes[0, 0].set_title("AdamW - Full schedule")
axes[0, 1].set_title("AdamW - Warmup zoom")

axes[1, 0].set_title("Muon - Full schedule")
axes[1, 1].set_title("Muon - Warmup zoom")


handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=4,
    frameon=False
)

fig.suptitle(
    "MiniPLE Track A: Recorded Learning Rate Schedules",
    fontsize=15,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0.06, 1, 0.95])


# Save figures
fig.savefig(
    FIGURES / "learning_rate_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES / "learning_rate_comparison.svg",
    bbox_inches="tight"
)


# Print configuration summary
print("\nExperiment configurations:\n")

print(
    config_df.drop(columns=["data_fingerprint"])
    .to_string(index=False)
)

print("\nRecorded learning rate summary:\n")

print(
    results.groupby("run")[["adamw_lr", "muon_lr"]]
    .agg(["min", "max"])
)

print("\nLearning rate plots created successfully.")
print("Total training records:", len(results))

plt.show()
