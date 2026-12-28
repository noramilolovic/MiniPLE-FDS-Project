
import matplotlib.pyplot as plt
import pandas as pd

from load_metrics import ROOT, RUNS, load_validation


# Create folders for our results
FIGURES = ROOT / "analysis" / "figures"
TABLES = ROOT / "analysis" / "tables"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


# Names and colours for each experiment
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


# Store validation measurements
all_results = []

for run in LABELS:

    df = load_validation(RUNS[run])

    df = df[["step", "tokens", "loss", "perplexity"]].copy()

    df["run"] = run
    df["tokens_billions"] = df["tokens"] / 1e9

    all_results.append(df)


results = pd.concat(all_results, ignore_index=True)


# Save the underlying plot data
results.to_csv(
    TABLES / "validation_curves.csv",
    index=False
)


# Baseline final validation target
baseline_ce = results[
    results["run"] == "R0"
].iloc[-1]["loss"]


# Schedule boundaries in billions of tokens
short_warmup = 10158080 / 1e9
long_warmup = 300154880 / 1e9
mix_start = 1499955200 / 1e9
cooldown_start = 2099937280 / 1e9


# Create full training plot and final-stage zoom
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax in axes:

    for run in LABELS:

        df = results[results["run"] == run]

        ax.plot(
            df["tokens_billions"],
            df["loss"],
            label=LABELS[run],
            color=COLORS[run],
            linewidth=2
        )

    # Baseline target
    ax.axhline(
        baseline_ce,
        color="black",
        linestyle="--",
        linewidth=1,
        label="Baseline final CE"
    )

    # Shared data and schedule boundaries
    ax.axvline(
        mix_start,
        color="gray",
        linestyle=":",
        alpha=0.8
    )

    ax.axvline(
        cooldown_start,
        color="gray",
        linestyle="-.",
        alpha=0.8
    )

    ax.set_xlabel("Consumed training tokens (billions)")
    ax.set_ylabel("Full-vocabulary validation CE")
    ax.grid(alpha=0.2)


# Mark warmup boundaries on the full plot
axes[0].axvline(
    short_warmup,
    color="gray",
    linestyle=":",
    alpha=0.6
)

axes[0].axvline(
    long_warmup,
    color="purple",
    linestyle=":",
    alpha=0.6
)

axes[0].set_title("Full training trajectory")
axes[0].set_xlim(0, 3.02)

axes[0].text(
    short_warmup + 0.02, 0.98, "Short warmup end",
    transform=axes[0].get_xaxis_transform(),
    rotation=90, va="top", fontsize=8
)

axes[0].text(
    long_warmup + 0.02, 0.98, "Long warmup end",
    transform=axes[0].get_xaxis_transform(),
    rotation=90, va="top", fontsize=8
)

axes[0].text(
    mix_start + 0.02, 0.98, "Data mixture begins",
    transform=axes[0].get_xaxis_transform(),
    rotation=90, va="top", fontsize=8
)

axes[0].text(
    cooldown_start + 0.02, 0.98, "Cooldown begins",
    transform=axes[0].get_xaxis_transform(),
    rotation=90, va="top", fontsize=8
)


# Zoom into the last 500 million tokens
axes[1].set_title("Final training stage")
axes[1].set_xlim(2.5, 3.02)

final_stage = results[
    results["tokens_billions"] >= 2.5
]

axes[1].set_ylim(
    final_stage["loss"].min() - 0.005,
    final_stage["loss"].max() + 0.005
)


# Shared legend
handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=5,
    frameon=False
)

fig.suptitle(
    "MiniPLE Track A: Learning Rate and Warmup Ablation",
    fontsize=15,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0.09, 1, 0.93])


# Save publication-quality figures
fig.savefig(
    FIGURES / "validation_ce_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES / "validation_ce_comparison.svg",
    bbox_inches="tight"
)

print("Validation comparison plot created successfully.")
print("Figures saved in:", FIGURES)
print("Underlying data saved in:", TABLES)
print("Total validation measurements:", len(results))

plt.show()
