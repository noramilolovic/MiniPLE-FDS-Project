
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

FIGURES = ROOT / "analysis" / "figures"
TABLES = ROOT / "analysis" / "tables"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


# 1. Read JSON files

def read_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# 2. Load official evaluation results

baseline = read_json(
    ROOT / "baselines/3b/reference.json"
)

run_a = read_json(
    ROOT / "runs/A_warmup10/eval_loss.json"
)

run_b = read_json(
    ROOT / "runs/B_lr15/eval_loss.json"
)

run_c = read_json(
    ROOT / "runs/C_both/eval_loss.json"
)


# 3. Read the second control seed

def read_final_validation(path):
    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            if (
                record.get("event") == "validation"
                and record.get("full_vocabulary") is True
            ):
                records.append(record)

    return max(records, key=lambda record: record["step"])


control_1338 = read_final_validation(
    ROOT / "runs/control_1338/metrics.jsonl"
)


# 4. Check the training budget

expected_tokens = 2999910400

for result in [baseline, run_a, run_b, run_c]:
    assert result["training_tokens"] == expected_tokens

assert control_1338["tokens"] == expected_tokens


# 5. Calculate seed variability

baseline_ce = baseline["loss"]
seed_1338_ce = control_1338["loss"]

delta = abs(baseline_ce - seed_1338_ce)

print("Baseline seed 1337:", baseline_ce)
print("Baseline seed 1338:", seed_1338_ce)
print("Observed seed difference:", delta)


# 6. Build the ablation results table

results = [
    ["R0", "Control", 62, 0.0006, 0.0008,
     baseline["loss"], baseline["perplexity"]],

    ["A", "Longer warmup", 1832, 0.0006, 0.0008,
     run_a["loss"], run_a["perplexity"]],

    ["B", "Higher peak LR", 62, 0.0009, 0.0012,
     run_b["loss"], run_b["perplexity"]],

    ["C", "Both changes", 1832, 0.0009, 0.0012,
     run_c["loss"], run_c["perplexity"]]
]

df = pd.DataFrame(
    results,
    columns=[
        "run",
        "configuration",
        "warmup_updates",
        "adamw_peak_lr",
        "muon_peak_lr",
        "final_ce",
        "perplexity"
    ]
)

df["improvement"] = baseline_ce - df["final_ce"]

df["improvement_percent"] = (
    df["improvement"] / baseline_ce * 100
)

df["improvement_over_delta"] = (
    df["improvement"] / delta
)

df.to_csv(
    TABLES / "ablation_results.csv",
    index=False
)

print("\nABLATION RESULTS")
print(df.to_string(index=False))


# 7. Calculate individual and interaction effects

r0 = baseline["loss"]
a = run_a["loss"]
b = run_b["loss"]
c = run_c["loss"]

effects = {
    "Warmup effect at default LR": a - r0,
    "Warmup effect at higher LR": c - b,
    "LR effect at short warmup": b - r0,
    "LR effect at long warmup": c - a,
    "Interaction effect": c - a - b + r0
}

effects_df = pd.DataFrame(
    list(effects.items()),
    columns=["effect", "ce_change"]
)

effects_df.to_csv(
    TABLES / "factorial_effects.csv",
    index=False
)

print("\nFACTORIAL EFFECTS")
print(effects_df.to_string(index=False))


# 8. Plot improvement relative to baseline

plot_df = df[df["run"] != "R0"]

colors = ["#E69F00", "#009E73", "#0072B2"]

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    plot_df["run"],
    plot_df["improvement"],
    color=colors,
    width=0.55
)

ax.axhline(0, color="black", linewidth=1)

ax.axhspan(
    -delta,
    delta,
    color="gray",
    alpha=0.15,
    label="Observed control seed difference (±delta)"
)

ax.bar_label(
    bars,
    fmt="%+.6f",
    padding=5
)

ax.set_xticks(
    [0, 1, 2],
    ["A - Warmup", "B - Higher LR", "C - Both"]
)

ax.set_ylabel("CE improvement relative to control")
ax.set_title(
    "MiniPLE Track A: Final Validation CE Improvement",
    fontweight="bold"
)

ax.set_ylim(-0.013, 0.013)
ax.grid(axis="y", alpha=0.2)
ax.legend()

plt.tight_layout()

fig.savefig(
    FIGURES / "ablation_improvement.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES / "ablation_improvement.svg",
    bbox_inches="tight"
)

print("\nAblation analysis completed successfully.")

plt.show()
