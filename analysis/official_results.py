from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "analysis" / "tables"

# Fixed experimental settings
TOTAL_PARAMETERS = 146496016
TOKEN_BUDGET = 2999910400

# Load existing analysis tables
ablation = pd.read_csv(
    TABLES / "ablation_results.csv"
)

ledger = pd.read_csv(
    TABLES / "compute_ledger.csv"
)

crossing = pd.read_csv(
    TABLES / "target_crossing.csv"
)

# Standardize run names
run_names = {
    "R0 - Supplied control": "R0",
    "R0 - Seed 1338": "R0_seed1338",
    "A - Longer warmup": "A",
    "B - Higher peak LR": "B",
    "C - Both changes": "C"
}

crossing["run"] = crossing["run"].replace(run_names)

# Locations of training logs
log_paths = {
    "R0": ROOT / "baselines/3b/train.log",
    "R0_seed1338": ROOT / "runs/control_1338/train.log",
    "A": ROOT / "runs/A_warmup10/train.log",
    "B": ROOT / "runs/B_lr15/train.log",
    "C": ROOT / "runs/C_both/train.log"
}


# Extract maximum recorded peak GPU memory
def extract_peak_memory(path):

    if not path.exists():
        return None

    content = path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    matches = re.findall(
        r"peak\s+(\d+(?:\.\d+)?)\s+GiB",
        content
    )

    if not matches:
        return None

    values = [float(value) for value in matches]

    return max(values)


# Experiment descriptions
configurations = {
    "R0": "Supplied control",
    "R0_seed1338": "Control replication",
    "A": "Longer warmup",
    "B": "Higher peak LR",
    "C": "Both changes"
}

baseline_ce = ablation.loc[
    ablation["run"] == "R0", "final_ce"
].iloc[0]

results = []

for _, row in ledger.iterrows():

    run = row["run"]

    cross = crossing.loc[
        crossing["run"] == run
    ].iloc[0]

    official = ablation.loc[
        ablation["run"] == run
    ]

    # Use official frozen evaluation when available.
    # Otherwise use final trainer validation CE.
    if not official.empty:

        final_ce = official.iloc[0]["final_ce"]
        perplexity = official.iloc[0]["perplexity"]

        if run == "R0":
            ce_source = "Supplied frozen evaluation"
        else:
            ce_source = "Post-training frozen evaluation"

    else:

        final_ce = row["final_trainer_ce"]
        perplexity = row["perplexity"]

        ce_source = "Final trainer validation"

    improvement = baseline_ce - final_ce

    peak_memory = extract_peak_memory(
        log_paths[run]
    )

    results.append({
        "run": run,
        "configuration": configurations[run],
        "seed": row["seed"],
        "total_parameters": TOTAL_PARAMETERS,
        "training_tokens": row["training_tokens"],
        "completed_updates": row["completed_updates"],
        "warmup_updates": row["warmup_updates"],
        "adamw_peak_lr": row["adamw_peak_lr"],
        "muon_peak_lr": row["muon_peak_lr"],
        "final_ce": final_ce,
        "ce_source": ce_source,
        "perplexity": perplexity,
        "ce_improvement": improvement,
        "ce_improvement_percent": (
            improvement / baseline_ce * 100
        ),
        "target_reached": cross["target_reached"],
        "crossing_step": cross["crossing_step"],
        "crossing_tokens": cross["crossing_tokens"],
        "crossing_ce": cross["crossing_ce"],
        "observed_time_to_target_hours": (
            cross["crossing_elapsed_hours"]
        ),
        "training_elapsed_hours": row["elapsed_hours"],
        "peak_logged_memory_gib": peak_memory,
        "gpu_model": row["gpu_model"],
        "billed_gpu_hours": row["billed_gpu_hours"],
        "actual_cost_usd": row["actual_cost_usd"],
        "provided_baseline": row["provided_baseline"]
    })


results_df = pd.DataFrame(results)

# Save consolidated table
output = TABLES / "official_results.csv"

results_df.to_csv(output, index=False)

# Print important results
print("\nOFFICIAL EXPERIMENT RESULTS\n")

display_columns = [
    "run",
    "seed",
    "final_ce",
    "perplexity",
    "ce_improvement",
    "target_reached",
    "training_elapsed_hours",
    "peak_logged_memory_gib"
]

print(
    results_df[display_columns]
    .round(6)
    .to_string(index=False)
)

print("\nBest-performing experimental configuration:")

candidates = results_df[
    results_df["run"].isin(["A", "B", "C"])
]

best = candidates.loc[
    candidates["final_ce"].idxmin()
]

print("Run:", best["run"])
print("Configuration:", best["configuration"])
print("Final CE:", best["final_ce"])
print("CE improvement:", best["ce_improvement"])

print("\nOfficial results table saved:")
print(output)