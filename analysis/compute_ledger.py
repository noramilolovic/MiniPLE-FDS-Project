
import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "analysis" / "tables"

TABLES.mkdir(parents=True, exist_ok=True)

runs = {
    "R0": "baselines/3b/metrics.jsonl",
    "R0_seed1338": "runs/control_1338/metrics.jsonl",
    "A": "runs/A_warmup10/metrics.jsonl",
    "B": "runs/B_lr15/metrics.jsonl",
    "C": "runs/C_both/metrics.jsonl"
}

results = []

for run_name, relative_path in runs.items():

    path = ROOT / relative_path

    with open(path, "r", encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    # Find the training start
    start = next(
        r for r in records
        if r["event"] == "start"
    )

    # Find full-vocabulary validation records
    validations = [
        r for r in records
        if r["event"] == "validation"
        and r.get("full_vocabulary") is True
    ]

    final = max(
        validations,
        key=lambda r: r["step"]
    )

    # Calculate elapsed time
    elapsed_seconds = (
        final["time_unix"] - start["time_unix"]
    )

    elapsed_hours = elapsed_seconds / 3600

    start_date = datetime.fromtimestamp(
        start["time_unix"],
        tz=timezone.utc
    ).isoformat()

    args = start["args"]
    schedule = start["schedule"]

    results.append({
        "run": run_name,
        "start_date_utc": start_date,
        "seed": args["seed"],
        "warmup_updates": schedule["warmup_steps"],
        "adamw_peak_lr": args["lr"],
        "muon_peak_lr": args["muon_lr"],
        "completed_updates": final["step"],
        "training_tokens": final["tokens"],
        "final_trainer_ce": final["loss"],
        "perplexity": final["perplexity"],
        "elapsed_seconds": elapsed_seconds,
        "elapsed_hours": elapsed_hours,
        "budget_completed": (
            final["step"] == 18310
            and final["tokens"] == 2999910400
        ),
        "provided_baseline": run_name == "R0",
        "gpu_model": None,
        "billed_gpu_hours": None,
        "hourly_rate_usd": None,
        "actual_cost_usd": None
    })

df = pd.DataFrame(results)

df.to_csv(
    TABLES / "compute_ledger.csv",
    index=False
)

print("\nEXPERIMENT LEDGER\n")

print(
    df[[
        "run",
        "seed",
        "warmup_updates",
        "completed_updates",
        "elapsed_hours",
        "final_trainer_ce",
        "budget_completed"
    ]].to_string(index=False)
)

team_runs = df[df["run"] != "R0"]

print(
    "\nTotal team full-run elapsed hours:",
    round(team_runs["elapsed_hours"].sum(), 2)
)

print(
    "\nProvided baseline elapsed hours:",
    round(
        df.loc[
            df["run"] == "R0",
            "elapsed_hours"
        ].iloc[0],
        2
    )
)

print("\nLedger saved successfully.")
print(TABLES / "compute_ledger.csv")
