from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "analysis" / "tables"

TARGET = 3.0082439556717873

df = pd.read_csv(
    TABLES / "validation_time_curves.csv"
)

results = []

for run, data in df.groupby("run", sort=False):

    data = data.sort_values("step").reset_index(drop=True)

    qualifying = data[
        data["validation_ce"] <= TARGET
    ]

    result = {
        "run": run,
        "target_ce": TARGET,
        "final_ce": data.iloc[-1]["validation_ce"],
        "target_reached": not qualifying.empty,
        "preceding_step": None,
        "preceding_tokens": None,
        "preceding_ce": None,
        "crossing_step": None,
        "crossing_tokens": None,
        "crossing_ce": None,
        "crossing_elapsed_hours": None,
        "remaining_tokens": None,
    }

    if not qualifying.empty:

        crossing = qualifying.iloc[0]
        index = qualifying.index[0]

        result["crossing_step"] = int(crossing["step"])
        result["crossing_tokens"] = int(crossing["tokens"])
        result["crossing_ce"] = crossing["validation_ce"]

        result["crossing_elapsed_hours"] = (
            crossing["elapsed_hours"]
        )

        result["remaining_tokens"] = (
            2999910400 - int(crossing["tokens"])
        )

        if index > 0:

            previous = data.iloc[index - 1]

            result["preceding_step"] = int(previous["step"])

            result["preceding_tokens"] = int(
                previous["tokens"]
            )

            result["preceding_ce"] = previous["validation_ce"]

    results.append(result)

results_df = pd.DataFrame(results)

results_df.to_csv(
    TABLES / "target_crossing.csv",
    index=False
)

print("\nTARGET CROSSING ANALYSIS\n")

print(
    results_df[
        [
            "run",
            "target_reached",
            "preceding_ce",
            "crossing_step",
            "crossing_tokens",
            "crossing_ce",
            "crossing_elapsed_hours"
        ]
    ].to_string(index=False)
)

print("\nTarget crossing table saved successfully.")