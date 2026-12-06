# MiniPLE Track A — Experimental Analysis

## Overview

This directory contains the analysis of the learning rate and warmup ablation experiments conducted under the fixed 3B-token training budget.

The experiments compare:

- R0: Assignment baseline
- A: Extended warmup
- B: Increased peak learning rate (1.5×)
- C: Extended warmup and increased peak learning rate
- R0 seed 1338: Additional control for estimating observed seed variability

## Dependencies

Python, pandas, NumPy and Matplotlib.

Install the analysis dependencies using:

`python -m pip install pandas numpy matplotlib`

## Reproduction

Run the following commands from the repository root:

```
python analysis/load_metrics.py
python analysis/plot_validation.py
python analysis/plot_learning_rate.py
python analysis/plot_training_loss.py
python analysis/compare_benchmarks.py
python analysis/ablation_analysis.py
python analysis/compute_ledger.py
```

## Outputs

The `figures/` directory contains PNG and SVG visualizations.

The `tables/` directory contains extracted metrics, experimental configurations, benchmark results, factorial effects and the provisional compute ledger.

## Main findings

Run B achieved the lowest final frozen validation cross-entropy of 2.998336, improving upon the supplied baseline of 3.008244.

Extending warmup alone worsened final validation CE. Combining extended warmup with increased peak learning rate improved upon the baseline but did not outperform Run B.

## Limitations

The treatment experiments currently use a single seed. The observed difference between two control seeds is a descriptive variability estimate, not a confidence interval or statistical significance test.

The compute ledger currently includes logged full-run elapsed durations. Pilot history, failed experiments and actual GPU rental costs remain to be incorporated.

The additional seed-1338 control uses its final trainer validation result pending independent frozen evaluation evidence.