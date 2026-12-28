# MiniPLE Challenge, Track A: learning-rate schedule at a fixed token budget
 
Team: Nora Milolović, Anđela Bokun, Rupal Sharma.
This repository is our fork of the course starter
([spindro/miniple-challenge](https://github.com/spindro/miniple-challenge)). 
 
## Question
 
Track A: can the same 146.5M-parameter model, trained on the same data for the same
2,999,910,400 tokens, reach a lower **final full-vocabulary validation cross-entropy (CE)** if only the
learning-rate schedule changes?
 
| Run | Change vs. the supplied recipe | Hypothesis |
|---|---|---|
| A | warm-up 62 → 1,832 updates (0.34% → 10% of training) | **H1:** the longer warm-up lowers final CE |
| B | peak learning rates ×1.5 (Muon 8e-4 → 1.2e-3, AdamW 6e-4 → 9e-4) | **H2:** raising both peak LRs by 1.5× lowers final CE |
| C | both | **H3:** C beats B by more than δ |
 
Everything else is fixed: data and data order, architecture, tokenizer, batch (163,840 tokens), 18,310 updates, seed 1337.
The longer warm-up is taken out of the stable phase; the cooldown (starts at update 12,817) does not move.
 
**Decision rule (set before analysing the candidate runs).** δ = |CE(supplied control, seed 1337) − CE(our control rerun, seed 1338)|
= |3.0082440 − 3.0060199| = 0.002224. A change is *supported* if CE < 3.00602, *inconclusive* between 3.00602 and 3.00824,
*rejected* if CE ≥ 3.00824. δ comes from a single pair of runs: it is a practical decision margin, not a statistical confidence interval.
 
## Results (seed 1337, one seed: preliminary)
 
| Run | Final validation CE ↓ | Δ vs. control | Verdict | Training time (h) |
|---|---:|---:|---|---:|
| Control (supplied) | 3.00824 | – | reference | – |
| Control rerun (seed 1338) | 3.00602 (trainer validation) | −0.0022 | defines δ | 12.21 |
| A: warm-up 10% | 3.01843 | +0.0102 | rejected | 12.09 |
| **B: peak LR ×1.5 (rerun, final)** | **2.99781** | **−0.0104 (≈4.7 δ)** | **supported** | 10.58 |
| C: both | 3.00438 | −0.0039 | supported vs. control, but 0.0066 worse than B, so H3 rejected | 12.06 |
 
* The first run B reached CE 2.99834; its checkpoint was lost before being copied off the rented machine, so B was repeated with
  identical settings and seed (CE 2.99781, a difference of 0.0005 ≈ 0.24 δ). Both runs are kept: `runs/B_lr15/` (first) and
  `runs/B_lr15_rerun/` (final, selected checkpoint).
* Zero-shot benchmarks (secondary, differences are small and mixed; no downstream gain is claimed). Control / A / B / C:
  HellaSwag acc_norm 32.60 / 32.46 / 32.93 / 33.38, PIQA acc 64.85 / 63.98 / 63.93 / 63.93,
  ARC-Easy acc 54.63 / 53.03 / 54.67 / 54.25, ARC-Challenge acc_norm 26.37 / 26.02 / 27.13 / 24.32.
* Training times are elapsed training time reported from the logs, not billed rental hours.
 
**Final model (Run B rerun):** `runs/B_lr15_rerun`, CE 2.9978101179003716 (perplexity 20.0416) on the frozen validation set,
checkpoint SHA256 `6bced2130b2d2108527a8fcbad9633d53ba842b8381f76b61a52728a0c205d38`.
Checkpoints are not stored in Git (see [Artifacts](#artifacts)).
 
## Pilots
 
Before the full runs we ran a learning-rate sensitivity check at 10% scale (1,830 updates, warm-up 1M tokens, seed 1337, about 1.1 h each):
 
| Peak LR factor | Validation CE |
|---|---:|
| ×0.5 | 3.7082 |
| ×1.0 | 3.5044 |
| ×1.5 | 3.4448 |
 
Pilot data is prepared separately because the downloaded 3B corpus has the mixture boundary fixed at 1.5B tokens:
 
```bash
python -u prepare_data.py --out-dir data/pilot10 --stage1-tokens 210000000 --decay-tokens 90000000 \
  --mix-start-tokens 150000000 --val-tokens 5000000 \
  --validation-reference baselines/validation/val_l2.bin --tokenizer-json baselines/validation/tokenizer.json
 
export DATA_DIR=data/pilot10 STAGE1_TOKENS=210000000 DECAY_TOKENS=90000000 MIX_START_TOKENS=150000000 WARMUP_TOKENS=1000000
OUT_DIR=runs/pilot_lr05 bash scripts/train_lr05.sh
OUT_DIR=runs/pilot_lr10 bash scripts/train.sh
OUT_DIR=runs/pilot_lr15 bash scripts/train_lr15.sh
```
 
## Reproducing the runs
 
Setup follows [`docs/SETUP.md`](docs/SETUP.md) (single RTX 3090, PyTorch 2.8.0+cu128). Note: on a fresh install, `tokenizers`
resolved to 1.0.0, which breaks `tokenizer_utils.py` (`get_vocab_size` missing); we used `pip install "tokenizers<1.0"` (0.23.3).
 
```bash
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
bash scripts/install.sh && source .venv/bin/activate
python -m unittest discover -s tests -v          # includes tests/test_lr_schedule.py
python scripts/download_data.py
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)
```
 
Training commands (`scripts/train.sh` reads its configuration from environment variables; the exact arguments of every run are in the `start`
record of its `metrics.jsonl`):
 
```bash
# control rerun (seed 1338)
OUT_DIR=runs/control_1338 GPU_ID=0 bash scripts/train_seed1338.sh
# A: longer warm-up (300M tokens = 1,832 updates)
OUT_DIR=runs/A_warmup10 GPU_ID=0 WARMUP_TOKENS=300000000 bash scripts/train.sh
# B: peak learning rates x1.5
OUT_DIR=runs/B_lr15_rerun GPU_ID=0 bash scripts/train_lr15.sh
# C: both
OUT_DIR=runs/C_both GPU_ID=0 WARMUP_TOKENS=300000000 bash scripts/train_lr15.sh
```
 
`scripts/train_lr15.sh` differs from `scripts/train.sh` only in line 66 (`--lr 6e-4 --muon-lr 8e-4` → `--lr 9e-4 --muon-lr 1.2e-3`),
see `runs/B_lr15_rerun/lr15.diff`; `scripts/train_seed1338.sh` differs only in the seed (`seed1338.diff`).
Evaluation: `scripts/evaluate_loss.py` (frozen validation CE) and `scripts/evaluate.py` (zero-shot benchmarks, no sample limit).
 
## Repository layout

```text
README.md                 This file
Track_A_report.pdf        2-page paper (short version of the report)
docs/                     Course documents (unchanged), incl. DELIVERABLES.md and PROTOCOL.md
templates/PROPOSAL.md     Filled experiment proposal, with experiment ledger and changes to the plan
templates/REPORT.md       Long-form report
templates/result.json     Result metadata of the final run (B rerun)
scripts/                  Course scripts + train_lr15.sh, train_lr05.sh, train_seed1338.sh (our learning-rate variants)
runs/control_1338/        Control rerun, seed 1338: metrics.jsonl, train.log, status
runs/A_warmup10/          Run A: metrics, logs, eval_loss.json, evaluation.json
runs/B_lr15/              Run B, first attempt (checkpoint lost)
runs/B_lr15_rerun/        Run B rerun = final model
runs/C_both/              Run C
runs/pilot_lr05|10|15/    10%-scale pilots (metrics, logs, data-preparation logs)
```
 
Each run folder contains `metrics.jsonl` (all training and validation records; the first line holds the full configuration),
`train.log`, and, for completed full runs, `eval_loss.json` (frozen-validation CE with file hashes) and `evaluation.json` (zero-shot benchmarks).
 
## Limitations
 
* One seed per configuration; δ comes from two control runs (one of which is trainer validation, not a separate frozen evaluation) and ran on different hardware. Results are preliminary.
* B only varies one factor (×1.5) at full scale; the higher learning rate also scales Muon's weight shrinkage by 1.5, and a longer warm-up shortens the stable phase (12,755 → 10,985 updates), so those effects cannot be isolated.
* The B rerun repeats the same seed; it does not show robustness across seeds.
* All results are on the public frozen validation set (no held-out test set was provided).
* Environment records are incomplete (driver version, CPU/RAM, peak reserved memory); total billed GPU hours and cost per run were not recorded.
* The exact launch command and source revision used for the B rerun were not recorded; the configuration is in the `start` record of its `metrics.jsonl`.
 
## Artifacts
 
Large files are not committed to Git (`*.pt` is ignored). Final checkpoint: `runs/B_lr15_rerun/final_l3_mix.pt`,
SHA256 `6bced2130b2d2108527a8fcbad9633d53ba842b8381f76b61a52728a0c205d38`.
 
 
