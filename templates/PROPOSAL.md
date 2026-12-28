# Experiment proposal (updated after the experiments)

- **Team / authors:** Nora Milolović, Anđela Bokun, Rupal Sharma

- **Primary track:** A (lower validation CE at the same token budget)

- **One-sentence research question:** Does a longer learning-rate warmup, a higher peak learning rate, or both together lower the final validation CE of the 146.5M reference model at the fixed 3B-token budget?

- **Hypothesis and mechanism:**
  The supplied recipe warms up for only 62 updates (0.34% of 18,310), holds the peak LR (Muon 8e-4, AdamW 6e-4), then cools down linearly to zero. A longer warmup might protect the early steps, and a higher peak LR might let the model learn faster within the fixed budget.
  - **H1 (warmup alone):** lengthening warmup from 62 to 1,832 updates (10%) lowers final CE.
  - **H2 (peak LR alone):** raising both peak LRs by 1.5x lowers final CE.
  - **H3 (interaction):** the combination (run C) beats the higher LR alone (run B) by more than delta.

- **Primary metric and exact success criterion:**
  Final full-vocabulary validation CE on the frozen 262,144-target set; the supplied control scores 3.0082439556717873. Four zero-shot benchmarks are secondary evidence.
  delta = |final CE of the supplied control (seed 1337) − final trainer-validation CE of our unchanged control (seed 1338)| = |3.0082440 − 3.0060199| = 0.002224 (rounded). The rule was set before the candidate runs were analysed; the displayed thresholds below are rounded:
  - **Supported:** CE < control − delta = 3.00602.
  - **Inconclusive:** control − delta ≤ CE < control (approximately 3.00602–3.00824).
  - **Rejected:** CE ≥ control (approximately 3.00824) or the run diverges.
  - **H3** is supported only if run C beats run B by more than delta.
  delta is a preliminary two-run decision margin, not a statistical estimate of seed variance. The supplied control ran on a different machine, and the seed-1338 result is trainer validation rather than an independently confirmed frozen evaluation. Differences may therefore reflect more than the seed alone.

- **Control and treatment (what changes, what is held fixed):**
  Control: the supplied assignment run (62-update warmup, stable stage to update 12,817, linear cooldown to zero at update 18,310).
  - Run A: warmup 62 -> 1,832 updates (`WARMUP_TOKENS=300000000`).
  - Run B: peak LRs x1.5 (Muon 8e-4 -> 1.2e-3, AdamW 6e-4 -> 9e-4).
  - Run C: both.
  Held fixed: data and its order, mixture boundaries (updates 9,155 and 12,817), batch size 163,840 tokens, 18,310 updates (2,999,910,400 tokens), architecture, tokenizer, validation set, seed 1337. The longer warmup is taken out of the stable stage, so the time at the peak LR shrinks from 12,755 to 10,985 updates while the cooldown and data boundaries do not move.

- **Parameters: total / trainable / active / auxiliary; expected peak VRAM:**
  146,496,016 total and trainable parameters; no architectural changes or auxiliary parameters were planned. Active-per-token and deployed parameter counts were not separately audited. Peak allocated and reserved GPU memory for the B rerun have not been independently verified. Team notes cite 19.24 GiB allocated memory in a rerun train.log, but the supporting log line has not been supplied for verification. No claim is made that peak VRAM matches the baseline.

- **Starting seed or checkpoint SHA256 and inherited training budget:**
  Random initialisation, seed 1337 for all candidate runs, no inherited budget. Seed 1338 only for the control rerun. Supplied control checkpoint `baselines/3b/final_l3_mix.pt`, SHA256 `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a`.

- **Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure:**
  Unchanged. All four training-stream SHA256s were verified against `baselines/3b/data.sha256` (`data_sha256_check.txt`), so the supplied control is used as the unchanged control and labelled as supplied. Frozen tokenizer and validation file. Mixture 75/12.5/12.5 (L2/QA/style) from about 1.5B tokens and 50/25/25 from about 2.1B tokens, as in the baseline. No repeat exposure.

- **Training token budget, evaluation grid, learning-rate schedule:**
  Exactly 2,999,910,400 tokens (18,310 updates of 163,840 tokens). Validation every 250 updates (40,960,000 tokens), plus the final update: 74 recorded evaluation positions for the completed full-budget runs, including the final point. Schedules as above. Both optimizer groups follow the same warmup and cooldown; `tests/test_lr_schedule.py` (9 checks, passed) compares the course's `wsd_lr` function with the claimed warmup lengths, stage boundaries and peak LRs.

- **GPU model/allocation, estimated per-run and total GPU-hours:**
  One rented RTX 3090 (24 GB, Vast.ai). Approximately 10.6–12.2 h per full run based on the reported training-process durations. The ledger distinguishes training elapsed time from billed rental time. The reported main-instance bill was $36.83 at a listed rate of $0.23/h; this is not a verified total project cost or per-run bill. Final billed hours and the total across all rental attempts have not been confirmed.

- **Pilot, correctness check, and ablation:**
  Pilot: the latest proposal records three runs at 10% scale (1,830 updates, about 1.1 h each, one seed) with peak LR x0.5, x1.0 and x1.5 to choose the multiplier: CE 3.7082, 3.5044 and 3.4448. Earlier analysis notes list a different four-configuration pilot comparison including warmup variants. Whether these were separate pilot sets or superseded records has not been confirmed; the three-run ledger below follows the latest proposal and must not be interpreted as an exhaustive pilot accounting.
  Correctness check: the schedule unit test above, plus comparison of the logged LR with the intended one.
  Ablation: runs A and B isolate the two parts of run C.

- **Stopping conditions and target-checkpoint saving:**
  Every run trains to the exact token budget. A run would be stopped and logged as failed on NaN/inf or clear divergence (none occurred). The original Run B checkpoint was lost after the first training attempt. Run B was repeated with the same recorded configuration and seed. The final rerun checkpoint is available locally at `runs/B_lr15_rerun/final_l3_mix.pt`; its SHA256 matches `runs/B_lr15_rerun/validation.json`. Recorded target crossings do not establish that a qualifying checkpoint was saved at the exact crossing update.

- **Final evaluation / untouched test plan:**
  Frozen validation CE with the supplied evaluator (`scripts/evaluate_loss.py`, batch 20, BF16), full loss-versus-tokens curves, and HellaSwag (`acc_norm`), PIQA (`acc`), ARC-Easy (`acc`) and ARC-Challenge (`acc_norm`) with `scripts/evaluate.py`, no sample limit. All claims are development-set results.

- **Primary references and code revisions:**
  - Alimisis, Islamov, Lucchi. *Why Do We Need Warm-up? A Theoretical Perspective.* arXiv 2510.03164 (language models of 70M–410M; tuned warmup over 0/10/20% beats no warmup; 10–20% gave the best validation perplexity; Adam, WSD schedule).
  - Kalra, Barkeshli. *Why Warmup the Learning Rate? Underlying Mechanisms and Improvements.* arXiv 2406.09405.
  - Wen, Hall, Ma, Liang. *Fantastic Pretraining Optimizers and Where to Find Them.* arXiv 2509.02046.
  - Liu et al. *Muon is Scalable for LLM Training.* arXiv 2502.16982.
  - Zellers et al. *HellaSwag: Can a Machine Really Finish Your Sentence?* [arXiv:1905.07830](https://arxiv.org/abs/1905.07830).
  - Bisk et al. *PIQA: Reasoning about Physical Commonsense in Natural Language.* [arXiv:1911.11641](https://arxiv.org/abs/1911.11641).
  - Clark et al. *Think You Have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge.* [arXiv:1803.05457](https://arxiv.org/abs/1803.05457).
  - The team records baseline source commit `ab78ea34b49edc000e8dc05128857ce6b036c721` and the original B learning-rate patch `lr15.diff` and launch script. Previously recorded local analysis revision: `e874afc8b07c8228e4ed4d27fd62c38e30be9ec7`. The exact rerun training-time source revision and complete shell launch command have not been independently recovered. The start record in `runs/B_lr15_rerun/metrics.jsonl` documents the actual rerun configuration.

- **Known risks or uncertainties:**
  - Most warmup evidence is for Adam-type optimizers; Muon may need less warmup.
  - The effect may be smaller than run-to-run variability (then inconclusive).
  - Single seed per candidate; all results are preliminary.
  - delta is a preliminary decision margin from two controls on different hardware; seed 1338 lacks a separately confirmed frozen evaluation.
  - Warmup and plateau length change together in A and C.
  - With fixed weight decay, multiplying the LR by 1.5 increases the per-update shrinkage amount lr·wd by 1.5; the multiplicative weight factor is 1 − lr·wd. The LR-update and weight-shrinkage effects cannot be separated here.
  - The B rerun repeats the same seed and does not establish robustness across seeds.
  - Downstream benchmark changes are mixed and descriptive.
  - Peak GPU memory and exact per-run billed costs are not independently verified. The training-time software environment and source provenance are incomplete.

## Changes to the plan and reasons

| Planned | What happened | Reason |
|---|---|---|
| H4 (cooldown shape), run D | Not run | Budget; the three-run ablation already answers the main question |
| Warmup 1,831 updates | 1,832 updates (300,154,880 tokens) | The trainer rounds the 300M-token request up to whole updates |
| LR multiplier "about 1.5" | Fixed at 1.5 | Chosen from the pilots (x0.5 / x1.0 / x1.5) |
| "Gradient-norm check" of the stability mechanism | Not done | Time; we therefore make no claim about the stability mechanism |
| Floor of 0.002 for delta | Not needed | Measured delta (0.002224) is above it |
| Run B once | Run B was trained twice with identical settings | The first run's checkpoint was not copied off the rented machine before it was shut down. The rerun produced a similar CE (2.99834 original trainer CE vs 2.99781 final frozen CE); the rerun and its checkpoint are selected for the final submission |

## Experiment ledger

The hours below are reported training-process elapsed times, not billed GPU-hours. The supplied control is a reference run, not team-rented compute. The estimated team total includes both B attempts and the three pilots listed here; additional attempts/pilots and rental idle/setup time are not included in that estimate. The reported $36.83 main-instance bill is distinct from the unconfirmed whole-project cost.

| Run | Change / hypothesis | Seed | Tokens | Training elapsed (h) | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| control | supplied baseline, 62-update warmup | 1337 | 2,999,910,400 | 10.58 (supplied, other machine) | CE 3.0082440 (supplied) | reference |
| control-1338 | unchanged baseline, different seed (gives delta) | 1338 | 2,999,910,400 | 12.21 | trainer CE 3.0060199, delta 0.002224 | fixed the threshold |
| pilots (3) | LR x0.5 / x1.0 / x1.5 at 10% scale | 1337 | 1,830 updates each | ~3.3 | CE 3.7082 / 3.5044 / 3.4448 | chose x1.5 |
| A | H1: warmup 10% | 1337 | 2,999,910,400 | 12.09 | CE 3.0184344 (+0.0102), rejected | |
| B, first run | H2: peak LR x1.5 | 1337 | 2,999,910,400 | ~12 | trainer CE 2.9983356; original checkpoint lost (original logs and evaluation retained; hash prefix reported as `bf5021b7…`) | rerun |
| B, rerun (`B_lr15_rerun`) | same settings as B | 1337 | 2,999,910,400 | 10.58 | CE 2.9978101 (−0.0104, 4.7 delta), supported; SHA256 `6bced2130b2d2108527a8fcbad9633d53ba842b8381f76b61a52728a0c205d38` | selected checkpoint |
| C | H3: warmup 10% and peak LR x1.5 | 1337 | 2,999,910,400 | 12.06 | CE 3.0043790 (−0.0039); supported vs control, 0.0066 worse than B, so H3 rejected | |
| **Estimated team training subtotal for listed runs** | | | | **~62.2 (excludes supplied control)** | | |

## Outcome against the rule

H1 rejected; H2 supported under the predefined rule (preliminary, one seed); H3 rejected. The final B rerun achieved CE 2.9978101179 and perplexity 20.0416, a reduction of 0.0104338378 (approximately 0.347%) relative to the supplied control. Run C also passed the control threshold but did not beat Run B. The first recorded baseline-target crossing for B was at update 18,000 (CE 3.002858), following update 17,750 (CE 3.010423). The primary Track A finding uses the final exact-budget frozen evaluation, not the intermediate crossing. Final Run B benchmark scores were HellaSwag acc_norm 32.93%, PIQA acc 63.93%, ARC-Easy acc 54.67%, and ARC-Challenge acc_norm 27.13%. Improvements were mixed; no consistent downstream accuracy gain or statistical significance is claimed.

The final B rerun artifact and numerical analysis are available. Remaining evidence gaps are the reconciliation of pilot records, the confirmed project-wide billing ledger, the source log for the reported 19.24 GiB memory figure, and the exact training-time source revision/launch command.
