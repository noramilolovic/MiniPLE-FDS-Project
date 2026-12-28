# Learning-rate schedule changes at a fixed 3B-token budget (MiniPLE Track A)

Authors: Nora Milolović, Anđela Bokun, Rupal Sharma. This file is the long-form report required by `templates/REPORT.md`. The 2-page paper (`Track_A_report.pdf`) is the short version; all numbers below are the same.

## Question and claim

**Track:** A (lower final validation CE at the same token budget). **Starting condition:** random initialisation, seed 1337, no inherited training.

**Question.** Does a longer warmup, a higher peak learning rate, or both lower the final full-vocabulary validation cross-entropy (CE) of the 146.5M-parameter course model after exactly 2,999,910,400 training tokens?

**Hypotheses (fixed before analysing the results).**
- H1: a 10% warmup (1,832 updates instead of 62) lowers final CE.
- H2: peak learning rates ×1.5 (Muon 8e-4 → 1.2e-3, AdamW 6e-4 → 9e-4) lower final CE.
- H3: both together beat the higher learning rate alone (run C better than run B by more than δ).

**Success rule.** δ = |3.0082440 (supplied control, seed 1337) − 3.0060199 (our control, seed 1338)| = 0.002224. A change is *supported* if CE < 3.00602 (control − δ), *inconclusive* between 3.00602 and 3.00824, and *rejected* at or above 3.00824. H3 needs C to beat B by more than δ.

**Claim.** The strongest conclusion the evidence supports: raising both peak learning rates by 1.5× gave the lowest final CE (2.99781 against 3.00824, 0.0104 lower, about 4.7 δ; supported, preliminary because it is a single seed). The longer warmup was worse (+0.0102, rejected), and the combination (3.00438) beat the control but not run B (0.0066 worse than B), so H3 is rejected. The primary target for Track A (a lower CE than the supplied control) was met by B and C and not met by A. Zero-shot benchmarks show no consistent difference. We make no claim about *why* the changes work.

## Method

**Modification.** Only the learning-rate schedule changes; model, data, data order, batch (20 × 2,048 × 4 accumulation = 163,840 tokens per update), 18,310 updates, tokenizer, validation set and seed are fixed.
- **Control:** the course's `scripts/train.sh` (warmup 10M tokens = 62 updates, stable stage to update 12,817, linear cooldown to zero at update 18,310; Muon 8e-4, AdamW 6e-4).
- **A:** `WARMUP_TOKENS=300000000` → 1,832 updates (300,154,880 tokens, 10.0%). The warmup is taken out of the stable stage, so the stage boundaries do not move, but the time at peak learning rate shrinks from 12,755 to 10,985 updates.
- **B:** `train_lr15.sh`, identical to `train.sh` except `--lr 9e-4 --muon-lr 1.2e-3` (kept as `lr15.diff`).
- **C:** both changes.

**Why it might work.** A gentler start might protect early training (Alimisis et al., arXiv 2510.03164, report that a tuned 10–20% linear warmup gave the best validation perplexity for language models of 70M–410M parameters, better than none; their 160M model is closest to ours, with context 2048 and 1.2B tokens). The optimal hyperparameters can differ between optimizers (Wen et al., arXiv 2509.02046), so the baseline learning rates need not be best for Muon. The factor 1.5 comes from three pilot runs at 10% scale (1,830 updates, one seed): CE 3.7082 (×0.5), 3.5044 (×1.0), 3.4448 (×1.5). The WSD (warmup–stable–decay) schedule follows MiniCPM (arXiv 2404.06395).

**Parameter inventory.** 146,496,016 parameters, all trainable and active; no auxiliary parameters; nothing architectural changes. Architecture: 18 blocks, width 640, FFN 3,072, 8 query / 2 KV heads (head dim 64), attention pattern `GGLLLGLLLGLLLGLLLG` (local window 256), per-layer embeddings (64 channels), attention sinks (144 scalars), tied embeddings, vocabulary 32,768, context 2,048.

**Lineage and accounting.** Data: the four training-stream files were checked by SHA256 against `baselines/3b/data.sha256` (all OK; `data_sha256_check.txt`), together with the frozen tokenizer and validation file, so the supplied control is used as the unchanged control for A/B and is labelled *supplied* (checkpoint `baselines/3b/final_l3_mix.pt`, SHA256 `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a`, source commit `ab78ea34b49edc000e8dc05128857ce6b036c721`). It ran on the course workstation, ours on a rented RTX 3090, so wall-clock times are not comparable. Mixture: pure L2 to update 9,155, then 75/12.5/12.5 (L2/QA/style), 50/25/25 in the cooldown; no repeated exposures. Training uses the course's sampled softmax (10,240 candidates to update 10,437, 14,336 to 12,817, full 32,768 after); training losses by candidate count are different quantities, and only validation CE is compared.

**Evaluation.** Official frozen validation CE with `scripts/evaluate_loss.py` (262,144 target tokens, full vocabulary, batch 20, BF16), at every 250 updates (40,960,000 tokens; 74 points) and at the end. Zero-shot HellaSwag (`acc_norm`), PIQA (`acc`), ARC-Easy (`acc`), ARC-Challenge (`acc_norm`) with `scripts/evaluate.py`, batch 8, no sample limit.

## Reproduction

Environment: rented Vast.ai RTX 3090 (24 GB), PyTorch 2.8.0 / CUDA 12.8, Python 3.12, 80 GB disk; package list in `environment.txt`. 

```bash
bash scripts/install.sh && source .venv/bin/activate
python scripts/download_data.py
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)

# control, seed 1338 (only --seed differs from the course recipe)
OUT_DIR=runs/control_1338 GPU_ID=0 bash scripts/train_seed1338.sh# A: longer warmup
WARMUP_TOKENS=300000000 OUT_DIR=runs/A_warmup10 GPU_ID=0 bash scripts/train.sh
# B: peak learning rates x1.5
OUT_DIR=runs/B_lr15_rerun GPU_ID=0 bash scripts/train_lr15.sh
# C: both
WARMUP_TOKENS=300000000 OUT_DIR=runs/C_both GPU_ID=0 bash scripts/train_lr15.sh

# evaluation (each run)
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_loss.py --checkpoint runs/<run>/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 20 --out runs/<run>/eval_loss.json
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py --checkpoint runs/<run>/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 8 --out runs/<run>/evaluation.json
sha256sum runs/<run>/final_l3_mix.pt
python -m unittest tests.test_lr_schedule -v   # 9 checks
```

Source revision: course baseline commit `ab78ea34b49edc000e8dc05128857ce6b036c721` plus our patch `lr15.diff` and launch scripts. Training ran on a server copy that was not a git checkout; the scripts, logs and evaluation files are archived in our repository (https://github.com/noramilolovic/MiniPLE-FDS-Project) at commit `cb99632b5846f59abe700fca92848fff8e49392b`.

**Correctness check.** `tests/test_lr_schedule.py` (9 tests, passed on the server) calls the course's `wsd_lr` function and compares the learning-rate values with what we claim: warmup of 62 vs 1,832 updates, the stage boundaries (12,817 and 18,310), and the peak learning rates for both optimizer groups. We also confirmed from each run's start record in `metrics.jsonl` that seed, learning rates, warmup tokens and the data fingerprint match the intended settings. For the B rerun: seed 1337, lr 0.0009, muon_lr 0.0012, warmup 10M tokens, and the trainer's final validation equals the official evaluation exactly.

## Results

| Configuration | Total / trainable params | Consumed tokens | Fixed CE (official) | Target reached? (below control 3.00824) | Time to target | GPU-hours | Peak allocated VRAM |
|---|---:|---:|---:|---|---|---:|---:|
| Control (supplied, seed 1337) | 146,496,016 / same | 2,999,910,400 | 3.00824 | reference | n/a (Track A) | 10.6 (course machine) | 19.25 GiB |
| Control, seed 1338 | same | 2,999,910,400 | 3.00602 | – (noise estimate) | n/a | ~12.2 | 19.24 GiB |
| A: warmup 10% | same | 2,999,910,400 | 3.01843 | no (+0.0102) | n/a | ~12.1 | 19.25 GiB |
| B: LR ×1.5 (rerun) | same | 2,999,910,400 | **2.99781** | yes (−0.0104; 4.7 δ) | n/a | ~10.6 | 19.24 GiB |
| C: both | same | 2,999,910,400 | 3.00438 | yes (−0.0039; 1.7 δ), but 0.0066 worse than B | n/a | ~12.1 | 19.25 GiB |

All candidate runs use seed 1337 and a single seed (preliminary). The control rows are labelled: the seed-1337 control is supplied; the seed-1338 run is ours. Run B's perplexity is 20.04. Exact values: A 3.0184344, B 2.9978101, C 3.0043790. Checkpoint SHA256 hashes are in the artifact index.

**Benchmarks (zero-shot, %, full sets).**

| Benchmark | Control | A | B (rerun) | C |
|---|---:|---:|---:|---:|
| HellaSwag (acc_norm) | 32.60 | 32.46 | 32.93 | 33.38 |
| PIQA (acc) | 64.85 | 63.98 | 63.93 | 63.93 |
| ARC-Easy (acc) | 54.63 | 53.03 | 54.67 | 54.25 |
| ARC-Challenge (acc_norm) | 26.37 | 26.02 | 27.13 | 24.32 |

**Curves.** `analysis/figures/validation_ce_comparison.png` (data: `analysis/tables/validation_curves.csv`) shows validation CE against consumed tokens for all runs; `analysis/figures/learning_rate_comparison.png` shows the learning-rate schedules and `analysis/figures/training_loss_comparison.png` the training objectives split by candidate count (data: `analysis/tables/training_loss_curves.csv`). Scripts to regenerate them are in `analysis/`.

## Interpretation

- **What the ablation established.** The higher learning rate alone (B) improved CE; the longer warmup alone (A) worsened it; so the improvement of C over the control comes from the learning rate, not the warmup.
- **Not additive.** A long warmup cost 0.0102 at the baseline rate (A vs control) but 0.0066 at the higher rate (C vs B). An independent-effects model would predict C ≈ 3.0080 (about the control); C was 3.0044. So the warmup penalty is smaller when the peak rate is higher, consistent with warmup mattering more at high learning rates (Kalra & Barkeshli, arXiv 2406.09405, report that warmup mainly lets a network tolerate larger target learning rates). The interaction is about 0.0036 ≈ 1.6 δ and is a hint only.
- **Curve shape.** A and C start far behind during warmup (about +0.28 and +0.18 CE at 0.3B tokens); B starts ahead (about −0.03), the runs are close near 1.5B tokens, B is slightly worse than the control at about 2.1B tokens, and its advantage appears mainly during the cooldown. We did not test why.
- **Alternative explanations.** Data, batch size, precision, evaluator and seed are unchanged. The remaining confounds are (i) in A and C, the longer ramp and the shorter plateau at peak rate change together; (ii) the higher rate also scales Muon's weight shrinkage (multiplied by 1 − lr·wd) by 1.5; (iii) the supplied control ran on different hardware than ours.
- **Size relative to variability.** δ = 0.0022 comes from two controls. B is 4.7 δ better than the control, C is 1.7 δ better, and A is 4.6 δ worse. One seed per candidate, so all verdicts are preliminary.
- **Benchmarks.** Differences are at most about two standard errors and do not follow the CE order (B beats the control on HellaSwag, ARC-Easy and ARC-Challenge, not on PIQA). Lower CE did not translate into a measurable benchmark gain at this scale.
- **Failures and negative results.** Run A (longer warmup) was worse and is reported. H3 was rejected. We did not run a gradient-norm check of the early-training stability mechanism, so we make no claim about it.

## Cost and limitations

**Attempts.** Every training run is listed in the experiment ledger in `PROPOSAL.md`: three pilots at 10% scale (~1.1 h each), control seed 1338 (~12 h), A (~12.1 h), B first run (~12 h), B rerun (~10.6 h), C (~12.1 h). Estimated total about 62 GPU-hours. The supplied control (10.6 h) ran on the course workstation and is not counted.

**The B rerun.** Run B was trained twice with identical settings (seed 1337, learning rates ×1.5). The checkpoint of the first run was lost, so it was repeated. The first run scored 2.99834, the repeat 2.99781 (difference 0.0005, about 0.24 δ). All numbers, plots and the checkpoint reported here are from the repeat; the first run's logs, evaluation and SHA256 are kept. The repeat used the same seed, so it shows reproducibility, not robustness across seeds.

**Limitations.** Single seed per candidate; δ from two control runs, one on different hardware; only one value above the baseline learning rate (×1.5) was tested at full scale (×0.5 and ×1.0 only as pilots); warmup length and plateau length are confounded; the weight-shrinkage coupling; incomplete GPU memory and billing records; benchmarks are mixed; no held-out test set beyond the frozen validation (all results are development-set results).

**Next experiment.** Run B and C with at least two more seeds, plus ×1.25 and ×2 learning-rate factors, to resolve the largest uncertainty: whether the gain of ×1.5 is robust across seeds and where the optimum lies.

## Artifact index and references

| Item | Location / hash |
|---|---|
| Supplied control checkpoint | `baselines/3b/final_l3_mix.pt`, SHA256 `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a` |
| Run A checkpoint | SHA256 `db7bc75bfc52d615d324a715efbdb1a6fcbdd06da372d38ef9d2f6de14b07b39` |
| Run B (rerun, **submitted**) checkpoint | SHA256 `6bced2130b2d2108527a8fcbad9633d53ba842b8381f76b61a52728a0c205d38` |
| Run B first run (checkpoint lost) | SHA256 `bf5021b77a53731327899625353c6ee130a539b8a34687a0e6800d7a3b194311` (logs and evaluation kept) |
| Run C checkpoint | SHA256 `438d49fae760441613cc07a1e192345e3c81356c74d04c4240172fbeae4c6c22` |
| Control seed 1338 checkpoint | SHA256 not recorded (trainer validation only) |
| Raw logs and evaluations | `runs/<run>/metrics.jsonl`, `train.log`, `eval_loss.json`, `evaluation.json` (all runs, including `runs/B_lr15_rerun/`); the control seed 1338 has `metrics.jsonl` and `train.log` only, and the pilots have `metrics.jsonl`, `train.log` and `prepare.log` |
| Data and manifests | `data_sha256_check.txt`, `baselines/3b/data.sha256`, tokenizer and validation hashes in the evaluation JSONs |
| Code | `lr15.diff`, `train_lr15.sh`, `tests/test_lr_schedule.py`, analysis scripts, figures and tables (`analysis/`) |
| Metadata | `result.json`, `PROPOSAL.md` with the ledger |
| Checkpoint storage | Course artifact storage, not Git.|

**References.**
1. F. Alimisis, R. Islamov, A. Lucchi. *Why Do We Need Warm-up? A Theoretical Perspective.* arXiv:2510.03164, 2025.
2. K. Wen, D. Hall, T. Ma, P. Liang. *Fantastic Pretraining Optimizers and Where to Find Them.* arXiv:2509.02046, 2025.
3. D. S. Kalra, M. Barkeshli. *Why Warmup the Learning Rate? Underlying Mechanisms and Improvements.* arXiv:2406.09405, 2024.
4. S. Hu et al. *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies.* arXiv:2404.06395, 2024.
5. R. Zellers et al. *HellaSwag.* arXiv:1905.07830, 2019. Y. Bisk et al. *PIQA.* arXiv:1911.11641, 2019. P. Clark et al. *Think you have solved question answering? Try ARC.* arXiv:1803.05457, 2018.
6. Course material: `docs/TRACKS.md`, `docs/PROTOCOL.md`, `docs/BASELINE.md`.
