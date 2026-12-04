"""CPU-only check of the WSD learning-rate schedule used by the MiniPLE Track A runs.

Verifies, without a GPU or any data, that train.wsd_lr and the token->step arithmetic reproduce exactly the
schedule stated in the proposal for the control (warmup 62 updates), runs A/C (warmup 1,832 updates) and the
LR x1.5 scripts (B/C). Run from the repo root:  python -m unittest tests.test_lr_schedule -v
"""
import math
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train import wsd_lr

# Fixed by the course recipe (scripts/train.sh and train.py): micro-batch 20 x seq 2048 x grad-accum 4.
TOKENS_PER_STEP = 20 * 2048 * 4                       # 163,840
STAGE1_TOKENS, DECAY_TOKENS, MIX_START_TOKENS = 2_100_000_000, 900_000_000, 1_500_000_000
STAGE1 = STAGE1_TOKENS // TOKENS_PER_STEP             # 12,817 (floor, as in train.py)
DECAY = DECAY_TOKENS // TOKENS_PER_STEP               # 5,493
TOTAL = STAGE1 + DECAY                                # 18,310
MIX_START = MIX_START_TOKENS // TOKENS_PER_STEP       # 9,155


def warmup_steps(requested_tokens):
    """Same formula as train.py: ceil(requested warmup tokens / tokens per update)."""
    return max(1, math.ceil(requested_tokens / TOKENS_PER_STEP))


CONTROL_W = warmup_steps(10_000_000)    # train.sh default WARMUP_TOKENS
RUN_AC_W = warmup_steps(300_000_000)    # WARMUP_TOKENS=300000000


def factors(w):
    return [wsd_lr(s, TOTAL, STAGE1, 1.0, w) for s in range(TOTAL)]


class StepArithmetic(unittest.TestCase):
    def test_budget_and_stage_boundaries(self):
        self.assertEqual(TOKENS_PER_STEP, 163_840)
        self.assertEqual((STAGE1, DECAY, TOTAL, MIX_START), (12_817, 5_493, 18_310, 9_155))
        self.assertEqual(TOTAL * TOKENS_PER_STEP, 2_999_910_400)   # the Track A budget

    def test_warmup_lengths(self):
        self.assertEqual(CONTROL_W, 62)                      # 0.34% of 18,310
        self.assertEqual(RUN_AC_W, 1_832)                    # rounded up from 1,831.05
        self.assertEqual(RUN_AC_W * TOKENS_PER_STEP, 300_154_880)
        self.assertAlmostEqual(RUN_AC_W / TOTAL, 0.10, places=3)
        self.assertLess(RUN_AC_W, MIX_START)                 # warmup ends before the first data-mix switch

    def test_plateau_at_peak(self):
        for w, plateau in ((CONTROL_W, 12_755), (RUN_AC_W, 10_985)):
            f = factors(w)
            # Plateau = updates after warmup is finished, up to the end of the stable stage (12,755 / 10,985).
            # (The last warmup update, index w-1, already equals the peak, so it is not counted here.)
            self.assertEqual(sum(1 for x in f[w:STAGE1] if x == 1.0), plateau)
            self.assertEqual(f[w - 1], 1.0)
            self.assertEqual(STAGE1 - w, plateau)


class ScheduleShape(unittest.TestCase):
    def test_warmup_is_linear_and_reaches_peak(self):
        for w in (CONTROL_W, RUN_AC_W):
            f = factors(w)
            self.assertAlmostEqual(f[0], 1 / w)
            self.assertAlmostEqual(f[w - 1], 1.0)
            for s in range(w - 1):
                self.assertAlmostEqual(f[s + 1] - f[s], 1 / w, places=12)

    def test_stable_stage_is_flat_at_peak(self):
        for w in (CONTROL_W, RUN_AC_W):
            f = factors(w)
            self.assertTrue(all(x == 1.0 for x in f[w:STAGE1]))
            self.assertEqual(f[STAGE1], 1.0)                 # first decay step still at peak

    def test_cooldown_is_linear_to_zero(self):
        for w in (CONTROL_W, RUN_AC_W):
            f = factors(w)
            self.assertEqual(f[-1], 0.0)
            tail = f[STAGE1:]
            self.assertEqual(len(tail), DECAY)
            for a, b in zip(tail, tail[1:]):
                self.assertAlmostEqual(a - b, 1 / (DECAY - 1), places=12)

    def test_runs_differ_only_in_warmup(self):
        fc, fa = factors(CONTROL_W), factors(RUN_AC_W)
        self.assertEqual(fc[STAGE1:], fa[STAGE1:])           # identical cooldown
        self.assertEqual(fc[1_832:STAGE1], fa[1_832:STAGE1])  # identical once both are at peak


class ScriptPeakLearningRates(unittest.TestCase):
    """Peak LRs are set in the shell scripts; B and C must be exactly x1.5 of the control."""

    @staticmethod
    def peak(script):
        text = (ROOT / "scripts" / script).read_text()
        adam = re.search(r"--lr\s+([0-9.e+-]+)", text).group(1)
        muon = re.search(r"--muon-lr\s+([0-9.e+-]+)", text).group(1)
        return float(adam), float(muon)

    def test_control_peaks(self):
        self.assertEqual(self.peak("train.sh"), (6e-4, 8e-4))

    def test_lr15_peaks_are_1p5x(self):
        if not (ROOT / "scripts" / "train_lr15.sh").exists():
            self.skipTest("scripts/train_lr15.sh not present in this checkout")
        a, m = self.peak("train_lr15.sh")
        self.assertEqual((a, m), (9e-4, 1.2e-3))
        self.assertAlmostEqual(a / 6e-4, 1.5)
        self.assertAlmostEqual(m / 8e-4, 1.5)


if __name__ == "__main__":
    unittest.main()
