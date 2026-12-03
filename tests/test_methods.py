"""Checks that the code implements the method exactly as the thesis describes it (sections "DNA Mutation Mechanism"
and "Experimental Setup"). No dataset is needed. Run from Capstone_Code:

    python -m unittest discover -s tests -v
"""
import math
import sys
import unittest
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import step01_paysim_core as ms                     # noqa: E402
from core.fl_common import BinaryFocalLoss, FOCAL_ALPHA, FOCAL_GAMMA, fed_avg, tune_threshold   # noqa: E402
from core.models.fraud_mlp import FraudMLP                            # noqa: E402
from core.privacy.zcdp_accountant import account                      # noqa: E402


def decode(strand, p, r):
    """Server decoding of one strand, written directly from the thesis formula."""
    d_hat = [(ms.NUC_VALUE[n] - 2 * p) / (1 - 4 * p / 3) for n in strand]
    return -r + 2 * r / 255 * sum(4 ** (3 - j) * d for j, d in enumerate(d_hat))


class WorkedExample(unittest.TestCase):
    """Fig. 1 of the thesis: 0.137 in [-0.3, 0.3]."""

    def test_encoding(self):
        u = (0.137 + 0.3) * 255 / 0.6
        self.assertAlmostEqual(u, 185.7, places=1)
        self.assertAlmostEqual(u - math.floor(u), 0.73, places=2)            # probability of rounding up to 186
        digits = [(186 // 4 ** k) % 4 for k in (3, 2, 1, 0)]
        self.assertEqual(digits, [2, 3, 2, 2])
        self.assertEqual("".join(ms.NUC[digits]), "GCGG")                  # 0 A, 1 T, 2 G, 3 C

    def test_decoding_of_mutated_strand(self):
        self.assertAlmostEqual(decode("GTGG", 0.3, 0.3), 0.104, places=3)
        self.assertAlmostEqual(decode("GCGG", 0.0, 0.3), -0.3 + 0.6 * 186 / 255, places=12)

    def test_epsilon_per_nucleotide(self):
        self.assertAlmostEqual(math.log(3 * 0.7 / 0.3), 1.95, places=2)
        self.assertAlmostEqual(math.log(3 * 0.5 / 0.5), 1.10, places=2)


class Mutation(unittest.TestCase):
    def test_unbiased_inside_range(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-0.01, 0.01, 400_000)
        for p in (0.0, 0.3, 0.35, 0.5, 0.55):
            err = ms.dna_mutation_roundtrip(x, np.full(4, p), rng, 0.01) - x
            se = err.std() / np.sqrt(err.size)
            self.assertLess(abs(err.mean()), 4 * se + 1e-12, f"p = {p}")

    def test_no_mutation_is_only_rounding(self):
        rng = np.random.default_rng(1)
        x = rng.uniform(-0.01, 0.01, 10_000)
        err = ms.dna_mutation_roundtrip(x, np.zeros(4), rng, 0.01) - x
        self.assertLessEqual(np.abs(err).max(), 0.02 / 255 + 1e-12)        # at most one of 255 steps

    def test_mutation_replaces_with_one_of_the_other_three(self):
        rng = np.random.default_rng(2)
        digits = rng.integers(0, 4, 400_000)
        hit = rng.random(digits.size) < 0.3
        new = digits.copy()
        new[hit] = (new[hit] + rng.integers(1, 4, int(hit.sum()))) % 4    # the line used in dna_mutation_roundtrip
        changed = new != digits
        self.assertAlmostEqual(changed.mean(), 0.3, delta=0.003)
        shift = ((new - digits) % 4)[changed]
        for s in (1, 2, 3):
            self.assertAlmostEqual((shift == s).mean(), 1 / 3, delta=0.005)

    def test_expected_observed_digit(self):
        p = 0.3
        for d in range(4):
            expected = d * (1 - p) + p * (6 - d) / 3
            self.assertAlmostEqual(expected, d * (1 - 4 * p / 3) + 2 * p, places=12)

    def test_digit_rr_base4_is_dna_mutation(self):
        p = 0.3
        eps = math.log(3 * (1 - p) / p)
        keep = math.exp(eps) / (math.exp(eps) + 3)
        self.assertAlmostEqual(1 - keep, p, places=12)
        rng = np.random.default_rng(3)
        x = rng.uniform(-0.01, 0.01, 400_000)
        for base in (2, 4, 16, 256):
            n = ms.rrb_digits(base)
            err = ms.digit_rr_roundtrip(x, base, n, 4 * eps / n, rng, 0.01) - x
            self.assertLess(abs(err.mean()), 4 * err.std() / np.sqrt(err.size), f"base {base}")


class Ranges(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.updates = [rng.normal(0, 0.001, (128, 13)), rng.normal(0, 0.003, (128,))]

    def test_joint_clip(self):
        out = ms.protect_joint([u * 100 for u in self.updates], "clip", 0.0, np.random.default_rng(0), c=1.0)
        self.assertAlmostEqual(float(np.linalg.norm(np.concatenate([o.ravel() for o in out]))), 1.0, places=5)

    def test_r3_range_is_three_rms_per_tensor(self):
        # With p = 0, every value inside +-3 RMS comes back within one step of its own tensor's range.
        c = 10.0                                              # large C: no clipping
        out = ms.protect_joint(self.updates, "mutr3", 0.0, np.random.default_rng(0), c=c)
        for u, o in zip(self.updates, out):
            r = 3 * np.sqrt(np.mean(u.astype(np.float64) ** 2))
            inside = np.abs(u) <= r
            self.assertLessEqual(np.abs(o - u)[inside].max(), 2 * r / 255 + 1e-6)
            self.assertLessEqual(np.abs(o).max(), r + 1e-6)

    def test_u3_public_range(self):
        c = 1.0
        n = sum(u.size for u in self.updates)
        out = ms.protect_joint(self.updates, "mutu3", 0.0, np.random.default_rng(0), c=c)
        self.assertLessEqual(max(np.abs(o).max() for o in out), 3 * c / np.sqrt(n) + 1e-6)

    def test_dp_noise_sd_scales_with_c(self):
        zeros = [np.zeros(200_000)]
        out = ms.protect_joint(zeros, "dp", 1000, np.random.default_rng(0), c=2.0)[0]
        self.assertAlmostEqual(out.std() / (2 * 2.0 * account(1000)["sigma"]), 1.0, delta=0.01)


class DifferentialPrivacy(unittest.TestCase):
    def test_accountant_matches_code(self):
        for eps, sd in ms.DP_SD.items():
            a = account(eps)
            self.assertAlmostEqual(a["certified_epsilon"] / eps, 1.0, places=9)
            self.assertAlmostEqual(a["noise_sd"] / sd, 1.0, delta=5e-4, msg=f"eps {eps}")


class ModelAndTraining(unittest.TestCase):
    def test_architecture(self):
        sizes = [m.out_features for m in FraudMLP(13).modules() if isinstance(m, torch.nn.Linear)]
        self.assertEqual(sizes, [128, 64, 32, 1])
        self.assertEqual(sum(isinstance(m, torch.nn.BatchNorm1d) for m in FraudMLP(13).modules()), 3)

    def test_focal_loss(self):
        self.assertEqual((FOCAL_ALPHA, FOCAL_GAMMA), (0.95, 2.0))
        logit, target = torch.tensor([0.4]), torch.tensor([1.0])
        q = torch.sigmoid(logit)
        manual = 0.95 * (1 - q) ** 2 * -torch.log(q)
        self.assertAlmostEqual(float(BinaryFocalLoss()(logit, target)), float(manual), places=6)

    def test_fedavg_is_sample_weighted(self):
        a = OrderedDict(w=torch.tensor([0.0]))
        b = OrderedDict(w=torch.tensor([3.0]))
        self.assertAlmostEqual(float(fed_avg([a, b], [1, 2])["w"]), 2.0, places=6)

    def test_threshold_maximises_validation_f1(self):
        y = np.array([0, 0, 0, 1, 1, 0, 1])
        s = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.65, 0.9])
        t = tune_threshold(y, s)
        pred = s >= t
        tp = (pred & (y == 1)).sum()
        self.assertEqual(tp, 3)
        self.assertLessEqual((pred & (y == 0)).sum(), 1)


class RecoveryScore(unittest.TestCase):
    def test_tolerance_is_about_25_percent(self):
        from scipy.stats import norm
        self.assertAlmostEqual(100 * (norm.cdf(0.319) - norm.cdf(-0.319)), 25.0, delta=0.1)


class EarlierTransform(unittest.TestCase):
    def test_v1_reimplementation_is_bit_identical(self):
        ms.check()


if __name__ == "__main__":
    unittest.main()
