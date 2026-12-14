from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from scipy import stats

from src.extension import other_phase_rate
from src.inference import analyze, holm, sign_summary, slopes


def fixture():
    rows = []
    configs = [("main", 0.12), ("no_dealer", 0.12), ("no_copy", 0.12)]
    configs += [("sensitivity", a) for a in (0, 0.04, 0.08, 0.16, 0.20)]
    for group, a in configs:
        shares = [0.2, 0.4, 0.6, 0.8, 1.0] if group == "main" else [0.2, 1.0]
        for i in range(160):
            for c in shares:
                crash = 1 + i / 100 + a * c * (i % 7 - 2)
                acf5 = c * [0.1, 0.1, -0.1, 0.0][i % 4]
                mdd = 20 + i / 10 - c * (i % 3)
                rows.append((group, a, 10_000 + i, c, crash, acf5, mdd))
    return pd.DataFrame(rows, columns=["group", "a", "seed", "c", "crash", "acf5", "mdd"])


class TestInference(unittest.TestCase):
    def test_other_phase_rate_preserves_equal_counts(self):
        # Both schedules have six extreme days outside the reference phase.
        overall = np.array([0.35, 0.40, 0.50])
        review = np.array([0.05, 0.10, 0.15])
        rates = other_phase_rate(overall, review)
        np.testing.assert_array_equal(rates, [0.375, 0.375, 0.4375])
        self.assertEqual(int((rates > rates[0]).sum()), 1)

    def test_holm_accumulates_and_restores_order(self):
        np.testing.assert_allclose(holm([0.03, 0.02, 0.01]), [0.04, 0.04, 0.03])
        np.testing.assert_allclose(holm([0.9, 0.4, 0.4]), [1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            holm([0.03, np.nan, 0.01])

    def test_sign_excludes_ties_and_interval_is_two_sided(self):
        s = sign_summary(np.array([1.0, 2.0, 0.0, 0.1]))
        self.assertEqual((s["positive"], s["negative"], s["ties"]), (3, 0, 1))
        self.assertAlmostEqual(s["p_sign"], 0.5**3)
        self.assertAlmostEqual(s["sign_low"], 0.025**(1 / 3))
        self.assertEqual(s["sign_high"], 1.0)
        ties = sign_summary(np.zeros(4))
        self.assertTrue(np.isnan(ties["sign_prob"]))
        self.assertEqual(ties["p_sign"], 1.0)

    def test_slopes_use_the_interior_shares(self):
        y = np.array([[10, 5, 12, 9, 10], [5, 6, 7, 8, 9], [4, 4, 4, 4, 4]])
        design = np.column_stack((np.ones(5), np.linspace(0.2, 1, 5)))
        ols = np.linalg.lstsq(design, y.T, rcond=None)[0][1]
        np.testing.assert_allclose(slopes(y), ols, atol=1e-12)

    def test_invalid_blocks_cannot_silently_change_sample_size(self):
        df = fixture()
        with TemporaryDirectory() as folder:
            for broken in (df.iloc[1:], pd.concat([df, df.iloc[:1]])):
                with self.assertRaises(ValueError):
                    analyze(broken, folder)
            self.assertFalse((Path(folder) / "tests.csv").exists())

    def test_paired_analysis_is_reproducible_after_shuffle(self):
        df = fixture()
        with TemporaryDirectory() as folder:
            tests, sensitivity = analyze(df, folder)
            shuffled = df.sample(frac=1, random_state=11)
            t2, s2 = analyze(shuffled, folder)
            pd.testing.assert_frame_equal(tests, t2)
            pd.testing.assert_frame_equal(sensitivity, s2)
            for name, table in (("tests", tests), ("sensitivity", sensitivity)):
                stored = pd.read_csv(Path(folder) / (name + ".csv"))
                pd.testing.assert_frame_equal(table, stored, check_dtype=False)

        h1, h2, h3 = [tests.iloc[i] for i in range(3)]
        wide = df[df.group == "main"].pivot(index="seed", columns="c", values="crash")
        ref = stats.ttest_rel(wide[1.0], wide[0.2], alternative="greater")
        self.assertAlmostEqual(h1.statistic, ref.statistic)
        self.assertAlmostEqual(h1.p_raw, ref.pvalue)
        self.assertEqual(h1.df, 159)
        self.assertEqual(h2.sign_n, 120)
        self.assertEqual(h2.ties, 40)
        self.assertAlmostEqual(h2.effect, 2 / 3)
        self.assertAlmostEqual(h2["mean"], 0.02)
        self.assertLess(h3.ci_high, 0)
        self.assertGreater(h3.p_raw, 0.99)
        self.assertFalse(h3.reject)
        self.assertEqual(len(sensitivity), 8)
        placebo = sensitivity[sensitivity.a == 0].iloc[0]
        self.assertEqual((placebo.ci_low, placebo.ci_high, placebo.ties), (0, 0, 160))
        base = sensitivity.query("group == 'sensitivity' and a == 0.12").iloc[0]
        self.assertEqual((base.ci_low, base.ci_high), (h1.ci_low, h1.ci_high))


if __name__ == "__main__":
    unittest.main()

# Zhilin Andrew co-wrote this code with ChatGPT, which suggested ideas
# and hypotheses and implemented some of the functions.
