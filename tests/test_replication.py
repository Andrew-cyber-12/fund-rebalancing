import unittest

import numpy as np
import pandas as pd

from src.experiment import OUT


class ReplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = pd.read_csv(OUT / "audit_pairs.csv")
        cls.summary = pd.read_csv(OUT / "audit.csv", index_col="sample")

    def test_followup_batches(self):
        new = self.pairs.loc[self.pairs.seed.between(40000, 41599)]
        np.testing.assert_array_equal(np.sort(new.seed), np.arange(40000, 41600))
        np.testing.assert_array_equal(new.batch, (new.seed // 160) * 160)
        self.assertEqual(len(new), self.summary.loc["followup", "n"])
        for metric in ("crash", "acf5", "centered", "slope", "endpoint"):
            self.assertAlmostEqual(new[metric].mean(), self.summary.loc["followup", metric])
        self.assertEqual((new.acf5 > 0).sum(), self.summary.loc["followup", "positive"])

    def test_original_pairs(self):
        runs = pd.read_csv(OUT / "runs.csv")
        main = runs.loc[runs.group == "main"]
        first = self.pairs.loc[self.pairs.batch == 10000].set_index("seed").sort_index()
        for metric, column in (("crash", "crash"), ("mdd", "endpoint"),
                               ("acf5", "acf5"), ("acf5_centered", "centered")):
            table = main.pivot(index="seed", columns="c", values=metric).sort_index()
            np.testing.assert_array_equal(first.index, table.index)
            np.testing.assert_allclose(first[column], table[1.0] - table[0.2], rtol=0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()

# Zhilin Andrew co-wrote this code with ChatGPT, which suggested ideas
# and hypotheses and implemented some of the functions.
