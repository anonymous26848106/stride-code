"""Checks of the method, the calibration and the generator, and a comparison with stored values."""
import csv
import gzip
import json
import unittest
from pathlib import Path

import numpy as np

from stride.calibration import calibrated_factor, clopper_pearson, order_statistic, run_score
from stride.effects import cumulative, irf
from stride.generator import draw_system
from stride.method import joint_band, plugin, rescale, stride
from stride.flag import FEATURES, pair_features
from stride.panel import DATA, load_panel
from stride.simulation import Setting, run_unit
from stride.skeleton import Skeleton, creates_cycle, damage_skeleton
from stride.topology import SETS, generate, load

ROOT = Path(__file__).resolve().parents[1]


def chain(T=400):
    """Two variables, 0 -> 1 within the period, no effect of 1 on 0."""
    rng = np.random.default_rng(0)
    x, e = np.zeros((T, 2)), rng.normal(size=(T, 2))
    for t in range(1, T):
        x[t, 0] = 0.3 * x[t - 1, 0] + e[t, 0]
        x[t, 1] = 0.8 * x[t, 0] + 0.3 * x[t - 1, 1] + e[t, 1]
    return x


class Effects(unittest.TestCase):
    def test_first_index_is_the_effect(self):
        B = np.zeros((2, 2, 2))
        B[0, 1, 0], B[1, 0, 0], B[1, 1, 1] = 0.8, 0.3, 0.3
        C = cumulative(irf(B, 4), 4)
        self.assertEqual(C[0, 1], 0)
        self.assertGreater(C[1, 0], 0.8)
        res = stride(chain(), Skeleton(2, oriented={(0, 1)}), 1, 4, 199, np.random.default_rng(1))
        self.assertGreater(res.lo[1, 0], 0)                         # the effect of 0 on 1
        self.assertTrue(res.lo[0, 1] <= 0 <= res.hi[0, 1])          # the effect of 1 on 0


class Method(unittest.TestCase):
    def setUp(self):
        self.system = draw_system(load("main", "design", 1)[0], 1, np.random.default_rng([1, 0]))
        self.data = self.system.simulate(40, np.random.default_rng([1, 2]))

    def test_without_stated_damage_it_is_the_plugin(self):
        skel = self.system.true_skeleton()
        a, b = (f(self.data, skel, 1, 4, 50, np.random.default_rng(3)) for f in (plugin, stride))
        np.testing.assert_array_equal(a.lo, b.lo)
        np.testing.assert_array_equal(a.hi, b.hi)

    def test_missing_edges_leave_no_effect_fixed_at_zero(self):
        skel = damage_skeleton(self.system.true_skeleton(), "missing", 0.5, np.random.default_rng(4), self.system.edge_lag)
        off = ~np.eye(14, dtype=bool)
        width = {f: (r.hi - r.lo)[off] for f in (plugin, stride) for r in [f(self.data, skel, 1, 4, 50, np.random.default_rng(3))]}
        self.assertGreater((width[plugin] == 0).sum(), 0)
        self.assertEqual((width[stride] == 0).sum(), 0)

    def test_input_is_not_changed_and_rescaling_keeps_the_midpoint(self):
        skel = damage_skeleton(self.system.true_skeleton(), "reversed", 0.5, np.random.default_rng(4), self.system.edge_lag)
        edges, data = set(skel.oriented), self.data.copy()
        res = stride(self.data, skel, 1, 4, 50, np.random.default_rng(3))
        self.assertEqual(edges, skel.oriented)
        np.testing.assert_array_equal(data, self.data)
        wide = rescale(res, 2.0)
        np.testing.assert_allclose(wide.lo + wide.hi, res.lo + res.hi)
        np.testing.assert_allclose(wide.hi - wide.lo, 2 * (res.hi - res.lo))
        self.assertEqual(rescale(res, None).status, "abstain")


    def test_joint_bands(self):
        res = stride(self.data, self.system.true_skeleton(), 1, 4, 199, np.random.default_rng(3))
        off, sizes = ~np.eye(14, dtype=bool), []
        for share in (0.0, 0.1):
            band = joint_band(res, share)
            moved = res.draws - res.draws.mean(axis=0) + res.C              # draws centred at the estimate
            outside = ((moved < band.lo) | (moved > band.hi))[:, off & (res.draws.std(axis=0) > 0)]
            self.assertAlmostEqual(float((outside.mean(axis=1) <= share).mean()), 0.9, delta=0.02)
            sizes.append((band.hi - band.lo)[off].mean())
        self.assertGreater(sizes[0], sizes[1])


class Flag(unittest.TestCase):
    def test_graph_features_follow_the_effect(self):
        skel = Skeleton(3, oriented={(0, 1), (1, 2)})
        res = stride(np.random.default_rng(0).normal(size=(60, 3)), skel, 1, 4, 50, np.random.default_rng(1))
        pairs = np.zeros((3, 3), dtype=bool)
        pairs[0, 2] = pairs[2, 0] = True                             # rows: effect of 2 on 0, effect of 0 on 2
        X = pair_features(res, skel, 60, 1, pairs)
        names = ("path", "path_length", "edge", "distance", "out_degree_cause", "in_degree_effect")
        against, along = X[:, [FEATURES.index(k) for k in names]].tolist()
        self.assertEqual(along, [1, 2, 0, 2, 1, 1])
        self.assertEqual(against, [0, 99, 0, 2, 0, 0])


class Calibration(unittest.TestCase):
    def test_score_allows_a_tenth_of_the_pairs(self):
        dist, half = np.arange(1.0, 21.0), np.ones(20)
        self.assertEqual(run_score(dist, half), 18.0)                # two of twenty pairs may be missed
        self.assertEqual(run_score(np.array([1.0, 2.0]), np.array([1.0, 0.0])), np.inf)

    def test_factor(self):
        scores = np.linspace(0.01, 1, 100)
        self.assertAlmostEqual(order_statistic(scores), 0.91)        # ceil(101 * 0.9) = 91
        self.assertIsNone(calibrated_factor([np.inf] * 20 + [1.0] * 80))
        self.assertIsNone(calibrated_factor([6.0] * 100))
        self.assertGreaterEqual(calibrated_factor([1.00001] * 100), 1.00001)

    def test_binomial_interval(self):
        lo, hi = clopper_pearson(495, 550)
        self.assertTrue(0.87 < lo < 0.9 < hi < 0.93)


class Simulation(unittest.TestCase):
    def test_topologies_are_those_of_the_seed(self):
        for name, (_, parts) in SETS.items():
            stored = [t for part in parts for t in load(name, part)]
            self.assertEqual({(t.id, t.part, t.edges) for t in generate(name)}, {(t.id, t.part, t.edges) for t in stored})

    def test_damage(self):
        system = draw_system(load("main", "design", 1)[0], 1, np.random.default_rng(0))
        true = system.true_skeleton()
        for kind, change in (("missing", -11), ("extra", 11), ("reversed", 0)):
            low, high = (damage_skeleton(true, kind, r, np.random.default_rng(5), system.edge_lag) for r in (0.2, 0.5))
            self.assertEqual(len(high.oriented), 21 + change)
            self.assertFalse(creates_cycle(high.oriented, 14))
            self.assertLessEqual(true.oriented ^ low.oriented, true.oriented ^ high.oriented)       # nested damage

    @unittest.skipUnless((DATA / "panel.csv").exists(), "the panel is not distributed")
    def test_panel(self):
        panel = load_panel()
        self.assertEqual((panel.X.shape, len(panel.edges), sum(panel.observed)), ((19, 14), 21, 7))
        np.testing.assert_allclose(panel.X.std(axis=0, ddof=1), 1)

    def test_scores_match_the_stored_results(self):
        """The first calibration topology of the main and of the feedback simulator, run again."""
        stored = {}
        with gzip.open(ROOT / "results" / "topology_scores.csv.gz", "rt", newline="") as f:
            for r in csv.DictReader(f):
                if r["topology"] == "0" and r["method"] == "stride":
                    stored[r["run"], int(r["T"]), r["damage"]] = float(r["score"])
        for run, name, seed, setting in (("main_p1_calibration", "main", 20761116, Setting(1, (19, 40))),
                                         ("main_p2_calibration", "main", 20761116, Setting(2, (40,))),
                                         ("feedback_calibration", "recalibration", 20761227, Setting(1, (40,), feedback=True))):
            records = run_unit(load(name, "calibration", 1)[0], seed, setting)
            for T in setting.T:
                for kind in {r["kind"] for r in records}:
                    new = max(run_score(r["dist"], r["half"]) if r["ok"] else np.inf for r in records if (r["T"], r["kind"]) == (T, kind))
                    np.testing.assert_allclose(new, stored[run, T, kind], rtol=1e-4)

    def test_factors_follow_from_the_stored_scores(self):
        scores = {}
        with gzip.open(ROOT / "results" / "topology_scores.csv.gz", "rt", newline="") as f:
            for r in csv.DictReader(f):
                if r["run"].endswith("_calibration"):
                    scores.setdefault((r["run"].removesuffix("_calibration"), r["method"], r["T"], r["damage"]), []).append(float(r["score"]))
        factors = json.loads((ROOT / "results" / "factors.json").read_text())
        for (run, method, T, kind), s in scores.items():
            c, new = factors[run][method][T][kind], calibrated_factor(s, 2000 if method == "stride" else 1000)
            self.assertEqual(c is None, new is None)
            if c is not None:
                self.assertAlmostEqual(c, new, delta=0.0011)         # the scores are stored with six digits


if __name__ == "__main__":
    unittest.main()
