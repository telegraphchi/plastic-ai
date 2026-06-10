"""Scenario test: one person ('Maya') across a week of voice clips.

A concrete, readable story instead of a random trajectory: Maya records a calm
calibration session, then her mood and voice drift over the week (a stressful
stretch, then recovery, while her voice gradually changes -- e.g. a cold). The
static model is frozen on the calibration day; the plastic model keeps adapting.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scenario  # noqa: E402


class TestScenario(unittest.TestCase):
    def test_plastic_learns_maya_over_the_week(self):
        run = scenario.run()
        # Overall, the plastic model should beat the frozen static model.
        self.assertTrue(run["plastic_beats"])
        self.assertLess(run["plastic_late"], run["static_late"])

    def test_static_goes_stale_by_the_end_but_plastic_does_not(self):
        run = scenario.run()
        last_day = run["days"][-1]
        # By the final day (max drift), plastic should clearly out-track static.
        self.assertLess(last_day["plastic_mse"], last_day["static_mse"])

    def test_reproducible(self):
        a = scenario.run()
        b = scenario.run()
        self.assertAlmostEqual(a["plastic_late"], b["plastic_late"], places=10)


class TestRecoveryScenario(unittest.TestCase):
    """Drift rises then falls back to normal -- does plastic get stuck?"""

    def test_plastic_readapts_when_voice_returns_to_normal(self):
        r = scenario.run_recovery()
        days = r["days"]
        peak = max(days, key=lambda d: d["plastic_mse"])   # hardest (max-drift) day
        final = days[-1]                                   # voice fully back to normal
        # After the voice returns, the plastic model's error drops well below its
        # worst day -- it re-adapted instead of staying stuck on stale weights.
        self.assertLess(final["plastic_mse"], peak["plastic_mse"])
        self.assertLess(final["plastic_mse"], 0.3)         # genuinely accurate again

    def test_reproducible(self):
        self.assertAlmostEqual(scenario.run_recovery()["plastic_late"],
                               scenario.run_recovery()["plastic_late"], places=10)


if __name__ == "__main__":
    unittest.main()
