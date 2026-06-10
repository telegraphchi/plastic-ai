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


if __name__ == "__main__":
    unittest.main()
