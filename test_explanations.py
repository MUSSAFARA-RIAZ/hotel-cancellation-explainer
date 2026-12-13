from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
import explain as ex

ROOT = Path(ex.__file__).parent


class CourseChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = ex.load_context()
        cls.cfg = cls.ctx["cfg"]
        cls.x = pd.Series({
            c: cls.cfg["modes"][c] if c in cls.cfg["categories"]
            else cls.ctx["meta"]["numeric_ranges"][c]["median"]
            for c in cls.ctx["meta"]["features"]
        })

    def test_fidelity_limits(self):
        self.assertEqual([ex.fidelity_band(r) for r in (0.5, .501, .7, .701, .9, .901, np.nan)],
                         ["poor", "moderate", "moderate", "good", "good", "excellent", "undefined"])

    def test_neighbourhood(self):
        x = self.x.copy()
        x.update(pd.Series(dict(arrival_date_month="February", arrival_date_day_of_month=29,
                                adults=1, lead_time=0, days_in_waiting_list=0)))
        sd = self.cfg["feat_sd"]
        cats = list(self.cfg["categories"])
        for r in (.5, 1., 2.):
            z = ex.sample_zone(x, self.cfg, r, 5000, 42)
            self.assertEqual(len(z), 5000)
            self.assertTrue(((z[sd.index] - x[sd.index].astype(float)).abs() <= sd * r + 1e-10).all().all())
            self.assertTrue((z[self.cfg["int_features"]] % 1 == 0).all().all())
            self.assertTrue(((z[cats] != x[cats]).sum(axis=1) <= 1).all())
            self.assertTrue((z.adults + z.children + z.babies > 0).all())
            self.assertTrue((z.arrival_date_day_of_month <= z.arrival_date_month.map(ex.DAYS_IN_MONTH)).all())
            self.assertTrue((z.days_in_waiting_list <= z.lead_time).all())
            self.assertTrue((z.babies == x.babies).all())
            for a, b, pairs in self.cfg["valid_pairs"]:
                self.assertTrue(pd.MultiIndex.from_frame(z[[a, b]]).isin(pairs).all())
            for c in cats:
                self.assertTrue(z[c].isin(self.cfg["categories"][c]).all())

        # A valid held-out booking may be above the training maximum.
        x["adults"] = 55
        self.assertTrue((ex.sample_zone(x, self.cfg, 1., 5000, 42).adults == 55).all())

    def test_weekend_splits(self):
        for total in range(61):
            possible = {sum((start + j) % 7 >= 5 for j in range(total)) for start in range(7)}
            for weekend in range(total + 1):
                b = dict(self.x, stays_in_week_nights=total-weekend, stays_in_weekend_nights=weekend)
                self.assertEqual(bool(ex.violations(b)["nights"]), weekend not in possible)

    def test_fixed_settings(self):
        self.assertEqual(self.cfg["lime_radius"], 1.0)
        self.assertEqual(self.ctx["meta"]["threshold"], .5)
        results = pd.read_csv(ROOT / "experiments/final_test_metrics.csv")
        self.assertEqual(len(results), 4)
        self.assertTrue((results.threshold == .5).all())
        self.assertIsNone(self.ctx["pre"].named_transformers_["cat"].min_frequency)

    def test_surrogate_and_shap(self):
        x = self.x
        result = ex.explain_lime(self.ctx, x)
        z = ex.sample_zone(x, self.cfg, result["radius"], result["n_samples"], result["seed"])
        sd = self.cfg["feat_sd"]
        design = (z[sd.index] - x[sd.index].astype(float)) / sd
        for c in self.cfg["categories"]:
            design[c] = (z[c] == x[c]).astype(float) - 1
        y = ex.model_output(self.ctx, z)
        fit = result["local_pred"] + design @ result["coef"].fillna(0)
        self.assertAlmostEqual(result["r2"], 1 - ((y - fit)**2).sum() / ((y - y.mean())**2).sum())
        self.assertTrue(set(ex.top_k(result["coef"])).isdisjoint(result["fixed"]))
        s = ex.explain_shap(self.ctx, ex.to_frame(self.ctx, x))
        self.assertAlmostEqual(s["output"], result["black_box_pred"])
        self.assertLess(s["abs_error"], 1e-5)

    def test_form(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()

        def submit(**inputs):
            for key, value in inputs.items():
                app.number_input(key="in_" + key).set_value(value)
            next(b for b in app.button if "Predict" in b.label).click().run()
            self.assertFalse(app.exception)
            return {m.label: m.value for m in app.metric}

        for button in ("Typical booking", "Likely to stay", "Likely to cancel", "Typical booking"):
            next(b for b in app.button if b.label == button).click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertFalse(app.get("badge"))
        for lead, day, expected, label in [(5, 17, "49.82%", "Not cancelled"),
                                           (6, 25, "50.03%", "Cancelled")]:
            result = submit(lead_time=lead, arrival_date_day_of_month=day)
            self.assertEqual(result["Chance of cancellation"], expected)
            self.assertIn("Chance of staying", result)
            self.assertTrue(any(m.value.endswith("Predicted class: " + label) for m in app.markdown))
            self.assertTrue(any("50% or higher" in m.value for m in app.caption))
        self.assertNotIn("Chance of cancellation", submit(stays_in_weekend_nights=18, stays_in_week_nights=0))
        self.assertTrue(app.error)
        submit(stays_in_weekend_nights=1, stays_in_week_nights=2, lead_time=0, days_in_waiting_list=1)
        self.assertTrue(app.error)
        submit(days_in_waiting_list=0)
        self.assertFalse(app.error)
        self.assertNotIn("Chance of cancellation", submit(adults=0, children=0, babies=0))
        self.assertTrue(any("guest" in e.value for e in app.error))
        app.selectbox(key="in_arrival_date_month").set_value("February")
        self.assertNotIn("Chance of cancellation", submit(adults=2, arrival_date_day_of_month=30))
        self.assertTrue(any("February" in e.value for e in app.error))
        app.selectbox(key="in_hotel").set_value("City Hotel")
        app.selectbox(key="in_reserved_room_type").set_value("H")
        self.assertIn("Chance of cancellation", submit(arrival_date_day_of_month=29))
        self.assertTrue(any("training data has no example" in w.value for w in app.warning))
        app.selectbox(key="in_market_segment").set_value("Aviation")
        app.selectbox(key="in_distribution_channel").set_value("GDS")
        self.assertIn("Chance of cancellation", submit())
        self.assertEqual(sum("training data has no example" in w.value for w in app.warning), 2)
        self.assertFalse(app.error)


if __name__ == "__main__":
    unittest.main()
