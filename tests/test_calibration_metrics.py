import unittest

from experiments.calibration_metrics import candidate_calibration


class CalibrationMetricsTests(unittest.TestCase):
    def test_candidate_ece_and_brier(self):
        scores = [
            {"account": "a", "merchant": "one", "confidence": 0.2},
            {"account": "a", "merchant": "two", "confidence": 0.8},
        ]
        labels = {("a", "one"): [False, False], ("a", "two"): [True, True]}
        result = candidate_calibration(scores, labels)
        self.assertEqual(
            {
                key: result[key]
                for key in ("candidates", "positive_candidates", "ece", "brier")
            },
            {"candidates": 2, "positive_candidates": 1, "ece": 0.2, "brier": 0.04},
        )
        self.assertEqual(
            result["reliability_bins"],
            [
                {
                    "bin": 2,
                    "count": 1,
                    "mean_confidence": 0.2,
                    "observed_positive_rate": 0,
                },
                {
                    "bin": 8,
                    "count": 1,
                    "mean_confidence": 0.8,
                    "observed_positive_rate": 1,
                },
            ],
        )


if __name__ == "__main__":
    unittest.main()
