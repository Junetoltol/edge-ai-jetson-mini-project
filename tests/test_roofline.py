import unittest

from src.roofline import (
    achieved_performance_tflops,
    ideal_arithmetic_intensity,
    measured_arithmetic_intensity,
    operation_flops,
    ridge_point,
)


class RooflineTest(unittest.TestCase):
    def test_ridge(self):
        self.assertAlmostEqual(ridge_point(), 166.015625)

    def test_b384_flops(self):
        self.assertEqual(operation_flops(384), 9_663_676_416)

    def test_theoretical_b192_ai(self):
        self.assertAlmostEqual(ideal_arithmetic_intensity(192), 170.6666666667)

    def test_repeated_b384_metrics(self):
        self.assertAlmostEqual(measured_arithmetic_intensity(384, 63.248), 152.790, places=2)
        self.assertAlmostEqual(achieved_performance_tflops(384, 1004.896), 9.6166, places=3)


if __name__ == "__main__":
    unittest.main()

