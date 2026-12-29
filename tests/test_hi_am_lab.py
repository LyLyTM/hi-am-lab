import os
import sys
import unittest
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hi_am_lab import (  # noqa: E402
    COMPACT_BEST,
    COMPACT_WORST,
    FAST_WAM,
    HI_AM,
    HI_AM_PARAMS_B,
    HI_AM_PRETRAINED,
    OPENWAM,
    REAL_SUITE_A,
    REAL_SUITE_B,
    breakeven_steps,
    compute_proxy,
    episodes_to_resolve,
    failure_cut,
    failure_rate,
    gap_points,
    gap_rounding_bounds,
    min_denominator,
    points_per_billion,
    pooled_bounds,
    rounding_interval,
    size_ratio,
    weight_gb,
    wilson_interval,
)


class TestHiAmCensus(unittest.TestCase):
    def test_size_ratio(self):
        self.assertEqual(size_ratio(), Fraction(20, 3))
        self.assertEqual(HI_AM_PARAMS_B / 6, Fraction(3, 20))  # 15% of 6B

    def test_gap_over_fast_wam(self):
        self.assertEqual(gap_points(HI_AM, FAST_WAM), Fraction(143, 10))
        self.assertEqual(failure_cut(HI_AM, FAST_WAM), Fraction(13, 42))

    def test_gap_over_openwam_is_tiny(self):
        self.assertEqual(gap_points(HI_AM, OPENWAM), Fraction(2, 5))
        self.assertEqual(failure_cut(HI_AM, OPENWAM), Fraction(4, 323))

    def test_openwam_gap_survives_rounding(self):
        lo, hi = gap_rounding_bounds(HI_AM, OPENWAM)
        self.assertEqual((lo, hi), (Fraction(3, 10), Fraction(1, 2)))
        self.assertGreater(lo, 0)

    def test_pretraining_lift(self):
        self.assertEqual(gap_points(HI_AM_PRETRAINED, HI_AM), Fraction(141, 10))
        self.assertEqual(failure_cut(HI_AM_PRETRAINED, HI_AM), Fraction(141, 319))

    def test_lift_is_35x_openwam_margin(self):
        lift = gap_points(HI_AM_PRETRAINED, HI_AM)
        margin = gap_points(HI_AM, OPENWAM)
        self.assertEqual(lift / margin, Fraction(141, 4))

    def test_lift_nearly_equals_fast_wam_gap(self):
        lift = gap_points(HI_AM_PRETRAINED, HI_AM)
        gap = gap_points(HI_AM, FAST_WAM)
        self.assertEqual(gap - lift, Fraction(1, 5))  # 14.3 vs 14.1

    def test_compact_spread(self):
        self.assertEqual(gap_points(COMPACT_BEST, COMPACT_WORST), Fraction(33))
        self.assertEqual(HI_AM / COMPACT_WORST, Fraction(681, 253))
        self.assertEqual(gap_points(HI_AM, COMPACT_BEST), Fraction(49, 5))

    def test_points_per_billion(self):
        self.assertEqual(points_per_billion(HI_AM, HI_AM_PARAMS_B), Fraction(227, 3))
        self.assertEqual(points_per_billion(FAST_WAM, 6), Fraction(269, 30))
        ratio = points_per_billion(HI_AM, HI_AM_PARAMS_B) / points_per_billion(FAST_WAM, 6)
        self.assertEqual(ratio, Fraction(2270, 269))

    def test_weight_footprint_toy(self):
        self.assertEqual(weight_gb(HI_AM_PARAMS_B), Fraction(9, 5))   # 1.8 GB BF16
        self.assertEqual(weight_gb(6), Fraction(12))
        self.assertEqual(weight_gb(HI_AM_PARAMS_B, 1), Fraction(9, 10))  # INT8

    def test_compute_proxy_breakeven(self):
        self.assertEqual(compute_proxy(HI_AM_PARAMS_B, 2), Fraction(9, 5))
        # A 6B model matches Hi-AM's proxy compute at 0.3 steps: even a
        # single-step 6B pass costs 10/3x the proxy.
        self.assertEqual(breakeven_steps(6, HI_AM_PARAMS_B, 2), Fraction(3, 10))
        self.assertEqual(compute_proxy(6, 1) / compute_proxy(HI_AM_PARAMS_B, 2),
                         Fraction(10, 3))

    def test_real_suites(self):
        self.assertEqual(gap_points(REAL_SUITE_A, REAL_SUITE_B), Fraction(15))
        self.assertEqual(failure_rate(REAL_SUITE_B) / failure_rate(REAL_SUITE_A),
                         Fraction(2))  # failure rate exactly doubles
        lo, mid, hi = pooled_bounds(REAL_SUITE_A, REAL_SUITE_B)
        self.assertEqual((lo, mid, hi), (Fraction(70), Fraction(155, 2), Fraction(85)))

    def test_min_denominators(self):
        self.assertEqual(min_denominator(REAL_SUITE_A), 20)   # 17/20
        self.assertEqual(min_denominator(REAL_SUITE_B), 10)   # 7/10
        self.assertEqual(min_denominator(HI_AM), 1000)        # 681/1000 if a raw count

    def test_rounding_interval(self):
        lo, hi = rounding_interval(HI_AM)
        self.assertEqual((lo, hi), (Fraction(1361, 20), Fraction(1363, 20)))

    def test_episodes_to_resolve_toy(self):
        # 0.4-point margin needs ~10^5 episodes/arm unpaired; 14.3 points ~10^2.
        self.assertGreater(episodes_to_resolve(0.004), 100_000)
        self.assertLess(episodes_to_resolve(0.143), 100)
        self.assertLess(episodes_to_resolve(0.098), 200)

    def test_wilson_toy_small_real_suite(self):
        lo, hi = wilson_interval(17, 20)  # 85% at smallest denominator
        self.assertLess(lo, 0.65)
        self.assertGreater(hi, 0.93)

    def test_pretrained_headroom(self):
        self.assertEqual(failure_rate(HI_AM_PRETRAINED), Fraction(89, 5))  # 17.8%
        self.assertEqual(gap_points(HI_AM_PRETRAINED, OPENWAM), Fraction(29, 2))


if __name__ == "__main__":
    unittest.main()
