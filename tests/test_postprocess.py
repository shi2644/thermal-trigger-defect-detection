"""后处理链路单元测试：事件合并、时间容差匹配、一对一约束。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.postprocess import (
    Interval,
    match_intervals_to_intervals,
    match_intervals_to_points,
    probs_to_intervals,
    smooth_probs,
)


class TestProbsToIntervals(unittest.TestCase):
    def test_merges_adjacent_positive_windows(self):
        ts = np.arange(10, dtype=float)
        probs = np.zeros(10)
        probs[2:4] = 0.9
        probs[5:7] = 0.8
        intervals = probs_to_intervals(
            ts, probs, threshold=0.5, window_s=2.0, merge_gap=2.0
        )
        # [2,5) 与 [5,8) 首尾相接 → 合并为 [2,8)
        self.assertEqual(len(intervals), 1)
        self.assertAlmostEqual(intervals[0].start, 2.0)
        self.assertAlmostEqual(intervals[0].end, 8.0)
        self.assertAlmostEqual(intervals[0].score, 0.9)

    def test_gap_larger_than_merge_gap_kept_separate(self):
        ts = np.arange(12, dtype=float)
        probs = np.zeros(12)
        probs[2:4] = 0.9
        probs[7:9] = 0.9
        intervals = probs_to_intervals(
            ts, probs, threshold=0.5, window_s=2.0, merge_gap=1.0
        )
        self.assertEqual(len(intervals), 2)
        self.assertAlmostEqual(intervals[0].start, 2.0)
        self.assertAlmostEqual(intervals[0].end, 5.0)
        self.assertAlmostEqual(intervals[1].start, 7.0)
        self.assertAlmostEqual(intervals[1].end, 10.0)

    def test_min_event_duration_filters_flicker(self):
        ts = np.arange(10, dtype=float)
        probs = np.zeros(10)
        probs[3] = 0.9  # 单点抖动 → 区间 [3,5) 长 2s
        probs[8] = 0.9
        intervals = probs_to_intervals(
            ts, probs, threshold=0.5, window_s=2.0, merge_gap=0.0, min_event_s=2.5
        )
        self.assertEqual(intervals, [])

    def test_threshold_is_inclusive(self):
        ts = np.arange(5, dtype=float)
        probs = np.array([0.2, 0.5, 0.49, 0.1, 0.0])
        intervals = probs_to_intervals(ts, probs, threshold=0.5, window_s=2.0)
        self.assertEqual(len(intervals), 1)
        self.assertAlmostEqual(intervals[0].start, 1.0)


class TestMatching(unittest.TestCase):
    def test_point_matching_with_tolerance(self):
        intervals = [Interval(10, 12), Interval(20, 22)]
        points = np.array([11.5, 23.9, 30.0])
        result = match_intervals_to_points(intervals, points, tolerance=2.0)
        self.assertEqual(len(result["matches"]), 2)
        self.assertEqual(result["unmatched_points"], [2])

    def test_one_to_one_constraint(self):
        intervals = [Interval(10, 12)]
        points = np.array([10.1, 13.9])  # 两个点都在容差内
        result = match_intervals_to_points(intervals, points, tolerance=2.0)
        self.assertEqual(len(result["matches"]), 1)
        self.assertEqual(len(result["unmatched_points"]), 1)

    def test_outside_tolerance_not_matched(self):
        intervals = [Interval(10, 12)]
        points = np.array([14.1])
        result = match_intervals_to_points(intervals, points, tolerance=2.0)
        self.assertEqual(result["matches"], [])
        self.assertEqual(result["unmatched_intervals"], [0])
        self.assertEqual(result["unmatched_points"], [0])

    def test_nearest_pair_wins_greedy(self):
        intervals = [Interval(10, 12), Interval(11, 13)]
        points = np.array([11.9])
        result = match_intervals_to_points(intervals, points, tolerance=2.0)
        # 距离 0 的 interval 0 先匹配
        self.assertEqual(result["matches"], [(0, 0, 0.0)])

    def test_interval_to_interval_overlap_and_gap(self):
        a = [Interval(0, 2), Interval(5, 6), Interval(20, 21)]
        b = [Interval(1.5, 3), Interval(7, 8), Interval(30, 31)]
        result = match_intervals_to_intervals(a, b, tolerance=1.0)
        # 0↔0 重叠；1↔1 间隔 1s；2↔2 间隔 9s 不匹配
        self.assertEqual(len(result["matches"]), 2)
        self.assertEqual(result["unmatched_a"], [2])
        self.assertEqual(result["unmatched_b"], [2])


class TestSmoothing(unittest.TestCase):
    def test_smoothing_preserves_length_and_edges(self):
        probs = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
        smoothed = smooth_probs(probs, window=3)
        self.assertEqual(len(smoothed), len(probs))
        self.assertTrue(np.all(smoothed >= 0) and np.all(smoothed <= 1))
        self.assertAlmostEqual(smoothed[2], 1 / 3, places=6)

    def test_window_one_is_identity(self):
        probs = np.array([0.1, 0.9, 0.4])
        np.testing.assert_allclose(smooth_probs(probs, 1), probs)


if __name__ == "__main__":
    unittest.main()
