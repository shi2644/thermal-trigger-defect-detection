"""合成数据生成器与特征提取的冒烟测试（小规模临时目录）。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import WINDOW_FEATURES, extract_device_features
from src.synthetic import (
    generate_dataset,
    load_frames,
    load_labels,
    load_pir,
)


def _tiny_cfg(root: Path) -> dict:
    return {
        "seed": 7,
        "data": {
            "root": str(root / "data"),
            "fps": 2,
            "duration_s": 40,
            "image_size": 32,
            "regions": ["CN", "EU"],
            "devices_per_region": 1,
            "test_region": "EU",
            "val_device": "CN-01",
            "window_s": 2,
            "stride_s": 1,
            "temp_min": -10.0,
            "temp_max": 90.0,
            "positive_frame_ratio": 0.5,
        },
        "outputs": {"root": str(root / "outputs")},
    }


class TestSyntheticDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.cfg = _tiny_cfg(cls.root)
        cls.summary = generate_dataset(cls.cfg, force=True, verbose=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_summary_and_splits(self):
        self.assertEqual(self.summary["n_devices"], 2)
        self.assertEqual(self.summary["splits"], {"test": 1, "val": 1})
        self.assertEqual(self.summary["n_frames"], 2 * 80)

    def test_frame_shape_and_dtype(self):
        frames = load_frames(self.cfg, "CN-01")
        self.assertEqual(frames.shape, (80, 32, 32))
        self.assertEqual(frames.dtype, np.uint8)

    def test_labels_aligned(self):
        labels = load_labels(self.cfg, "CN-01")
        self.assertEqual(labels["frame_visible"].shape, (80,))
        self.assertEqual(labels["should_trigger"].shape, (40,))
        # 帧级标签聚合后应与逐秒标签一致
        agg = labels["frame_visible"].reshape(40, 2).any(axis=1)
        np.testing.assert_array_equal(agg, labels["should_trigger"])

    def test_pir_times_in_range(self):
        pir = load_pir(self.cfg, "CN-01")
        self.assertTrue(np.all(pir >= 0))
        self.assertTrue(np.all(pir <= 40))

    def test_feature_extraction(self):
        df = extract_device_features(self.cfg, "CN-01")
        self.assertEqual(len(df), 39)  # 40s - 2s 窗口 + 1
        for col in WINDOW_FEATURES:
            self.assertIn(col, df.columns)
        self.assertTrue(df["label"].isin([0.0, 1.0]).all())


if __name__ == "__main__":
    unittest.main()
