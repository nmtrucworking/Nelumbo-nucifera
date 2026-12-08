"""Verify split isolation, valid tight labels, and cache contracts for dense synthesis."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.lotus_dataset import NAMES, digest, prepare_dataset
from scripts.lotus_dense_synthesis import prepare_dense_dataset


class DenseSynthesisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'dataset'
        # Build distinct-color single-seed synthetic source images per split (size 256x256).
        for cid, name in enumerate(NAMES):
            base_color = [(40, 180, 40), (30, 120, 180), (20, 20, 30)][cid]
            for i in range(5):
                c = (base_color[0] + i * 2, base_color[1] + i * 2, base_color[2] + i * 2)
                self._make_sample(name, f'{name}_{i}', c, cid)
        # Test split uses bright blue marker color that must NEVER appear in train/val cutouts.
        self._make_sample('test', 'test_0', (240, 30, 30), 0)

    def _make_sample(self, folder: str, stem: str, bgr: tuple[int, int, int], cid: int):
        path = self.source / folder / f'{stem}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        img = np.full((256, 256, 3), (210, 210, 210), dtype=np.uint8)
        # Draw an oval seed centered at (128, 128) with subtle shading.
        cv2.ellipse(img, (128, 128), (44, 34), 15, 0, 360, bgr, -1)
        cv2.imwrite(str(path), img)
        rec = dict(sha256=digest(path), width=256, height=256, boxes=[[cid, 80, 90, 176, 166]])
        path.with_suffix('.json').write_text(json.dumps(rec))

    def test_split_isolation_and_valid_yolo_labels(self):
        base = self.root / 'yolo_base'
        prepare_dataset(base, self.source, seed=42)
        dense = self.root / 'yolo_dense'
        manifest = prepare_dense_dataset(base, dense, train_synth_count=8, val_synth_count=4, size=256, seed=42)

        self.assertEqual(manifest['counts']['train_real'], 12)
        self.assertEqual(manifest['counts']['train_synth'], 8)
        self.assertGreaterEqual(manifest['counts']['train_hard_negative_only'], 1)
        self.assertGreater(sum(manifest['distractors_train_synth'].values()), 0)
        self.assertEqual(manifest['counts']['val_real'], 3)
        self.assertEqual(manifest['counts']['val_dense'], 4)
        self.assertEqual(manifest['counts']['val_combined'], 7)
        self.assertEqual(manifest['counts']['test'], 1)

        # Ensure zero test pixels leaked into synthesized train or val_dense images.
        for folder in ('train', 'val_dense'):
            for img_path in (dense / 'images' / folder).glob('synth_*.jpg'):
                arr = cv2.imread(str(img_path))
                # Test split seed had B=240, G=30, R=30; train/val never have B > 200 with R < 50.
                blue_test_pixels = ((arr[:, :, 0] > 210) & (arr[:, :, 2] < 60)).sum()
                self.assertEqual(int(blue_test_pixels), 0, f'Test leakage detected in {img_path}')

                lbl_lines = (dense / 'labels' / folder / f'{img_path.stem}.txt').read_text().splitlines()
                for line in lbl_lines:
                    cid, xc, yc, bw, bh = map(float, line.split())
                    self.assertIn(int(cid), (0, 1, 2))
                    self.assertTrue(0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0)
                    self.assertTrue(0.0 < bw <= 1.0 and 0.0 < bh <= 1.0)

        # Cache reuse must return identical manifest without rebuilding.
        cached = prepare_dense_dataset(base, dense, train_synth_count=8, val_synth_count=4, size=256, seed=42)
        self.assertEqual(cached['synthesis_fingerprint'], manifest['synthesis_fingerprint'])
        self.assertIn('lighting_regimes_train_synth', manifest)
        self.assertEqual(sum(manifest['lighting_regimes_train_synth'].values()), 8)

        # Stale policy/settings must raise by default, and rebuild cleanly when rebuild_on_mismatch=True.
        with self.assertRaisesRegex(ValueError, 'different settings or policy'):
            prepare_dense_dataset(base, dense, train_synth_count=6, val_synth_count=4, size=256, seed=42)
        rebuilt = prepare_dense_dataset(
            base, dense, train_synth_count=6, val_synth_count=4, size=256, seed=42, rebuild_on_mismatch=True,
        )
        self.assertEqual(rebuilt['counts']['train_synth'], 6)
        self.assertNotEqual(rebuilt['synthesis_fingerprint'], manifest['synthesis_fingerprint'])


if __name__ == '__main__':
    unittest.main()
