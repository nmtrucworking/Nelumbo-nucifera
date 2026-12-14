"""Verify split isolation, stratified regimes, provenance, audit integrity, and cache contracts for dense synthesis."""
from collections import Counter
import json
import tempfile
import unittest
import random
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np

from scripts.lotus_dataset import NAMES, digest, prepare_dataset
from scripts.lotus_dense_synthesis import (
    allocate_scene_regimes,
    APPEARANCE_POLICY,
    APPEARANCE_V2_POLICY,
    apply_appearance_photometry,
    apply_appearance_photometry_v2,
    sample_appearance_lighting,
    sample_appearance_lighting_v2,
    inspect_cutout_extraction,
    _apply_seed_photometry,
    audit_cutout_pool,
    audit_dense_dataset,
    evaluate_photometry_and_distractors,
    prepare_dense_dataset,
    prepare_synthesis_pool,
    synthesize_scene_stages,
)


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

        # Cache reuse must verify integrity and return identical manifest without rebuilding.
        audited, fp = audit_dense_dataset(dense, base_dir=base)
        self.assertEqual(fp, manifest['synthesis_fingerprint'])
        self.assertEqual(audited['counts'], manifest['counts'])

        samples_file = dense / 'synthetic_samples.jsonl'
        self.assertTrue(samples_file.is_file())
        sample_rows = [json.loads(ln) for ln in samples_file.read_text().splitlines() if ln.strip()]
        self.assertEqual(len(sample_rows), 8 + 4)
        self.assertTrue(all('scene_seed' in r and 'instances' in r and 'image_sha256' in r for r in sample_rows))

        cached = prepare_dense_dataset(base, dense, train_synth_count=8, val_synth_count=4, size=256, seed=42)
        self.assertEqual(cached['synthesis_fingerprint'], manifest['synthesis_fingerprint'])
        self.assertIn('lighting_regimes_train_synth', manifest)
        self.assertEqual(sum(manifest['lighting_regimes_train_synth'].values()), 8)

        # File tampering inside cache must be caught by audit_dense_dataset and prepare_dense_dataset.
        extra_file = dense / 'labels/train/extra_unmanifested.txt'
        extra_file.write_text('')
        with self.assertRaisesRegex(ValueError, 'Corrupted dense dataset cache'):
            prepare_dense_dataset(base, dense, train_synth_count=8, val_synth_count=4, size=256, seed=42)
        recovered = prepare_dense_dataset(
            base, dense, train_synth_count=8, val_synth_count=4, size=256, seed=42, rebuild_on_mismatch=True,
        )
        self.assertEqual(recovered['counts']['train_synth'], 8)
        self.assertFalse(extra_file.exists())

        # Stale policy/settings must raise by default, and rebuild cleanly when rebuild_on_mismatch=True.
        with self.assertRaisesRegex(ValueError, 'different settings or policy'):
            prepare_dense_dataset(base, dense, train_synth_count=6, val_synth_count=4, size=256, seed=42)
        rebuilt = prepare_dense_dataset(
            base, dense, train_synth_count=6, val_synth_count=4, size=256, seed=42, rebuild_on_mismatch=True,
        )
        self.assertEqual(rebuilt['counts']['train_synth'], 6)
        self.assertNotEqual(rebuilt['synthesis_fingerprint'], manifest['synthesis_fingerprint'])

    def test_stratified_regime_allocation_preserves_minority_negatives(self):
        val_80 = Counter(allocate_scene_regimes(80, seed=1042))
        self.assertEqual(sum(val_80.values()), 80)
        self.assertEqual(val_80['hard_negative'], 11)
        self.assertEqual(val_80['negative'], 2)
        self.assertEqual(val_80['pile'], 21)
        self.assertEqual(val_80['cluster'], 17)
        self.assertEqual(val_80['mixed'], 21)
        self.assertEqual(val_80['sparse_small'], 8)

        train_600 = Counter(allocate_scene_regimes(600, seed=42))
        self.assertEqual(
            dict(train_600),
            {'pile': 156, 'cluster': 132, 'mixed': 156, 'sparse_small': 60, 'hard_negative': 84, 'negative': 12},
        )

    def test_appearance_profile_keeps_multiseed_without_foreign_objects(self):
        base, dense = self.root / 'base', self.root / 'appearance'
        prepare_dataset(base, self.source)
        with patch('scripts.lotus_dense_synthesis._sample_distractor', side_effect=AssertionError('foreign object generated')):
            manifest = prepare_dense_dataset(base, dense, train_synth_count=4, val_synth_count=2,
                                             size=256, include_distractors=False)
        self.assertEqual(manifest['policy'], APPEARANCE_POLICY)
        self.assertFalse(manifest['distractors_train_synth'])
        self.assertFalse(manifest['distractors_val_dense'])
        schedule = allocate_scene_regimes(600, include_distractors=False)
        self.assertEqual(len(schedule), 600)
        self.assertTrue(set(schedule) <= {'pile','cluster','mixed','sparse_small'})
        samples = [json.loads(s) for s in (dense/'synthetic_samples.jsonl').read_text().splitlines()]
        self.assertTrue(all(not s['distractors'] and s['instances'] for s in samples))
        self.assertTrue(all(s['photometry_policy'] == 'class_independent_chroma_v1' for s in samples))
        self.assertTrue(all(s['wb_bgr'] == [1.,1.,1.] for s in samples))
        self.assertTrue(any(len(s['instances']) > 1 for s in samples))
        audit_dense_dataset(dense, base_dir=base, expected_policy=manifest['policy'])
        # The default old profile must refuse to reuse the appearance-only cache.
        with self.assertRaisesRegex(ValueError, 'different settings or policy'):
            prepare_dense_dataset(base, dense, train_synth_count=4, val_synth_count=2, size=256)

    def test_appearance_photometry_cannot_use_class_label_or_shift_chromaticity(self):
        rng = np.random.default_rng(42)
        bgr = rng.integers(32, 256, (40, 50, 3), dtype=np.uint8)
        for seed in range(10):
            light = sample_appearance_lighting(seed)
            outputs = [_apply_seed_photometry(bgr, cid, (33.,190.,110.), random.Random(seed), light)
                       for cid in range(3)]
            self.assertTrue(all(np.array_equal(outputs[0], out) for out in outputs[1:]))
            # Per-pixel normalized BGR is invariant up to <=1 uint8 rounding level.
            before = bgr.astype(float) / bgr.sum(axis=2, keepdims=True)
            after = outputs[0].astype(float) / outputs[0].sum(axis=2, keepdims=True)
            self.assertLess(np.abs(before-after).max(), .01)
            self.assertLessEqual(outputs[0].max(), 254)
            self.assertTrue(np.array_equal(outputs[0], apply_appearance_photometry(bgr,light)))

    def test_appearance_v2_scene_lighting_is_class_independent_and_lifts_dark_seeds(self):
        rng = np.random.default_rng(7)
        bgr = rng.integers(32, 240, (40, 50, 3), dtype=np.uint8)
        dark_patch = np.full((16, 16, 3), (20, 22, 26), dtype=np.uint8)
        regimes = set()
        lifted_vals = []
        for seed in range(24):
            light = sample_appearance_lighting_v2(seed)
            regimes.add(light['lighting_regime'])
            outputs = [_apply_seed_photometry(bgr, cid, (33., 190., 110.), random.Random(seed), light)
                       for cid in range(3)]
            self.assertTrue(all(np.array_equal(outputs[0], out) for out in outputs[1:]))
            self.assertTrue(np.array_equal(outputs[0], apply_appearance_photometry_v2(bgr, light)))
            lifted_vals.append(float(apply_appearance_photometry_v2(dark_patch, light).max()))
        self.assertGreaterEqual(len(regimes), 3)
        self.assertGreater(max(lifted_vals), 38.0)

        base, dense = self.root / 'base_v2', self.root / 'appearance_v2'
        prepare_dataset(base, self.source)
        with patch('scripts.lotus_dense_synthesis._sample_distractor', side_effect=AssertionError('foreign object generated')):
            manifest = prepare_dense_dataset(
                base, dense, train_synth_count=4, val_synth_count=2,
                size=256, include_distractors=False, appearance_mode='chroma_v2',
            )
        self.assertEqual(manifest['policy'], APPEARANCE_V2_POLICY)
        self.assertEqual(manifest['photometry_policy'], 'class_independent_chroma_v2')
        self.assertFalse(manifest['distractors_train_synth'])
        self.assertFalse(manifest['distractors_val_dense'])
        samples = [json.loads(s) for s in (dense / 'synthetic_samples.jsonl').read_text().splitlines()]
        self.assertTrue(all(s['photometry_policy'] == 'class_independent_chroma_v2' for s in samples))
        audit_dense_dataset(dense, base_dir=base, expected_policy=APPEARANCE_V2_POLICY)

    def test_appearance_cutout_mask_does_not_depend_on_label(self):
        image = cv2.imread(str(self.source/NAMES[0]/f'{NAMES[0]}_0.png'))
        masks = []
        for cid in range(3):
            info = inspect_cutout_extraction(image, [cid,80,90,176,166],
                                            class_independent=True, rng_seed=42, return_arrays=True)
            self.assertTrue(info['accepted'])
            masks.append(info['alpha'])
        self.assertTrue(all(np.array_equal(masks[0], mask) for mask in masks[1:]))

    def test_public_pool_and_stage_helpers_refuse_test_split(self):
        base = self.root / 'yolo_base'
        prepare_dataset(base, self.source, seed=42)
        with self.assertRaisesRegex(ValueError, 'restricted to train/val'):
            prepare_synthesis_pool(base, 'test')
        with self.assertRaisesRegex(ValueError, 'restricted to train/val'):
            audit_cutout_pool(base, 'test')

        diag = audit_cutout_pool(base, 'train')
        self.assertEqual(len(diag), 12)
        self.assertTrue(all(d['accepted'] and d['med_hsv'] is not None and d['med_lab'] is not None for d in diag))

        cutouts, bgs = prepare_synthesis_pool(base, 'train', max_records=6)
        by_class = {c: [x for x in cutouts if x['class_id'] == c] for c in range(3)}
        staged = synthesize_scene_stages(by_class, bgs, size=256, seed=7, regime='cluster')
        for key in ('canvas_bg', 'canvas_pre_distractors', 'canvas_seeds_3d_ao', 'canvas_final'):
            self.assertEqual(staged['stages'][key].shape, (256, 256, 3))
        self.assertTrue(all(0.0 < inst['visible_ratio'] <= 1.0 for inst in staged['instances']))

        photo = evaluate_photometry_and_distractors(cutouts[:3], seed=42, n_distractors=25, ref_size=96.0)
        self.assertEqual(len(photo['seed_photometry']), 3 * 5)
        self.assertEqual(len(photo['distractors']), 25)


if __name__ == '__main__':
    unittest.main()
