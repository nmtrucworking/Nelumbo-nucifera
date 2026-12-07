"""Verify stratified test subset partition, dataset non-mutation, error attribution, and notebook syntax."""
import ast
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from PIL import Image

from scripts.lotus_dataset import NAMES, audit_dataset, digest, prepare_dataset
from scripts.lotus_test_subsets import (
    TEST_IMPURITY_IMAGES,
    aggregate_subset_diagnostics,
    classify_test_source,
    resolve_test_manifest,
    stage_yolo_test_subsets,
    summarize_image_diagnostics,
    summarize_test_subsets,
)


class TestSubsetAnalysisTests(unittest.TestCase):
    def test_real_v3_manifest_partition_invariants(self):
        repo_root = Path(__file__).resolve().parent.parent
        export_dir = repo_root / 'yolo_dataset_v3_crop2048'
        if not (export_dir / 'manifest.json').is_file():
            self.skipTest('yolo_dataset_v3_crop2048 not present')

        manifest, before_fp = audit_dataset(export_dir)
        test_names = {Path(r['source']).name for r in manifest['splits']['test']}
        self.assertEqual(len(test_names), 102)
        self.assertTrue(TEST_IMPURITY_IMAGES.issubset(test_names))
        self.assertEqual(len(TEST_IMPURITY_IMAGES), 26)

        summary_df = summarize_test_subsets(manifest)
        by_sub = summary_df.set_index('subset')
        self.assertEqual(int(by_sub.loc['all', 'images']), 102)
        self.assertEqual(int(by_sub.loc['clean', 'images']), 76)
        self.assertEqual(int(by_sub.loc['with_impurities', 'images']), 26)
        self.assertEqual(int(by_sub.loc['clean_single', 'images']), 28)
        self.assertEqual(int(by_sub.loc['clean_multi', 'images']), 48)
        self.assertEqual(
            int(by_sub.loc['clean', 'total_gt_boxes']) + int(by_sub.loc['with_impurities', 'total_gt_boxes']),
            int(by_sub.loc['all', 'total_gt_boxes']),
        )

        # Ensure audit fingerprint remains completely unchanged.
        _, after_fp = audit_dataset(export_dir)
        self.assertEqual(before_fp, after_fp)

    def test_staging_protects_export_directory_and_links_subsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'dataset'
            for cid, name in enumerate(NAMES):
                for i in range(4):
                    p = source / name / f'{name}_{i}.png'
                    p.parent.mkdir(parents=True, exist_ok=True)
                    Image.new('RGB', (32, 32), (cid * 50 + i + 5, 80, 100)).save(p)
                    p.with_suffix('.json').write_text(json.dumps({
                        'sha256': digest(p), 'width': 32, 'height': 32,
                        'boxes': [[cid, 2, 2, 20, 20]],
                    }))

            # Create 3 test images: 1 clean single, 1 clean multi, 1 impurity multi (using canonical impurity filename).
            cases = [
                ('immature_0020.jpg', (210, 40, 40), [[0, 2, 2, 14, 14]]),
                ('test_001.jpg', (220, 50, 40), [[0, 2, 2, 12, 12], [1, 16, 16, 28, 28]]),
                ('test-01_01.jpg', (230, 60, 40), [[0, 2, 2, 12, 12], [2, 16, 16, 28, 28]]),
            ]
            for fname, color, boxes in cases:
                p = source / 'test' / fname
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (32, 32), color).save(p, quality=98)
                p.with_suffix('.json').write_text(json.dumps({
                    'sha256': digest(p), 'width': 32, 'height': 32, 'boxes': boxes,
                }))

            export = root / 'yolo_export'
            prepare_dataset(export, source)
            _, fp_before = audit_dataset(export)

            # Staging inside export must be rejected.
            with self.assertRaisesRegex(ValueError, 'outside data_dir'):
                stage_yolo_test_subsets(export, export / '_bad_stage')

            stage_dir = root / 'eval_stage'
            yamls = stage_yolo_test_subsets(export, stage_dir)
            self.assertEqual(len(list((stage_dir / 'clean/images/test').glob('*'))), 2)
            self.assertEqual(len(list((stage_dir / 'with_impurities/images/test').glob('*'))), 1)
            self.assertEqual(len(list((stage_dir / 'clean_single/images/test').glob('*'))), 1)
            self.assertEqual(len(list((stage_dir / 'clean_multi/images/test').glob('*'))), 1)
            self.assertTrue(all(p.is_file() for p in yamls.values()))

            # Original export must still pass strict file-set audit.
            _, fp_after = audit_dataset(export)
            self.assertEqual(fp_before, fp_after)

    def test_error_attribution_immature_to_mature_and_impurity_fp(self):
        # Image 1: clean single immature seed correctly detected.
        d1 = summarize_image_diagnostics(
            predictions=[[0, 10, 10, 50, 50, 0.91]],
            truth=[[0, 10, 10, 50, 50]],
        )
        # Image 2: impurity scene where 1 immature seed is misclassified as mature, plus 2 foreign objects (brick->overripe, peanut->mature).
        d2 = summarize_image_diagnostics(
            predictions=[
                [1, 10, 10, 50, 50, 0.89],    # immature -> mature confusion
                [2, 100, 100, 150, 150, 0.65], # brick false positive -> overripe
                [1, 200, 200, 240, 240, 0.48], # peanut false positive -> mature
            ],
            truth=[[0, 11, 11, 49, 49]],
        )
        rows = [
            {'model': 'YOLO26x', **classify_test_source('immature_0019.jpg', box_count=1), **d1, 'multi_object': False},
            {'model': 'YOLO26x', **classify_test_source('test-01_01.jpg', box_count=2), **d2, 'multi_object': True},
        ]
        agg = aggregate_subset_diagnostics(pd.DataFrame(rows)).set_index('subset')
        self.assertEqual(int(agg.loc['clean', 'unmatched_predictions']), 0)
        self.assertEqual(int(agg.loc['with_impurities', 'unmatched_predictions']), 2)
        self.assertEqual(int(agg.loc['with_impurities', 'bg_fp_mature']), 1)
        self.assertEqual(int(agg.loc['with_impurities', 'bg_fp_overripe']), 1)
        self.assertEqual(int(agg.loc['with_impurities', 'immature_to_mature']), 1)
        self.assertAlmostEqual(float(agg.loc['with_impurities', 'immature_to_mature_rate']), 1.0)
        self.assertAlmostEqual(float(agg.loc['all', 'immature_to_mature_rate']), 0.5)

    def test_updated_notebooks_are_valid_json_and_python(self):
        repo_root = Path(__file__).resolve().parent.parent
        notebooks = [
            'lotus_yolo26_training.ipynb',
            'lotus_yolo_training.ipynb',
            'lotus_yolov8_training.ipynb',
            'lotus_rtdetr_training.ipynb',
            'lotus_yolo_compare.ipynb',
        ]
        for nb_name in notebooks:
            nb = json.loads((repo_root / nb_name).read_text(encoding='utf-8'))
            self.assertIn('cells', nb)
            for idx, cell in enumerate(nb['cells']):
                if cell.get('cell_type') == 'code':
                    src = ''.join(cell.get('source', []))
                    ast.parse(src, filename=f'{nb_name}#cell_{idx}')


if __name__ == '__main__':
    unittest.main()
