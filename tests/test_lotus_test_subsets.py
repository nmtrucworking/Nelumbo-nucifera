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
    evaluate_validation_operating_point,
    resolve_test_manifest,
    stage_yolo_test_subsets,
    summarize_image_diagnostics,
    summarize_test_subsets,
)


class TestSubsetAnalysisTests(unittest.TestCase):
    def test_standard_manifest_partition_invariants(self):
        from scripts.lotus_complete_dataset import load_standard_dataset
        manifest, before_fp, _ = load_standard_dataset()
        summary_df = summarize_test_subsets(manifest)
        by_sub = summary_df.set_index('subset')
        for subset, count in [('all',39),('clean',35),('with_impurities',4),('clean_single',28),('clean_multi',7)]:
            self.assertEqual(int(by_sub.loc[subset,'images']),count)
        self.assertEqual(int(by_sub.loc['clean','total_gt_boxes'])+int(by_sub.loc['with_impurities','total_gt_boxes']),int(by_sub.loc['all','total_gt_boxes']))
        _, after_fp, _ = load_standard_dataset()
        self.assertEqual(before_fp,after_fp)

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

    def test_validation_operating_point_rejects_test_and_audits_argmax_collapse(self):
        import torch

        class _StubBoxes:
            def __init__(self, xyxy, cls, conf):
                self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
                self.cls = torch.tensor(cls, dtype=torch.float32)
                self.conf = torch.tensor(conf, dtype=torch.float32)

            def __len__(self):
                return int(self.xyxy.shape[0])

        class _StubRes:
            def __init__(self, boxes):
                self.boxes = boxes

        class _StubModel:
            def __init__(self):
                self.idx = 0

            def predict(self, **kwargs):
                i = self.idx
                self.idx += 1
                if i == 0:
                    # True immature misclassified as mature at conf=0.82
                    return [_StubRes(_StubBoxes([[4, 4, 28, 28]], [1], [0.82]))]
                # Empty hard-negative image with 1 false positive
                return [_StubRes(_StubBoxes([[2, 2, 14, 14]], [1], [0.51]))]

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / 'dense_export'
            (data_dir / 'images/val_dense').mkdir(parents=True)
            (data_dir / 'labels/val_dense').mkdir(parents=True)
            Image.new('RGB', (32, 32), (180, 180, 180)).save(data_dir / 'images/val_dense/s0.jpg')
            (data_dir / 'labels/val_dense/s0.txt').write_text('0 0.5 0.5 0.75 0.75\n')
            Image.new('RGB', (32, 32), (180, 180, 180)).save(data_dir / 'images/val_dense/s1.jpg')
            (data_dir / 'labels/val_dense/s1.txt').write_text('')

            with self.assertRaisesRegex(ValueError, 'never pass test'):
                evaluate_validation_operating_point(_StubModel(), data_dir, splits=('test',))

            df = evaluate_validation_operating_point(_StubModel(), data_dir, model_label='Stub', splits=('val_dense',))
            row = df.iloc[0]
            self.assertEqual(int(row['images']), 2)
            self.assertEqual(int(row['hardneg_empty_images']), 1)
            self.assertAlmostEqual(float(row['op_immature_recall']), 0.0)
            self.assertAlmostEqual(float(row['immature_to_mature_rate']), 1.0)
            self.assertAlmostEqual(float(row['hardneg_fp_per_empty_image']), 1.0)
            self.assertEqual(int(row['immature_to_mature']), 1)
            self.assertEqual(int(row['missed_immature']), 0)
            self.assertIsNone(row['mature_to_immature_rate'])
            self.assertAlmostEqual(float(row['op_macro_f1']), 0.0)
            self.assertAlmostEqual(float(row['op_mature_precision']), 0.0)

    def test_updated_notebooks_are_valid_json_and_python(self):
        repo_root = Path(__file__).resolve().parent.parent
        notebooks = [
            'notebooks/01_data/lotus_bbox_annotation.ipynb',
            'notebooks/01_data/lotus_dataset_stats.ipynb',
            'notebooks/02_analysis/lotus_appearance_training.ipynb',
            'notebooks/02_analysis/lotus_local_morphology_analysis.ipynb',
            'notebooks/02_analysis/lotus_model_explainability.ipynb',
            'notebooks/02_analysis/lotus_shape_geometry_analysis.ipynb',
            'notebooks/02_analysis/lotus_surface_texture_analysis.ipynb',
            'notebooks/03_training/full/lotus_yolo26_training.ipynb',
            'notebooks/03_training/full/lotus_yolo_training.ipynb',
            'notebooks/03_training/full/lotus_yolov8_training.ipynb',
            'notebooks/03_training/full/lotus_rtdetr_training.ipynb',
            'notebooks/archive/lotus_yolo_compare.ipynb',
            'notebooks/04_inference/lotus_media_pipeline.ipynb',
            'notebooks/04_inference/lotus_yolo_predict_test.ipynb',
            'notebooks/04_inference/lotus_yolo_test_single.ipynb',
            'notebooks/04_inference/lotus_yolo_video_test.ipynb',
            'notebooks/archive/lotus_dataset_construction.ipynb',
            'notebooks/03_training/core/core_yolo11n_training.ipynb',
            'notebooks/03_training/core/core_yolov8n_training.ipynb',
            'notebooks/03_training/core/core_yolo26x_training.ipynb',
            'notebooks/03_training/core/core_rtdetr_x_training.ipynb',
        ]
        for nb_name in notebooks:
            nb = json.loads((repo_root / nb_name).read_text(encoding='utf-8'))
            self.assertIn('cells', nb)
            for idx, cell in enumerate(nb['cells']):
                if cell.get('cell_type') == 'code':
                    src = ''.join(cell.get('source', []))
                    ast.parse(src, filename=f'{nb_name}#cell_{idx}')

    def test_grouped_validation_real_and_synthetic_are_not_mixed(self):
        from types import SimpleNamespace
        class EmptyModel:
            def predict(self,**kwargs):return [SimpleNamespace(boxes=None)]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rows=[]
            for kind,count in [('real_single',1),('real_multi',3),('synthetic_multi',2)]:
                image=Path('images/val')/kind/'sample.png'
                label=Path('labels/val')/kind/'sample.txt'
                (root/image).parent.mkdir(parents=True);(root/label).parent.mkdir(parents=True)
                Image.new('RGB',(32,32),(100,100,100)).save(root/image)
                (root/label).write_text('0 0.5 0.5 0.4 0.4\n'*count)
                rows.append(dict(image=str(image),label=str(label),kind=kind))
            (root/'complete_manifest.json').write_text(json.dumps({'splits':{'val':rows}}))
            output=root/'operating.csv'
            result=evaluate_validation_operating_point(EmptyModel(),root,splits=('val','val_dense','val_real_multi'),out_csv=output)
            by_split=result.set_index('val_split')
            self.assertEqual(int(by_split.loc['val','images']),2)
            self.assertEqual(int(by_split.loc['val','ground_truth_objects']),4)
            self.assertEqual(int(by_split.loc['val_dense','ground_truth_objects']),2)
            self.assertEqual(int(by_split.loc['val_real_multi','images']),1)
            self.assertEqual(int(by_split.loc['val_real_multi','ground_truth_objects']),3)
            self.assertTrue(output.with_name('operating_per_image.csv').is_file())
            with self.assertRaises(ValueError):evaluate_validation_operating_point(EmptyModel(),root,splits=('train',))


if __name__ == '__main__':
    unittest.main()
