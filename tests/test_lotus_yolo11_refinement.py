"""Continuation must use reviewed weights and real-validation-only selection."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts.lotus_yolo11_refinement import refinement_profile,resolve_parent_checkpoint,validation_selection


class RefinementTests(unittest.TestCase):
    def op(self,**updates):
        value=dict(val_split='val',images=115,ground_truth_objects=249,immature_gt_objects=73,mature_gt_objects=100,
                   op_macro_f1=.906,immature_to_mature_rate=2/73,mature_to_immature_rate=.14)
        value.update(updates);return value

    def test_profiles_have_same_budget_and_no_color_override(self):
        control=refinement_profile('continue_control');gentle=refinement_profile('gentle_geometry')
        for key in ('lr0','lrf','warmup_epochs','freeze'):self.assertEqual(control[key],gentle[key])
        self.assertEqual(gentle['mosaic'],0)
        self.assertGreater(control['mosaic'],gentle['mosaic'])
        self.assertFalse(any(k.startswith('hsv') for k in gentle))
        with self.assertRaises(ValueError):refinement_profile('unknown')

    def test_improved_map_does_not_hide_worse_confusion(self):
        result=validation_selection(.888,.91,self.op(),self.op(mature_to_immature_rate=.16))
        self.assertFalse(result['promote_candidate'])
        result=validation_selection(.888,.889,self.op(),self.op(mature_to_immature_rate=.11))
        self.assertTrue(result['promote_candidate'])
        self.assertFalse(validation_selection(.888,.888,self.op(),self.op())['promote_candidate'])
        self.assertFalse(validation_selection(.888,.87,self.op(),self.op(mature_to_immature_rate=.10))['promote_candidate'])

    def test_test_or_changed_validation_cannot_select(self):
        with self.assertRaises(ValueError):validation_selection(.8,.9,self.op(),self.op(val_split='test'))
        with self.assertRaises(ValueError):validation_selection(.8,.9,self.op(),self.op(images=114))
        with self.assertRaises(ValueError):validation_selection(.8,.9,self.op(),self.op(mature_gt_objects=99))

    def test_parent_not_silently_replaced_by_pretrained_or_wrong_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaises(FileNotFoundError):resolve_parent_checkpoint(root)
            p=root/'best.pt';p.write_bytes(b'wrong weights')
            with self.assertRaises(ValueError):resolve_parent_checkpoint(root,p)

    def test_drive_extracts_only_matching_checkpoint_bytes(self):
        import hashlib
        from scripts.lotus_yolo11_refinement import PARENT_RUN
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);drive=root/'drive';drive.mkdir();content=b'reviewed weights fixture'
            with zipfile.ZipFile(drive/(PARENT_RUN+'_benchmark_fixture.zip'),'w') as z:
                z.writestr('runs/detect/model/weights/best.pt',content)
                z.writestr('../not-extracted',b'bad')
            with patch('scripts.lotus_yolo11_refinement.PARENT_SHA256',hashlib.sha256(content).hexdigest()):
                selected=resolve_parent_checkpoint(root,drive_export_dir=drive)
            self.assertEqual(selected.read_bytes(),content)
            self.assertFalse((root/'not-extracted').exists())

    def test_root_and_core_use_identical_effective_fine_tune_config(self):
        import ast,json
        root=Path(__file__).resolve().parents[1]
        configs=[]
        wanted={'REFINEMENT_PROFILE','IMGSZ','BATCH','WORKERS','CACHE','AMP','DETERMINISTIC',
                'RUN_TRAIN','RUN_VALIDATION','RUN_TEST','FINAL_MODEL_SELECTED','EPOCHS','PATIENCE'}
        for name in ('lotus_yolo_training.ipynb','core_training/core_yolo11n_training.ipynb'):
            values={};hyper=None
            for cell in json.loads((root/name).read_text())['cells']:
                if cell['cell_type']!='code':continue
                for node in ast.parse(''.join(cell['source'])).body:
                    if not isinstance(node,ast.Assign):continue
                    target=node.targets[0]
                    if isinstance(target,ast.Name) and target.id in wanted:
                        values[target.id]=ast.literal_eval(node.value)
                    elif isinstance(target,ast.Tuple):
                        names=[t.id for t in target.elts]
                        if set(names)<=wanted:values.update(zip(names,ast.literal_eval(node.value)))
                    elif isinstance(target,ast.Name) and target.id in ('AUGMENTATION','HYPERPARAMS'):
                        hyper={k.arg:ast.literal_eval(k.value) for k in node.value.keywords}
            self.assertEqual(set(values),wanted,name)
            hyper.update(refinement_profile(values['REFINEMENT_PROFILE']))
            configs.append((values,hyper))
        self.assertEqual(configs[0],configs[1])


if __name__=='__main__':unittest.main()
