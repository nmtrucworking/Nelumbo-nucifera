"""Continuation must use reviewed weights and real-validation-only selection."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts.lotus_yolo11_refinement import refinement_profile,resolve_parent_checkpoint,validation_selection,prepare_test_evaluation,prepare_refinement_data,audit_refinement_trainability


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

    def test_real_mix_changes_only_training_composition(self):
        self.assertEqual(refinement_profile('real_mix150'),refinement_profile('gentle_geometry'))
        self.assertEqual(refinement_profile('multi_scene600'),refinement_profile('gentle_geometry'))

    def test_classification_profile_changes_freeze_only(self):
        self.assertEqual(refinement_profile('pair_margin_cls'),refinement_profile('pair_margin_control'))
        self.assertEqual(refinement_profile('pair_margin_cls')['warmup_bias_lr'],5e-5)
        full=refinement_profile('multi_scene600');cls=refinement_profile('multi_cls_only')
        self.assertEqual(cls.pop('freeze'),list(range(23))+['23.cv2'])
        full.pop('freeze')
        self.assertEqual(full,cls)

    def test_video_profile_has_all_multi_and_balanced_single_exemplars(self):
        import json
        from collections import Counter
        from scripts.lotus_complete_dataset import STANDARD_FINGERPRINT
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp)/'standard';data.mkdir()
            def row(ident,kind,classes,split='train'):
                r=dict(id=ident,kind=kind,classes=classes,image=f'images/{split}/{ident}.jpg',
                       label=f'labels/{split}/{ident}.txt',image_sha256='fixture',label_sha256='fixture')
                for key in ('image','label'):
                    p=data/r[key];p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fixture')
                return r
            singles=[row(f's{cid}_{i}','real_single',[cid]) for cid in range(3) for i in range(60)]
            multi=[row(f'm{i}','real_multi',[0,1,2]) for i in range(4)]
            synth=[row(f'a{i}','synthetic_multi',[0,1]) for i in range(600)]
            vm=row('vm','real_multi',[0,1,2],'val');vs=row('vs','real_single',[0],'val')
            manifest=dict(names=['immature','mature','overripe'],splits=dict(train=singles+multi+synth,val=[vm,vs],test=[]))
            with patch('scripts.lotus_complete_dataset.load_standard_dataset',return_value=(manifest,STANDARD_FINGERPRINT,{})):
                path,contract=prepare_refinement_data(data,Path(tmp)/'view')
                _,control=prepare_refinement_data(data,Path(tmp)/'control',profile='multi_scene600')
            self.assertEqual(contract['samples'],control['samples'])
            self.assertEqual(contract['counts'],dict(real_single=150,real_multi=4,synthetic_multi=600))
            chosen={r['id'] for r in contract['samples']}
            self.assertTrue({r['id'] for r in multi+synth}<=chosen)
            self.assertEqual(Counter(r['classes'][0] for r in singles if r['id'] in chosen),{0:50,1:50,2:50})
            lines=(path.parent/'val_real_multi.txt').read_text().splitlines()
            self.assertEqual(lines,[str((data/vm['image']).resolve())])

    def test_training_view_is_reproducible_disjoint_and_does_not_copy_images(self):
        import json
        from scripts.lotus_complete_dataset import STANDARD_FINGERPRINT
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'standard';data.mkdir()
            def row(index,kind,split='train'):
                value=dict(id=str(index),kind=kind,image=f'images/{split}/{index}.jpg',
                           label=f'labels/{split}/{index}.txt',classes=[0,1],image_sha256='image',label_sha256='label')
                for k in ('image','label'):
                    p=data/value[k];p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fixture')
                return value
            real=[row(0,'real_single'),row(1,'real_multi')]
            synth=[row(i,'synthetic_multi') for i in range(2,202)]
            val=row(300,'real_multi','val');test=row(301,'real_single','test')
            manifest=dict(names=['immature','mature','overripe'],splits=dict(train=real+synth,val=[val],test=[test]))
            before={str(p.relative_to(data)):p.read_bytes() for p in data.rglob('*') if p.is_file()}
            with patch('scripts.lotus_complete_dataset.load_standard_dataset',return_value=(manifest,STANDARD_FINGERPRINT,{})):
                path,first=prepare_refinement_data(data,root/'view',profile='real_mix150')
                _,second=prepare_refinement_data(data,root/'view2',profile='real_mix150')
                self.assertEqual(first,second)
                self.assertEqual(first['train_images'],152)
                self.assertEqual(first['counts'],dict(real_single=1,real_multi=1,synthetic_multi=150))
                selected={r['id'] for r in first['samples']}
                self.assertTrue({'0','1'}<=selected)
                self.assertFalse({'300','301'}&selected)
                self.assertNotIn('test:',path.read_text())
                self.assertEqual(len((root/'view/train.txt').read_text().splitlines()),152)
                self.assertFalse(list((root/'view').rglob('*.jpg')))
                with self.assertRaises(ValueError):prepare_refinement_data(data,data/'view')
                manifest['splits']['train'].append(val)
                with self.assertRaises(ValueError):prepare_refinement_data(data,root/'bad',profile='real_mix150')
            self.assertEqual(before,{str(p.relative_to(data)):p.read_bytes() for p in data.rglob('*') if p.is_file()})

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

    def test_real_gain_cannot_hide_dense_regression(self):
        candidate=self.op(mature_to_immature_rate=.11)
        result=validation_selection(.888,.895,self.op(),candidate,baseline_dense_map=.95,candidate_dense_map=.92)
        self.assertFalse(result['promote_candidate'])
        self.assertFalse(result['checks']['dense_map_preserved'])
        self.assertTrue(validation_selection(.888,.895,self.op(),candidate,baseline_dense_map=.95,candidate_dense_map=.95)['promote_candidate'])
        with self.assertRaises(ValueError):validation_selection(.888,.895,self.op(),candidate,baseline_dense_map=.95)

    def test_video_selection_requires_actual_multi_gain(self):
        multi=self.op(val_split='val_real_multi',images=12)
        params=dict(baseline_multi_map=.8,candidate_multi_map=.8,
                    baseline_multi_op=multi,candidate_multi_op=multi,require_multi_gain=True)
        # Better aggregate mAP alone cannot promote a video-oriented candidate.
        self.assertFalse(validation_selection(.888,.895,self.op(),self.op(),**params)['promote_candidate'])
        params['candidate_multi_map']=.81
        self.assertTrue(validation_selection(.888,.895,self.op(),self.op(),**params)['promote_candidate'])
        params['candidate_multi_op']=dict(multi,immature_to_mature_rate=4/73)
        self.assertFalse(validation_selection(.888,.895,self.op(),self.op(),**params)['promote_candidate'])
        with self.assertRaises(ValueError):validation_selection(.888,.895,self.op(),self.op(),require_multi_gain=True)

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
                'RUN_TRAIN','RUN_VALIDATION','RUN_TEST','FINAL_MODEL_SELECTED','EPOCHS','PATIENCE','SAVE_PERIOD'}
        for name in ('notebooks/03_training/full/lotus_yolo_training.ipynb','notebooks/03_training/core/core_yolo11n_training.ipynb'):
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

    def make_test_run(self,root):
        import json
        from scripts.lotus_complete_dataset import STANDARD_FINGERPRINT
        run=Path(root)/'candidate';(run/'weights').mkdir(parents=True)
        (run/'weights/best.pt').write_bytes(b'candidate fixture')
        (run/'experiment.json').write_text(json.dumps(dict(completed=True,dataset_fingerprint=STANDARD_FINGERPRINT)))
        return run

    def test_saved_selection_restored_after_kernel_loses_globals(self):
        import json
        from scripts.lotus_dataset import digest
        from scripts.lotus_complete_dataset import STANDARD_FINGERPRINT
        with tempfile.TemporaryDirectory() as tmp:
            run=self.make_test_run(tmp)
            decision=dict(promote_candidate=True,dataset_fingerprint=STANDARD_FINGERPRINT,
                          candidate_weights=str(run/'weights/best.pt'),candidate_sha256=digest(run/'weights/best.pt'))
            (run/'validation_selection.json').write_text(json.dumps(decision))
            context=prepare_test_evaluation(run,None)
            self.assertEqual(context['evaluation_role'],'selected_candidate')
            self.assertEqual(context['validation_decision_source'],'validation_selection.json')

    def test_rejected_candidate_can_be_tested_without_being_promoted(self):
        import json
        from scripts.lotus_complete_dataset import STANDARD_FINGERPRINT
        with tempfile.TemporaryDirectory() as tmp:
            run=self.make_test_run(tmp)
            decision=dict(promote_candidate=False,dataset_fingerprint=STANDARD_FINGERPRINT,
                          candidate_weights=str(run/'weights/best.pt'),checks={'map_preserved':False})
            path=run/'validation_selection.json';path.write_text(json.dumps(decision));before=path.read_bytes()
            context=prepare_test_evaluation(run,{'promote_candidate':True})
            self.assertEqual(context['evaluation_role'],'diagnostic_candidate_not_promoted')
            self.assertFalse(context['promote_candidate'])
            self.assertEqual(context['recommended_model'],'keep_parent')
            self.assertEqual(path.read_bytes(),before)

    def test_missing_or_stale_selection_is_diagnostic_only(self):
        from scripts.lotus_complete_dataset import STANDARD_FINGERPRINT
        with tempfile.TemporaryDirectory() as tmp:
            run=self.make_test_run(tmp)
            self.assertFalse(prepare_test_evaluation(run)['promote_candidate'])
            decision=dict(promote_candidate=True,dataset_fingerprint=STANDARD_FINGERPRINT,candidate_sha256='stale')
            self.assertFalse(prepare_test_evaluation(run,decision)['validation_decision_applicable'])

    def test_test_context_rejects_different_dataset(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            run=self.make_test_run(tmp)
            (run/'experiment.json').write_text(json.dumps(dict(completed=True,dataset_fingerprint='other')))
            with self.assertRaisesRegex(ValueError,'dataset fingerprint'):
                prepare_test_evaluation(run)


if __name__=='__main__':unittest.main()
