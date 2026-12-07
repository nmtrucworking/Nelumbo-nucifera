"""Test object retention and label-independent held-out preprocessing."""
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from PIL import Image

from scripts.lotus_dataset import digest
from scripts.lotus_preprocess import (audit_preprocessed, plan_transform, prepare_preprocessed_dataset,
                                     render_image, transform_boxes)


class CropGeometryTests(unittest.TestCase):
    def test_crop_position_moves_to_preserve_edge_objects(self):
        boxes=[[0,2,5,80,130],[2,60,90,98,135]]
        plan=plan_transform(100,200,boxes,size=128)
        self.assertEqual(plan['mode'],'letterbox')  # objects span more than the possible square
        self.assertEqual(len(transform_boxes(boxes,plan)),2)
        boxes=[[0,2,1,80,85],[2,60,60,98,95]]
        plan=plan_transform(100,200,boxes,size=128)
        self.assertEqual(plan['mode'],'crop')
        self.assertEqual(plan['crop'][1],0)
        new=transform_boxes(boxes,plan)
        self.assertEqual([b[0] for b in new],[0,2])
        self.assertEqual(render_image(Image.new('RGB',(100,200)),plan).size,(128,128))

    def test_heldout_plan_does_not_use_ground_truth(self):
        first=plan_transform(100,200,[[0,10,10,20,20]],size=128,crop_allowed=False)
        second=plan_transform(100,200,[[2,0,0,100,200]],size=128,crop_allowed=False)
        self.assertEqual(first,second)
        self.assertEqual(first['mode'],'letterbox')

    def test_resize_rounding_and_inverse_preserve_every_box(self):
        boxes=[[0,0,0,1001,333],[1,990,320,1000,332]]
        plan=plan_transform(1001,333,boxes,size=2048)
        self.assertEqual(plan['mode'],'letterbox')
        for old,new in zip(boxes,transform_boxes(boxes,plan)):
            for value,transformed,scale,pad,start in zip(old[1:],new[1:],
                    [plan['scale_x'],plan['scale_y']]*2,[plan['pad_left'],plan['pad_top']]*2,plan['crop'][:2]*2):
                self.assertAlmostEqual(value,(transformed-pad)/scale+start)

    def test_never_crop_unknown_or_negative_images(self):
        self.assertEqual(plan_transform(100,200,[],size=128)['mode'],'letterbox')
        with self.assertRaisesRegex(ValueError,'truncate'):
            transform_boxes([[0,0,0,100,200]],plan_transform(100,200,[[0,10,60,20,80]],size=128))

    def test_pipeline_retains_splits_annotations_and_originals(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'dataset'; original_hashes={}
            for cid,name in enumerate(['immature','mature','overripe','test']):
                for i in range(5 if name!='test' else 1):
                    p=source/name/f'{i}.png';p.parent.mkdir(parents=True,exist_ok=True)
                    Image.new('RGB',(32,48),(cid*50+i,40,80)).save(p)
                    r=dict(sha256=digest(p),width=32,height=48,boxes=[[min(cid,2),4,10,26,30]])
                    p.with_suffix('.json').write_text(json.dumps(r))
                    original_hashes[p]=digest(p)
            output=root/'export';processed=root/'processed'
            manifest=prepare_preprocessed_dataset(output,source,processed,size=128)
            self.assertEqual([len(manifest['splits'][s]) for s in ['train','val','test']],[12,3,1])
            audit=audit_preprocessed(processed)
            self.assertTrue(all(r['transform']['mode']=='letterbox' for r in audit['images'] if r['split'] in {'val','test'}))
            self.assertTrue(all(r['objects']==1 for r in audit['images']))
            self.assertTrue(all(digest(p)==sha for p,sha in original_hashes.items()))
            with patch('scripts.lotus_preprocess.make_manifest', side_effect=AssertionError('must not split/decode again')), \
                 patch('scripts.lotus_preprocess.prepare_dataset', side_effect=AssertionError('must not export again')):
                self.assertEqual(manifest,prepare_preprocessed_dataset(output,source,processed,size=128))
            # A changed raw annotation must still invalidate the quick cache path.
            source_label=source/'immature/0.json'
            old_label=source_label.read_text()
            source_label.write_text(old_label+' ')
            with self.assertRaisesRegex(ValueError,'Source images/annotations changed'):
                prepare_preprocessed_dataset(output,source,processed,size=128)
            source_label.write_text(old_label)
            extra=processed/'immature/extra.json';extra.write_text('{}')
            with self.assertRaisesRegex(ValueError,'Unmanifested'):
                audit_preprocessed(processed)


if __name__=='__main__':
    unittest.main()
