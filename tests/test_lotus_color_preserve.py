"""Photometry identity and matched geometry are the neutral baseline contract."""
import ast
import json
from pathlib import Path
import random
import unittest

import cv2
import numpy as np

from scripts.lotus_dense_synthesis import (
    sample_color_preserving_lighting, _apply_seed_photometry, _synthesize_scene,
)


class ColorPreserveTests(unittest.TestCase):
    def test_photometry_is_pixel_identity_for_all_classes(self):
        image=np.random.default_rng(8).integers(0,256,(40,60,3),dtype=np.uint8)
        original=image.copy()
        for seed in range(20):
            light=sample_color_preserving_lighting(seed)
            self.assertEqual(light['wb_bgr'],(1.,1.,1.))
            self.assertEqual(light['sensor_downscale'],1.)
            for cid in range(3):
                output=_apply_seed_photometry(image,cid,(33.,180.,120.),random.Random(seed),light)
                np.testing.assert_array_equal(output,original)
        np.testing.assert_array_equal(image,original)

    def test_same_seed_preserves_boxes_and_instance_geometry(self):
        alpha=np.zeros((64,64),dtype=np.float32)
        cv2.circle(alpha,(32,32),25,1.,-1)
        cuts={cid:[dict(class_id=cid,source_id=f'source_{cid}',
                        bgr=np.full((64,64,3),color,dtype=np.uint8),alpha=alpha)]
              for cid,color in enumerate([(40,135,65),(35,100,130),(25,25,30)])}
        backgrounds=[dict(source_id='background',bgr=np.full((256,256,3),190,dtype=np.uint8))]
        for regime in ('pile','mixed','cluster'):
            old=_synthesize_scene(cuts,backgrounds,256,random.Random(42),regime,(0.5,0.85),return_details=True,include_distractors=False,appearance_mode='chroma_v2')
            new=_synthesize_scene(cuts,backgrounds,256,random.Random(42),regime,(0.5,0.85),return_details=True,include_distractors=False,appearance_mode='preserve_color')
            self.assertGreaterEqual(len(new[1]),2)
            self.assertEqual(old[1],new[1])
            self.assertEqual(old[3]['instances'],new[3]['instances'])
            self.assertFalse(np.array_equal(old[0],new[0]))
            ok,encoded=cv2.imencode('.png',new[0]);self.assertTrue(ok)
            np.testing.assert_array_equal(cv2.imdecode(encoded,cv2.IMREAD_COLOR),new[0])

    def test_active_notebooks_disable_all_added_color_augmentation(self):
        root=Path(__file__).resolve().parents[1]
        paths=[root/n for n in ('notebooks/03_training/full/lotus_yolo_training.ipynb','notebooks/03_training/full/lotus_yolov8_training.ipynb','notebooks/03_training/full/lotus_yolo26_training.ipynb','notebooks/03_training/full/lotus_rtdetr_training.ipynb')]
        paths+=list((root/'notebooks/03_training/core').glob('*training.ipynb'))
        self.assertEqual(len(paths),8)
        for path in paths:
            found=False
            for cell in json.loads(path.read_text())['cells']:
                if cell['cell_type']!='code':continue
                tree=ast.parse(''.join(cell['source']))
                for node in ast.walk(tree):
                    if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('AUGMENTATION','HYPERPARAMS') for t in node.targets):
                        kwargs={kw.arg:ast.literal_eval(kw.value) for kw in node.value.keywords}
                        for key in ('hsv_h','hsv_s','hsv_v'):
                            self.assertEqual(kwargs[key],0.0,str(path))
                        self.assertEqual(kwargs['augmentations'],[],str(path))
                        found=True
            self.assertTrue(found,str(path))


if __name__=='__main__':unittest.main()
