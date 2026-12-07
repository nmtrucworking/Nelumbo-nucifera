"""Exercise native model APIs using random weights; these do not measure accuracy."""
import gc
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.lotus_models import detector_metadata, load_detector, load_registered, model_architecture


class ModelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_yolo26x_native_detection(self):
        model = load_registered('YOLO26x', 'yolo26x.yaml')
        self.assertEqual(model_architecture(model), 'yolo26x')
        self.assertFalse(model.model.end2end)
        self.assertIsNotNone(model.model.model[-1].one2one_cv2)
        self.assertTrue(detector_metadata(model)['nms_iou_effective'])
        results = model.predict(np.zeros((128, 128, 3), dtype=np.uint8),
                                imgsz=128, device='cpu', conf=0.99, max_det=1000, verbose=False)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].boxes.data.shape[-1], 6)
        del model, results
        gc.collect()

    def test_rtdetr_renamed_checkpoint_uses_transformer_loader(self):
        from ultralytics import RTDETR
        model = load_registered('RT-DETR-X', 'rtdetr-x.yaml')
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder) / 'weights_used.pt'
            model.save(snapshot)
            del model
            gc.collect()
            loaded = load_detector(snapshot)
            self.assertIsInstance(loaded, RTDETR)
            self.assertFalse(detector_metadata(loaded)['nms_iou_effective'])
            self.assertEqual(model_architecture(loaded), 'rtdetr-x')
            results = loaded.predict(np.zeros((128, 128, 3), dtype=np.uint8),
                                     imgsz=128, device='cpu', conf=0.99, max_det=1000, verbose=False)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].boxes.data.shape[-1], 6)
            del loaded, results
            gc.collect()

    def test_wrong_architecture_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'expected yolo26x'):
            load_registered('YOLO26x', 'yolo26n.yaml')


if __name__ == '__main__':
    unittest.main()
