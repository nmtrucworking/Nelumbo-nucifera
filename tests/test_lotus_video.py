"""Unit tests for the managed OpenCV + Ultralytics video pipeline."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.lotus_preprocess import transform_boxes
from scripts.lotus_video import (
    LOTUS_CLASS_NAMES,
    TrackAggregator,
    VideoRunConfig,
    build_comparison_tables,
    estimate_paper_wb_gains,
    get_video_info,
    inspect_frame_comparison,
    map_box_to_original,
    preprocess_frame_bgr,
    run_video_pipeline,
)


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls, track_ids=None):
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.conf = torch.tensor(conf, dtype=torch.float32)
        self.cls = torch.tensor(cls, dtype=torch.float32)
        self.id = None if track_ids is None else torch.tensor(track_ids, dtype=torch.float32)

    def __len__(self):
        return int(self.xyxy.shape[0])


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class _FakeDetector:
    names = LOTUS_CLASS_NAMES

    def __init__(self):
        self.calls = []
        self.frame_num = 0

    def _emit(self, source, kwargs):
        self.calls.append((source.shape, dict(kwargs)))
        h, w = source.shape[:2]
        # Place one box near the center of the input canvas so it always maps inside the frame.
        cx, cy = w / 2.0, h / 2.0
        box = [[cx - 20.0, cy - 20.0, cx + 20.0, cy + 20.0]]
        # Deliberately flicker class on frame 2 to verify label stabilization.
        cls_id = 1 if self.frame_num == 2 else 0
        conf = 0.35 if self.frame_num == 2 else 0.90
        self.frame_num += 1
        return [_FakeResult(_FakeBoxes(box, [conf], [cls_id], [7]))]

    def track(self, source, **kwargs):
        return self._emit(source, kwargs)

    def predict(self, source, **kwargs):
        return self._emit(source, kwargs)


class LotusVideoTests(unittest.TestCase):
    def test_window_vote_can_abstain_then_change_without_lifetime_lock(self):
        agg=TrackAggregator(min_track_frames=3,vote_window=3,min_vote_share=.8,min_track_seconds=.4,source_fps=10)
        for i,cid in enumerate([0,0,0,1,1,1]):
            agg.update(i*2,[dict(track_id=7,raw_cls_id=cid,conf=.9,xyxy=(0,0,10,10))])
            if i==3:self.assertFalse(agg.is_confirmed(7))
        self.assertEqual(agg.resolved_class_id(7),1)
        self.assertTrue(agg.is_confirmed(7))
        self.assertEqual(agg.export_tracks()[0]['observations_in_vote'],3)
        self.assertEqual(agg.stable_class_switches,1)

    def test_source_sampling_and_raw_stable_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'v.mp4';w=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'mp4v'),15,(64,64))
            for _ in range(30):w.write(np.full((64,64,3),100,dtype=np.uint8))
            w.release()
            out=Path(tmp)/'out';cfg=VideoRunConfig(input_size=128,sample_fps=2.5,device='cpu',save_video=False,
                vote_window=3,min_track_frames=3,min_track_seconds=.4,min_vote_share=.65)
            result=run_video_pipeline(_FakeDetector(),p,out,cfg)
            logs=[json.loads(s) for s in (out/'frame_counts.jsonl').read_text().splitlines()]
            self.assertEqual([r['frame'] for r in logs],[0,6,12,18,24])
            self.assertEqual([r['timestamp_sec'] for r in logs],[0,.4,.8,1.2,1.6])
            self.assertEqual(result['meta']['source_sampling_fps'],2.5)
            self.assertEqual(logs[2]['detections'][0]['raw_class'],'mature')
            self.assertEqual(logs[2]['detections'][0]['stable_class'],'immature')
            self.assertEqual(result['meta']['stable_class_switches'],0)
            with self.assertRaises(ValueError):VideoRunConfig(sample_fps=5,frame_stride=2).validate()

    def test_preprocess_preserves_bgr_channels_and_letterbox_padding(self):
        # Pure blue in BGR = (255, 0, 0). If R/B were swapped, center pixel would turn red (0, 0, 255).
        frame = np.zeros((160, 90, 3), dtype=np.uint8)
        frame[:, :] = (255, 40, 10)
        rendered, plan = preprocess_frame_bgr(frame, input_size=128, preprocess_mode='lotus_letterbox')
        self.assertEqual(rendered.shape, (128, 128, 3))
        self.assertEqual(plan['mode'], 'letterbox')
        # Left pad strip should be exact (114, 114, 114)
        self.assertEqual(tuple(int(v) for v in rendered[64, 0]), (114, 114, 114))
        # Center of content should still be BGR (255, 40, 10)
        self.assertEqual(tuple(int(v) for v in rendered[64, 64]), (255, 40, 10))

    def test_auto_paper_wb_neutralizes_warm_cast_and_preserves_letterbox_bars(self):
        # Warm yellowish sorting paper BGR = (185, 208, 224) -> B gain > 1, R gain < 1
        frame = np.full((160, 90, 3), (185, 208, 224), dtype=np.uint8)
        gains = estimate_paper_wb_gains(frame)
        self.assertGreater(float(gains[0]), 1.02)
        self.assertLess(float(gains[2]), 0.98)
        rendered, _ = preprocess_frame_bgr(
            frame, input_size=128, preprocess_mode='lotus_letterbox', color_balance='auto_paper_wb',
        )
        # Padding strip remains exact (114, 114, 114), while center paper becomes near-neutral gray
        self.assertEqual(tuple(int(v) for v in rendered[64, 0]), (114, 114, 114))
        b_c, g_c, r_c = (int(v) for v in rendered[64, 64])
        self.assertLessEqual(abs(r_c - b_c), 4)
        self.assertLessEqual(abs(r_c - g_c), 4)

    def test_inverse_box_mapping_matches_lotus_preprocess_for_1280_and_2048(self):
        orig_w, orig_h = 720, 1280
        raw_boxes = [[0, 100.0, 200.0, 340.0, 520.0], [2, 10.0, 1000.0, 700.0, 1260.0]]
        frame = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
        for size in (1280, 2048):
            _, plan = preprocess_frame_bgr(frame, input_size=size, preprocess_mode='lotus_letterbox')
            transformed = transform_boxes(raw_boxes, plan)
            for orig, fwd in zip(raw_boxes, transformed):
                recovered = map_box_to_original(fwd[1:], plan, orig_w, orig_h)
                for expected, actual in zip(orig[1:], recovered):
                    self.assertAlmostEqual(expected, actual, places=4)

    def test_track_aggregator_stabilizes_class_and_filters_flicker(self):
        agg = TrackAggregator(
            count_mode='unique_track',
            min_track_frames=3,
            vote_strategy='confidence_sum',
        )
        # Track 1 appears 4 frames: 3x immature (0.85), 1x mature (0.40) -> confirmed immature, 2 switches
        seq = [
            [{'xyxy': (10, 10, 50, 50), 'conf': 0.85, 'raw_cls_id': 0, 'raw_class': 'immature', 'track_id': 1},
             {'xyxy': (60, 60, 90, 90), 'conf': 0.90, 'raw_cls_id': 2, 'raw_class': 'overripe', 'track_id': 99}],
            [{'xyxy': (12, 10, 52, 50), 'conf': 0.40, 'raw_cls_id': 1, 'raw_class': 'mature', 'track_id': 1}],
            [{'xyxy': (14, 10, 54, 50), 'conf': 0.88, 'raw_cls_id': 0, 'raw_class': 'immature', 'track_id': 1}],
            [{'xyxy': (16, 10, 56, 50), 'conf': 0.86, 'raw_cls_id': 0, 'raw_class': 'immature', 'track_id': 1}],
        ]
        for idx, dets in enumerate(seq):
            agg.update(idx, dets)

        self.assertEqual(agg.resolved_class_id(1), 0)
        self.assertTrue(agg.is_confirmed(1))
        self.assertFalse(agg.is_confirmed(99))  # only 1 frame < min_track_frames=3
        self.assertEqual(agg.class_switches, 2)
        self.assertEqual(agg.confirmed_counts(), {'immature': 1, 'mature': 0, 'overripe': 0})

    def test_end_to_end_pipeline_and_comparison_1280_vs_2048(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video_path = root / 'sample.mp4'
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), 15.0, (180, 320))
            for i in range(6):
                frame = np.full((320, 180, 3), (30 + i * 5, 120, 60), dtype=np.uint8)
                writer.write(frame)
            writer.release()

            info = get_video_info(video_path)
            self.assertEqual((info['width'], info['height']), (180, 320))

            # Single-frame comparison across 2 resolutions
            diag = inspect_frame_comparison(
                _FakeDetector(),
                np.zeros((320, 180, 3), dtype=np.uint8),
                sizes=(128, 256),
                device='cpu',
            )
            self.assertEqual([r['input_size'] for r in diag['summary_rows']], [128, 256])

            # Full managed pipeline comparison across 2 resolutions
            runs = []
            for size in (128, 256):
                det = _FakeDetector()
                cfg = VideoRunConfig(
                    input_size=size,
                    preprocess_mode='lotus_letterbox',
                    device='cpu',
                    mode='track',
                    count_mode='unique_track',
                    min_track_frames=3,
                    max_frames=5,
                    save_video=True,
                    save_labels=True,
                    model_label=f'FakeModel_{size}',
                )
                out_dir = root / f'out_{size}'
                res = run_video_pipeline(det, video_path, out_dir, cfg)
                runs.append(res)

                # Confirm rect=False was passed to preserve exact Lotus square letterbox
                self.assertEqual(len(det.calls), 5)
                self.assertTrue(all(shape == (size, size, 3) for shape, _ in det.calls))
                self.assertTrue(all(kwargs.get('rect') is False for _, kwargs in det.calls))

                self.assertEqual(res['confirmed_counts'], {'immature': 1, 'mature': 0, 'overripe': 0})
                self.assertEqual(res['meta']['class_switches'], 2)
                self.assertTrue(Path(res['meta']['output_video']).is_file())
                self.assertTrue((out_dir / 'metadata.json').is_file())
                self.assertTrue((out_dir / 'frame_counts.jsonl').is_file())
                self.assertTrue((out_dir / 'tracks_summary.json').is_file())
                self.assertEqual(len(list((out_dir / 'labels').glob('*.txt'))), 5)
                saved_meta = json.loads((out_dir / 'metadata.json').read_text())
                self.assertEqual(saved_meta['config']['input_size'], size)

            compare_df, speed_df = build_comparison_tables(runs)
            self.assertEqual(list(compare_df['input_size']), [128, 256])
            self.assertEqual(list(compare_df['TOTAL']), [1, 1])
            self.assertEqual(list(speed_df['frames_processed']), [5, 5])


if __name__ == '__main__':
    unittest.main()
