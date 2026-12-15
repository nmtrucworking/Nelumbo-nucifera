"""Unit and HTTP integration tests for the Lotus Seed Lot Web Application."""
from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from scripts.lotus_video import LOTUS_CLASS_NAMES
from scripts.lotus_web_app import (
    LotusAppEngine,
    _normalize_line_coords,
    create_server,
    ensure_browser_playable_mp4,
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


class _MovingFakeDetector:
    """Moves track #1 vertically from top to bottom so it crosses a horizontal counting line."""
    names = LOTUS_CLASS_NAMES

    def __init__(self):
        self.step = 0

    def track(self, source, **kwargs):
        h, w = source.shape[:2]
        # Move y center from 0.2*h down to 0.8*h across 5 frames
        cy = h * (0.2 + 0.15 * min(self.step, 4))
        cx = w * 0.5
        self.step += 1
        boxes = [
            [cx - 16.0, cy - 16.0, cx + 16.0, cy + 16.0],
        ]
        return [_FakeResult(_FakeBoxes(boxes, [0.92], [0], [1]))]

    def predict(self, source, **kwargs):
        h, w = source.shape[:2]
        cx, cy = w * 0.5, h * 0.5
        boxes = [
            [cx - 25.0, cy - 25.0, cx + 5.0, cy + 5.0],
            [cx + 10.0, cy + 10.0, cx + 40.0, cy + 40.0],
        ]
        return [_FakeResult(_FakeBoxes(boxes, [0.91, 0.88], [0, 2]))]


class LotusWebAppTests(unittest.TestCase):
    def test_normalize_line_coords_handles_normalized_and_pixel_specs(self):
        line = _normalize_line_coords({'p1': [0.1, 0.5], 'p2': [0.9, 0.5], 'normalized': True}, 1000, 500)
        self.assertEqual(line, ((100, 250), (900, 250)))
        default_line = _normalize_line_coords(None, 640, 480)
        self.assertEqual(default_line, ((0, 240), (639, 240)))

    def test_http_upload_counting_line_batch_job_range_and_zip_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'dataset' / 'temp').mkdir(parents=True)
            weights_dummy = root / 'dummy_best.pt'
            weights_dummy.write_bytes(b'lotus-test-weights')

            # Prepare 1 sample image in dataset/temp and 1 uploaded video
            img_buf = io.BytesIO()
            Image.fromarray(np.full((96, 128, 3), (80, 160, 90), dtype=np.uint8)).save(img_buf, format='JPEG')
            sample_img = root / 'dataset' / 'temp' / 'sample_seed.jpg'
            sample_img.write_bytes(img_buf.getvalue())

            vid_path = root / 'input_clip.mp4'
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (128, 128))
            for i in range(10):
                writer.write(np.full((128, 128, 3), 90 + i * 5, dtype=np.uint8))
            writer.release()

            engine = LotusAppEngine(
                root=root,
                weights_override=weights_dummy,
                detector_factory=_MovingFakeDetector,
            )
            server, _ = create_server(host='127.0.0.1', port=0, root=root, engine=engine)
            port = server.server_address[1]
            base = f'http://127.0.0.1:{port}'
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            try:
                # 1. GET / and /api/info
                with urllib.request.urlopen(f'{base}/') as r:
                    html = r.read().decode('utf-8')
                    self.assertIn('Hệ thống Phân loại & Thống kê Lô Hạt Sen', html)

                with urllib.request.urlopen(f'{base}/api/info') as r:
                    info = json.loads(r.read().decode('utf-8'))
                    self.assertTrue(info['model']['weights_available'])
                    self.assertEqual(len(info['samples']), 1)

                # 2. POST /api/upload for video + preview frame
                vid_bytes = vid_path.read_bytes()
                req_up = urllib.request.Request(
                    f'{base}/api/upload?filename=conveyor_clip.mp4',
                    data=vid_bytes,
                    headers={'Content-Type': 'application/octet-stream'},
                    method='POST',
                )
                with urllib.request.urlopen(req_up) as r:
                    self.assertEqual(r.status, 201)
                    up_meta = json.loads(r.read().decode('utf-8'))
                    self.assertEqual(up_meta['kind'], 'video')
                    self.assertEqual(up_meta['width'], 128)

                with urllib.request.urlopen(f'{base}/api/staged/{up_meta["upload_id"]}/preview.jpg') as r:
                    self.assertEqual(r.headers.get_content_type(), 'image/jpeg')
                    self.assertGreater(len(r.read()), 100)

                # 3. Block path traversal outside dataset/
                try:
                    urllib.request.urlopen(f'{base}/api/samples/preview.jpg?path=../dummy_best.pt')
                    self.fail('Expected HTTP 400 on path traversal')
                except urllib.error.HTTPError as err:
                    self.assertEqual(err.code, 400)

                # 4. Submit batch job with 1 sample image + 1 uploaded video using counting_line
                job_payload = {
                    'config': {
                        'batch_name': 'Lô kiểm thử băng chuyền',
                        'imgsz': 320,
                        'sample_fps': 5.0,
                        'count_mode': 'counting_line',
                        'min_track_frames': 3,
                        'min_track_seconds': 0.2,
                        'vote_window_seconds': 2.0,
                        'min_vote_share': 0.6,
                    },
                    'items': [
                        {'sample_path': 'dataset/temp/sample_seed.jpg', 'display_name': 'sample_seed.jpg'},
                        {
                            'upload_id': up_meta['upload_id'],
                            'display_name': 'conveyor_clip.mp4',
                            'counting_line': {'p1': [0.05, 0.5], 'p2': [0.95, 0.5], 'normalized': True},
                        },
                    ],
                }
                req_job = urllib.request.Request(
                    f'{base}/api/jobs',
                    data=json.dumps(job_payload).encode('utf-8'),
                    headers={'Content-Type': 'application/json'},
                    method='POST',
                )
                with urllib.request.urlopen(req_job) as r:
                    self.assertEqual(r.status, 202)
                    job = json.loads(r.read().decode('utf-8'))

                # Poll until completion
                deadline = time.time() + 15.0
                final_job = None
                while time.time() < deadline:
                    with urllib.request.urlopen(f'{base}/api/jobs/{job["job_id"]}') as r:
                        final_job = json.loads(r.read().decode('utf-8'))
                    if final_job['status'] in ('completed', 'failed'):
                        break
                    time.sleep(0.1)

                self.assertIsNotNone(final_job)
                self.assertEqual(final_job['status'], 'completed', final_job.get('error'))
                run_id = final_job['run_id']

                # 5. Verify run detail aggregation & counting line crossing
                with urllib.request.urlopen(f'{base}/api/runs/{run_id}') as r:
                    detail = json.loads(r.read().decode('utf-8'))
                lot = detail['lot_summary']
                # Image had 1 immature + 1 overripe; Video had 1 immature track crossing the horizontal line
                self.assertEqual(lot['counts'], {'immature': 2, 'mature': 0, 'overripe': 1})
                self.assertEqual(lot['total_seeds'], 3)
                self.assertEqual(detail['items'][1]['count_mode'], 'counting_line')

                # 6. Verify HTTP Range (206 Partial Content) on output video
                media_url = f'{base}{detail["items"][1]["media_url"]}'
                req_range = urllib.request.Request(media_url, headers={'Range': 'bytes=0-63'})
                with urllib.request.urlopen(req_range) as r:
                    self.assertEqual(r.status, 206)
                    chunk = r.read()
                    self.assertEqual(len(chunk), 64)

                # 7. Verify ZIP bundle export
                with urllib.request.urlopen(f'{base}/api/runs/{run_id}/export.zip?include_video=0') as r:
                    zdata = r.read()
                with zipfile.ZipFile(io.BytesIO(zdata)) as zf:
                    names = set(zf.namelist())
                    self.assertIn(f'{run_id}/summary.csv', names)
                    self.assertIn(f'{run_id}/protocol.json', names)
                    self.assertIn(f'{run_id}/batch_report.json', names)
            finally:
                server.shutdown()
                server.server_close()

    def test_legacy_mp4v_transcodes_to_browser_playable_mp4(self):
        with tempfile.TemporaryDirectory() as tmp:
            legacy = Path(tmp) / 'legacy.mp4'
            w = cv2.VideoWriter(str(legacy), cv2.VideoWriter_fourcc(*'mp4v'), 5.0, (96, 96))
            for _ in range(4):
                w.write(np.full((96, 96, 3), 120, dtype=np.uint8))
            w.release()
            web_mp4 = ensure_browser_playable_mp4(legacy)
            self.assertTrue(web_mp4.is_file())
            self.assertGreater(web_mp4.stat().st_size, 0)


if __name__ == '__main__':
    unittest.main()
