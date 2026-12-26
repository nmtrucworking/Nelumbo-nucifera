"""Automated unit and headless Qt UI tests for Lotus AI Studio."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from automation.calibration.profile import CalibrationProfile
from automation.devices.hardware_stubs import MqttESP32Controller, SerialESP32Controller
from automation.devices.simulated import SimulatedDeviceController
from automation.safety.estop import SafetyController
from automation.scheduler.actuation import ActuationScheduler
from simulation.conveyor.engine import ConveyorSimulator
from storage.config_store import ConfigStore
from storage.database import LotusDatabase
from vision.capture.sources import (
    apply_frame_transform,
    is_continuity_camera_device,
    parse_macos_profiler_cameras,
    parse_resolution,
)
from vision.counting.line_counter import crossed_with_direction
from vision.inference.detector import discover_models, load_benchmark_csv
from vision.preprocessing.frame_stabilizer import (
    FrameStabilizer,
    StabilizationConfig,
    analyze_frame_quality,
    denoise_luminance_only,
)
from vision.tracking.temporal import TemporalTrackManager

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestLotusStudioCore(unittest.TestCase):
    def test_calibration_delay_formula(self) -> None:
        prof = CalibrationProfile(camera_to_pusher_cm=40.0, belt_speed_cms=25.0, processing_latency_ms=50.0)
        self.assertAlmostEqual(prof.travel_time_sec(), 1.6, places=4)
        self.assertAlmostEqual(prof.trigger_delay_ms(), 1550.0, places=2)

        with tempfile.TemporaryDirectory() as td:
            p = prof.save_json(Path(td) / 'calib.json')
            loaded = CalibrationProfile.load_json(p)
            self.assertEqual(loaded.camera_to_pusher_cm, 40.0)
            self.assertEqual(loaded.sync_mode, 'encoder')

    def test_config_store_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = ConfigStore(Path(td) / 'cfg.json')
            cfg = store.load()
            self.assertEqual(cfg['app_name'], 'Lotus AI Studio')
            cfg['inference']['imgsz'] = 2048
            store.save(cfg)
            reloaded = store.load()
            self.assertEqual(reloaded['inference']['imgsz'], 2048)

    def test_sqlite_database_full_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = LotusDatabase(Path(td) / 'test.db')
            try:
                sess = db.create_session('Test Lot', mode='simulation', model_name='YOLO11n', operator='Minh')
                sid = sess['id']
                db.record_seed_event(sid, 1, 'mature', 'mature', 0.92, 0.89, 8, 'mature', 'mature', 12.3)
                db.record_seed_event(sid, 2, 'immature', 'recheck', 0.51, 0.48, 5, 'immature', 'recheck', 14.0)
                db.update_session_counts(sid, 0, 1, 0, 1, duration_sec=5.5, id_switches=1)
                db.record_actuation_event(sid, 1, 'mature', 'mature', 'encoder', 1550.0, 60.0, 'fired')
                db.record_telemetry(sid, 36.0, 12.5, 62.5, 15.0, 25.0, 42.0, {'immature': 0, 'mature': 1, 'overripe': 0, 'recheck': 1})
                db.add_log('INFO', 'VISION', 'Test log message')
                db.add_log('ERROR', 'DEVICE', 'Simulated fault')
                db.save_calibration_profile('Default', {'px_per_cm': 18.0}, set_active=True)

                fetched = db.get_session(sid)
                assert fetched is not None
                self.assertEqual(fetched['total_count'], 2)
                self.assertEqual(fetched['recheck_count'], 1)
                self.assertEqual(len(db.list_seed_events(sid)), 2)
                self.assertEqual(len(db.list_telemetry(sid)), 1)
                self.assertEqual(len(db.list_logs(level='ERROR')), 1)
                self.assertEqual(len(db.list_calibration_profiles()), 1)

                csv_path = db.export_session_csv(sid, Path(td) / 'out.csv')
                json_path = db.export_session_json(sid, Path(td) / 'out.json')
                log_csv = db.export_logs_csv(Path(td) / 'logs.csv')
                self.assertTrue(csv_path.is_file() and csv_path.stat().st_size > 0)
                self.assertTrue(log_csv.is_file() and log_csv.stat().st_size > 0)
                data = json.loads(json_path.read_text(encoding='utf-8'))
                self.assertEqual(len(data['seed_events']), 2)
                self.assertEqual(len(data['actuation_events']), 1)

                db.close_session(sid, 'completed', duration_sec=10.0)
                self.assertEqual(db.get_session(sid)['status'], 'completed')
                db.delete_session(sid)
                self.assertIsNone(db.get_session(sid))
            finally:
                db.close()

    def test_directional_line_crossing(self) -> None:
        line = ((0, 100), (200, 100))
        self.assertTrue(crossed_with_direction((50, 90), (50, 110), line, 'any'))
        self.assertTrue(crossed_with_direction((50, 90), (50, 110), line, 'neg'))
        self.assertFalse(crossed_with_direction((50, 90), (50, 110), line, 'pos'))
        self.assertTrue(crossed_with_direction((50, 110), (50, 90), line, 'pos'))
        self.assertFalse(crossed_with_direction((50, 40), (50, 80), line, 'any'))

    def test_temporal_tracker_recheck_routing(self) -> None:
        tm = TemporalTrackManager(
            count_mode='counting_line',
            min_track_frames=3,
            counting_line=((0, 100), (200, 100)),
            min_vote_share=0.70,
            route_uncertain_to_recheck=True,
        )
        # Seed #1: consistent mature crossing line
        ev_all = []
        for idx, y in enumerate((80, 95, 110)):
            ev_all.extend(tm.update(idx, [{'track_id': 1, 'raw_cls_id': 1, 'conf': 0.9, 'xyxy': (40, y - 10, 60, y + 10)}]))
        self.assertEqual(len(ev_all), 1)
        self.assertEqual(ev_all[0].final_decision, 'mature')

        # Seed #2: noisy conflicting votes -> routed to recheck
        ev2 = []
        obs = [(0, 0.55, 80), (1, 0.52, 92), (0, 0.50, 112), (2, 0.50, 125)]
        for idx, (cid, conf, y) in enumerate(obs, start=5):
            ev2.extend(tm.update(idx, [{'track_id': 2, 'raw_cls_id': cid, 'conf': conf, 'xyxy': (80, y - 10, 100, y + 10)}]))
        self.assertEqual(len(ev2), 1)
        self.assertEqual(ev2[0].final_decision, 'recheck')
        self.assertEqual(tm.counts['mature'], 1)
        self.assertEqual(tm.counts['recheck'], 1)

    def test_actuation_scheduler_and_safety(self) -> None:
        sched = ActuationScheduler()
        item = sched.schedule(10, 'mature', 40.0, 25.0, 50.0, 100.0, sync_mode='encoder')
        self.assertAlmostEqual(item.delay_ms, 1550.0, places=1)
        self.assertAlmostEqual(item.target_encoder_cm, 140.0, places=2)
        self.assertEqual(sched.pop_due(139.0), [])
        due = sched.pop_due(140.5)
        self.assertEqual(len(due), 1)
        self.assertEqual(due[0].tray, 'mature')

        # Overshot encoder item MUST expire instead of firing on the wrong seed
        sched.schedule(11, 'overripe', 40.0, 25.0, 50.0, 150.0, sync_mode='encoder')
        self.assertEqual(sched.pop_due(250.0, max_overshoot_cm=12.0), [])
        self.assertEqual(sched.total_expired, 1)

        safety = SafetyController()
        safety.trigger_estop()
        self.assertTrue(safety.estop_active)
        safety.reset_estop()
        self.assertFalse(safety.estop_active)

    def test_simulator_and_device_interfaces(self) -> None:
        sim = ConveyorSimulator()
        self.assertTrue(sim.sprites.has_real_assets())
        sim.running = True
        sim.spawn_seed('mature')
        sim.step(0.05)
        frame, dets = sim.render_camera_frame(640, 360)
        self.assertEqual(frame.shape, (360, 640, 3))
        self.assertIsInstance(dets, list)

        dev = SimulatedDeviceController(sim)
        self.assertTrue(dev.connect())
        ok, _ = dev.ping()
        self.assertTrue(ok)
        dev.set_estop(True)
        self.assertTrue(dev.read_status().estop_active)
        dev.set_estop(False)

        # Hardware stubs degrade gracefully without crashing
        ser = SerialESP32Controller(port='/dev/nonexistent_lotus_port')
        self.assertFalse(ser.connect())
        mqtt = MqttESP32Controller(host='127.0.0.1', port=1883)
        self.assertFalse(mqtt.is_connected())

    def test_model_discovery_finds_selected_parent(self) -> None:
        bench = load_benchmark_csv(REPO_ROOT)
        self.assertEqual(len(bench), 3)
        models = discover_models(REPO_ROOT)
        if not models:
            self.skipTest('Local model checkpoints (*.pt) are gitignored in CI.')
        self.assertGreater(len(models), 0)
        self.assertTrue(any(m.is_parent_selected and m.sha256_verified for m in models))

    def test_camera_discovery_parsing_and_transforms(self) -> None:
        import numpy as np

        self.assertTrue(is_continuity_camera_device('Camera 햐진', 'iPhone12,1'))
        self.assertFalse(is_continuity_camera_device('Camera MacBook Air', 'Camera MacBook Air'))
        self.assertEqual(parse_resolution('1920x1080'), (1920, 1080))
        self.assertEqual(parse_resolution('bad-value', default=(1280, 720)), (1280, 720))

        parsed = parse_macos_profiler_cameras([
            {
                '_name': 'Camera MacBook Air',
                'spcamera_model-id': 'Camera MacBook Air',
                'spcamera_unique-id': 'MAC-001',
            },
            {
                '_name': 'Camera 햐진',
                'spcamera_model-id': 'iPhone12,1',
                'spcamera_unique-id': 'IPHONE-001',
            },
        ])
        self.assertEqual(len(parsed), 2)
        self.assertFalse(parsed[0].is_continuity_phone)
        self.assertTrue(parsed[1].is_continuity_phone)
        self.assertIn('Continuity Camera', parsed[1].display_label)

        frame = np.zeros((40, 60, 3), dtype=np.uint8)
        frame[0, 0] = (10, 20, 30)
        rot90 = apply_frame_transform(frame, rotation_deg=90, mirror=False)
        self.assertEqual(rot90.shape, (60, 40, 3))
        flipped = apply_frame_transform(frame, rotation_deg=0, mirror=True)
        self.assertEqual(tuple(flipped[0, -1]), (10, 20, 30))

    def test_frame_stabilizer_quality_geometry_wb_and_hysteresis(self) -> None:
        import cv2
        import numpy as np

        # 1. Sharp vs blurry vs dark frame quality detection
        rng = np.random.default_rng(7)
        sharp = np.full((240, 320, 3), 180, dtype=np.uint8)
        for x in range(20, 300, 24):
            cv2.circle(sharp, (x, 120), 9, (40, 140, 60), -1)
        q_sharp = analyze_frame_quality(sharp, min_sharpness=35.0)
        self.assertFalse(q_sharp.is_blurry)
        self.assertEqual(q_sharp.status_code, 'good')

        blurry = cv2.GaussianBlur(sharp, (31, 31), 9.0)
        q_blur = analyze_frame_quality(blurry, min_sharpness=35.0)
        self.assertTrue(q_blur.is_blurry)
        self.assertEqual(q_blur.status_code, 'blur')

        dark = np.full((240, 320, 3), 12, dtype=np.uint8)
        q_dark = analyze_frame_quality(dark, min_sharpness=1.0, min_brightness=32.0)
        self.assertTrue(q_dark.is_low_light)

        # 2. Luminance-only denoise preserves a/b chroma channels
        noisy = np.clip(sharp.astype(np.int16) + rng.integers(-8, 9, size=sharp.shape), 0, 255).astype(np.uint8)
        denoised = denoise_luminance_only(noisy)
        lab_in = cv2.cvtColor(noisy, cv2.COLOR_BGR2LAB)
        lab_out = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        self.assertLess(float(np.abs(lab_in[..., 1].astype(float) - lab_out[..., 1].astype(float)).mean()), 1.5)
        self.assertLess(float(np.abs(lab_in[..., 2].astype(float) - lab_out[..., 2].astype(float)).mean()), 1.5)

        # 3. EMA WB & Lock WB + Geometry/Border filtering
        stab = FrameStabilizer(StabilizationConfig(enabled=True, filter_geometry=True, max_box_area_ratio=0.35))
        tinted = sharp.copy()
        tinted[:, :, 0] = np.clip(tinted[:, :, 0].astype(np.int16) - 20, 0, 255).astype(np.uint8)
        _, q1, gains1 = stab.process_frame(tinted, color_balance='auto_paper_wb')
        self.assertIsNotNone(gains1)
        locked_g = stab.lock_white_balance(tinted)
        self.assertTrue(stab.cfg.wb_locked)
        _, q2, _ = stab.process_frame(sharp, color_balance='auto_paper_wb')
        self.assertTrue(q2.wb_locked)
        self.assertEqual(q2.wb_gains, locked_g)

        dets = [
            {'xyxy': (0.0, 0.0, 290.0, 220.0), 'conf': 0.99, 'raw_cls_id': 2, 'raw_class': 'overripe', 'track_id': 1},  # giant bg -> reject
            {'xyxy': (50.0, 50.0, 56.0, 56.0), 'conf': 0.80, 'raw_cls_id': 0, 'raw_class': 'immature', 'track_id': 2},  # tiny speck -> reject
            {'xyxy': (2.0, 100.0, 42.0, 140.0), 'conf': 0.85, 'raw_cls_id': 1, 'raw_class': 'mature', 'track_id': 3},   # border clipped -> 0.45x
            {'xyxy': (120.0, 100.0, 160.0, 140.0), 'conf': 0.90, 'raw_cls_id': 0, 'raw_class': 'immature', 'track_id': 4},  # centered valid
        ]
        filtered = stab.filter_and_weight_detections(dets, 320, 240, q_sharp)
        self.assertEqual([d['track_id'] for d in filtered], [3, 4])
        self.assertLess(filtered[0]['vote_weight'], filtered[1]['vote_weight'])
        self.assertEqual(stab.rejected_geometry_boxes, 2)

        # 4. TemporalTrackManager hysteresis anti-flicker & box EMA smoothing
        tm = TemporalTrackManager(
            count_mode='unique_track',
            min_track_frames=10,  # keep unfinalized during hysteresis test
            switch_hysteresis=0.15,
            box_ema_alpha=0.5,
        )
        tm.update(0, [{'track_id': 7, 'raw_cls_id': 0, 'conf': 0.80, 'xyxy': (100.0, 100.0, 140.0, 140.0)}])
        dec0, _, _ = tm.get_track_decision(7)
        self.assertEqual(dec0, 'immature')
        # Challenger class leads narrowly (0.85 vs 0.80 -> share diff ~0.03 < 0.15) -> MUST NOT flicker!
        tm.update(1, [{'track_id': 7, 'raw_cls_id': 1, 'conf': 0.85, 'xyxy': (120.0, 100.0, 160.0, 140.0)}])
        dec1, _, _ = tm.get_track_decision(7)
        self.assertEqual(dec1, 'immature')
        # Smoothed box should damp jump from 100->120 to 110
        sm_box = tm.get_smoothed_box(7, (120.0, 100.0, 160.0, 140.0))
        self.assertAlmostEqual(sm_box[0], 110.0, places=1)
        # Strong challenger evidence (two more 0.90 frames) exceeds hysteresis -> switches cleanly!
        tm.update(2, [{'track_id': 7, 'raw_cls_id': 1, 'conf': 0.90, 'xyxy': (120.0, 100.0, 160.0, 140.0)}])
        dec2, _, _ = tm.get_track_decision(7)
        self.assertEqual(dec2, 'mature')
        self.assertEqual(tm.stable_class_switches, 1)

        # 5. Stale track pruning prevents unbounded RAM growth on 24/7 factory shifts
        evicted = tm.prune_stale_tracks(current_frame_idx=500, max_age_frames=300)
        self.assertEqual(evicted, 1)
        self.assertNotIn(7, tm.aggregator.tracks)

        # 6. Adaptive blur guard: static empty smooth white belt MUST NOT trigger blur skip,
        # while sudden defocus after sharp frames DOES trigger blur skip (capped at 3)
        stab2 = FrameStabilizer(StabilizationConfig(enabled=True, skip_blurry_frames=True, min_sharpness=35.0))
        empty_belt = np.full((240, 320, 3), 235, dtype=np.uint8)
        _, q_empty1, _ = stab2.process_frame(empty_belt)
        _, q_empty2, _ = stab2.process_frame(empty_belt)
        self.assertFalse(q_empty1.is_blurry)
        self.assertFalse(q_empty2.is_blurry)

        # Establish sharp baseline, then inject sudden blur
        stab2.process_frame(sharp)
        stab2.process_frame(sharp)
        _, q_drop, _ = stab2.process_frame(blurry)
        self.assertTrue(q_drop.is_blurry)
        for _ in range(3):
            stab2.note_blur_skip()
        _, q_capped, _ = stab2.process_frame(blurry)
        self.assertFalse(q_capped.is_blurry)

    def test_operational_safety_interlocks_roi_and_lot_lifecycle(self) -> None:
        from PySide6.QtWidgets import QApplication
        from desktop.controllers.app_controller import AppController

        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / 'cfg.json'
            db_path = Path(td) / 'ops.db'
            ctrl = AppController(config_path=cfg_path, db_path=db_path, start_workers=False)
            try:
                # 1. ROI geometry check
                self.assertTrue(ctrl.calibration.point_in_roi(500, 300, 1000, 600))
                self.assertFalse(ctrl.calibration.point_in_roi(10, 10, 1000, 600))
                ctrl.set_roi_filter(True)
                self.assertTrue(ctrl.vision_worker.use_roi_filter)
                self.assertTrue(ctrl.config['calibration']['use_roi_filter'])

                # 2. Safety interlock: hardware sorting mode on virtual simulator MUST NOT enable actuation
                ctrl.set_mode('sorting')
                self.assertFalse(ctrl.automation_worker.sorting_enabled)

                # Simulation mode with virtual simulator enables virtual sorting
                ctrl.set_mode('simulation')
                self.assertTrue(ctrl.automation_worker.sorting_enabled)

                # Inspection mode disables sorting actuation
                ctrl.set_mode('inspection')
                self.assertFalse(ctrl.automation_worker.sorting_enabled)

                # 3. Lot lifecycle: create -> count -> complete -> resume
                lot1 = ctrl.create_session('Lo Dong Thap 01', 'Truc', 'Ca sang')
                ctrl._last_counts = {'immature': 5, 'mature': 3, 'overripe': 1, 'recheck': 1}
                summary = ctrl.complete_active_session()
                self.assertIsNotNone(summary)
                assert summary is not None
                self.assertEqual(summary['status'], 'completed')
                self.assertEqual(summary['total_count'], 10)
                self.assertIsNone(ctrl.active_session_id)

                # Re-opening / resuming restores counts cleanly
                resumed = ctrl.resume_session(lot1['id'])
                self.assertIsNotNone(resumed)
                self.assertEqual(ctrl.active_session_id, lot1['id'])
                self.assertEqual(ctrl._last_counts['immature'], 5)
                self.assertEqual(ctrl._last_counts['mature'], 3)
                # 4. Calibration multi-profile save & switch
                p_line2 = CalibrationProfile(
                    name='Bang tai Line 2',
                    camera_to_pusher_cm=55.0,
                    belt_speed_cms=30.0,
                    use_roi_filter=True,
                )
                ctrl.save_calibration(p_line2)
                loaded = ctrl.load_calibration_profile('Bang tai Line 2')
                self.assertIsNotNone(loaded)
                self.assertEqual(ctrl.calibration.camera_to_pusher_cm, 55.0)
                self.assertTrue(ctrl.calibration.use_roi_filter)

                # 5. Quality alarm threshold & E-STOP recovery timing
                alarms: list[tuple[str, str]] = []
                ctrl.quality_alarm_changed.connect(lambda lvl, msg: alarms.append((lvl, msg)))
                ctrl._last_counts = {'immature': 5, 'mature': 2, 'overripe': 3, 'recheck': 2}
                ctrl._evaluate_quality_alarm()
                self.assertTrue(any(lvl == 'warn' and 'Hạt đen' in msg for lvl, msg in alarms))

                ctrl.toggle_estop(True)
                ctrl.toggle_estop(False)
                self.assertIsNotNone(ctrl._last_recovery_sec)
            finally:
                ctrl.shutdown()

            # 4. Verify stale active sessions are cleaned up on next startup
            db_check = LotusDatabase(db_path)
            try:
                orphan = db_check.create_session('Crash Orphan Lot', mode='inspection')
                self.assertEqual(orphan['status'], 'active')
            finally:
                db_check.close()

            ctrl2 = AppController(config_path=cfg_path, db_path=db_path, start_workers=False)
            try:
                cleaned = ctrl2.db.get_session(orphan['id'])
                assert cleaned is not None
                self.assertEqual(cleaned['status'], 'interrupted')
            finally:
                ctrl2.shutdown()

    def test_headless_main_window_all_views(self) -> None:
        from PySide6.QtWidgets import QApplication
        from desktop.controllers.app_controller import AppController
        from desktop.ui.main_window import NAV_ITEMS, MainWindow

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as td:
            ctrl = AppController(
                config_path=Path(td) / 'cfg.json',
                db_path=Path(td) / 'studio.db',
                start_workers=False,
            )
            win = MainWindow(controller=ctrl)
            try:
                for key, _ in NAV_ITEMS:
                    win.switch_to(key)
                    app.processEvents()

                # Verify settings save preserves unrelated config sections (model/calibration/inference)
                ctrl.config['active_model_path'] = '/tmp/preserved_model.pt'
                ctrl.config['inference']['conf'] = 0.42
                win.view_settings.btn_save.click()
                app.processEvents()
                self.assertEqual(ctrl.config['active_model_path'], '/tmp/preserved_model.pt')
                self.assertAlmostEqual(ctrl.config['inference']['conf'], 0.42, places=2)

                # Verify quick live controls sync to config & worker
                win.view_live.spin_quick_conf.setValue(0.35)
                win.view_live.btn_rotate.click()
                app.processEvents()
                self.assertAlmostEqual(ctrl.config['inference']['conf'], 0.35, places=2)
                self.assertEqual(ctrl.config['camera']['rotation'], 90)

                win.switch_to('live')
                app.processEvents()
                sess = ctrl.create_session('Headless Test Batch', 'Tester', 'Verify UI')
                self.assertIsNotNone(sess)
                # Mode/device flow notice: sorting mode on virtual simulator warns user
                ctrl.set_mode('sorting')
                app.processEvents()
                self.assertFalse(win.view_live.flow_banner.isHidden())
                self.assertEqual(win.view_live._flow_action_key, 'devices')
                ctrl.set_mode('inspection')
                app.processEvents()
                self.assertTrue(win.view_live.flow_banner.isHidden())

                # Reset counts syncs both Live UI and active session DB
                ctrl._last_counts = {'immature': 2, 'mature': 1, 'overripe': 0, 'recheck': 0}
                ctrl.reset_counts()
                app.processEvents()
                self.assertEqual(win.view_live.lbl_total.text(), '0')
                self.assertEqual(ctrl.db.get_session(sess['id'])['total_count'], 0)

                # E-STOP locks live Start/Pause/Stop controls and shows red banner
                ctrl.toggle_estop(True)
                app.processEvents()
                self.assertTrue(win.btn_estop.isChecked())
                self.assertFalse(win.view_live.btn_start.isEnabled())
                self.assertFalse(win.view_live.flow_banner.isHidden())
                self.assertEqual(win.view_live._flow_action_key, 'estop')
                ctrl.toggle_estop(False)
                app.processEvents()
                self.assertFalse(win.btn_estop.isChecked())
                self.assertTrue(win.view_live.btn_start.isEnabled())
                self.assertTrue(win.view_live.flow_banner.isHidden())

                # Verify calibration view grabs frame, resets line & switches saved profiles
                win._on_calib_grab()
                win.view_calibration.btn_reset_geom.click()
                app.processEvents()
                self.assertEqual(win.view_calibration.canvas.counting_line_norm, [[0.10, 0.55], [0.90, 0.55]])
                ctrl.save_calibration(CalibrationProfile(name='Ban QC iPhone', use_roi_filter=True))
                app.processEvents()
                self.assertGreaterEqual(win.view_calibration.cmb_profiles.count(), 1)
                self.assertTrue(win.view_live.chk_roi_filter.isChecked())

                # Verify quality alarm banner updates live UI
                ctrl._last_counts = {'immature': 4, 'mature': 2, 'overripe': 4, 'recheck': 2}
                ctrl._evaluate_quality_alarm()
                app.processEvents()
                self.assertFalse(win.view_live.lbl_quality_alarm.isHidden())
            finally:
                ctrl.shutdown()
                win.close()


if __name__ == '__main__':
    unittest.main()
