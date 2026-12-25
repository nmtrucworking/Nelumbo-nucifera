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
from vision.counting.line_counter import crossed_with_direction
from vision.inference.detector import discover_models, load_benchmark_csv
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
        models = discover_models(REPO_ROOT)
        self.assertGreater(len(models), 0)
        self.assertTrue(any(m.is_parent_selected and m.sha256_verified for m in models))
        bench = load_benchmark_csv(REPO_ROOT)
        self.assertEqual(len(bench), 3)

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
                sess = ctrl.create_session('Headless Test Batch', 'Tester', 'Verify UI')
                self.assertIsNotNone(sess)
                ctrl.toggle_estop(True)
                self.assertTrue(win.btn_estop.isChecked())
                ctrl.toggle_estop(False)
                self.assertFalse(win.btn_estop.isChecked())
                # Verify calibration view grabs simulated frame
                win._on_calib_grab()
                app.processEvents()
            finally:
                ctrl.shutdown()
                win.close()


if __name__ == '__main__':
    unittest.main()
