"""Stateful 2D conveyor, encoder, optical sensor, and diverter simulation engine.

Renders REAL photographic lotus seed cutouts extracted from the project dataset
(`simulation/assets/seeds/`) on a clean food-grade light PU conveyor belt.
"""
from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from simulation.conveyor.seed_assets import SeedSpriteLibrary, alpha_blit_bgra
from vision.classification.labels import CLASS_ORDER, CLASS_TRAY_MAP


@dataclass
class SimSeed:
    seed_id: int
    ground_truth: str
    position_cm: float
    lane_offset: float  # -0.6 .. +0.6 across belt width
    radius_px: int
    variant_idx: int = 0
    angle_deg: float = 0.0
    detected: bool = False
    assigned_decision: str | None = None
    routed_tray: str | None = None
    sorted_done: bool = False
    lateral_deflect: float = 0.0
    noisy_pred: str = ''
    noisy_conf: float = 0.9


@dataclass
class SimulationConfig:
    belt_length_cm: float = 80.0
    camera_zone_cm: float = 20.0
    optical_sensor_cm: float = 12.0
    pusher_zone_cm: float = 60.0
    belt_speed_cms: float = 22.0
    encoder_pulses_per_cm: float = 12.0
    spawn_rate_spm: float = 42.0
    noise_flip_prob: float = 0.04
    uncertain_prob: float = 0.04


class ConveyorSimulator:
    """Thread-safe physics simulator using real lotus seed photography."""

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.cfg = config or SimulationConfig()
        self._lock = threading.RLock()
        self._rng = random.Random(42)
        self.sprites = SeedSpriteLibrary()
        self.running = False
        self.estop_active = False
        self.encoder_cm = 0.0
        self.encoder_pulses = 0
        self.optical_sensor_triggered = False
        self.active_pusher_tray: str | None = None
        self.active_pusher_until: float = 0.0
        self._next_seed_id = 1
        self._spawn_accum_sec = 0.0
        self.seeds: list[SimSeed] = []
        self.tray_counts: dict[str, int] = {
            'immature': 0,
            'mature': 0,
            'overripe': 0,
            'recheck': 0,
        }
        self.correct_sorts = 0
        self.total_sorted = 0
        self.missed_actuations = 0
        self.false_rejections = 0

    def reset(self) -> None:
        with self._lock:
            self.encoder_cm = 0.0
            self.encoder_pulses = 0
            self.optical_sensor_triggered = False
            self.active_pusher_tray = None
            self.active_pusher_until = 0.0
            self._next_seed_id = 1
            self._spawn_accum_sec = 0.0
            self.seeds.clear()
            self.tray_counts = {k: 0 for k in ('immature', 'mature', 'overripe', 'recheck')}
            self.correct_sorts = 0
            self.total_sorted = 0
            self.missed_actuations = 0
            self.false_rejections = 0

    def set_params(
        self,
        belt_speed_cms: float | None = None,
        camera_to_pusher_cm: float | None = None,
        spawn_rate_spm: float | None = None,
        encoder_pulses_per_cm: float | None = None,
    ) -> None:
        with self._lock:
            if belt_speed_cms is not None:
                self.cfg.belt_speed_cms = max(2.0, min(120.0, float(belt_speed_cms)))
            if camera_to_pusher_cm is not None:
                d = max(10.0, min(100.0, float(camera_to_pusher_cm)))
                self.cfg.pusher_zone_cm = self.cfg.camera_zone_cm + d
                self.cfg.belt_length_cm = max(80.0, self.cfg.pusher_zone_cm + 20.0)
            if spawn_rate_spm is not None:
                self.cfg.spawn_rate_spm = max(5.0, min(180.0, float(spawn_rate_spm)))
            if encoder_pulses_per_cm is not None:
                self.cfg.encoder_pulses_per_cm = max(1.0, float(encoder_pulses_per_cm))

    @property
    def camera_to_pusher_cm(self) -> float:
        with self._lock:
            return max(1.0, self.cfg.pusher_zone_cm - self.cfg.camera_zone_cm)

    def spawn_seed(self, cls_name: str | None = None) -> SimSeed:
        with self._lock:
            gt = cls_name or self._rng.choices(CLASS_ORDER, weights=(0.35, 0.42, 0.23), k=1)[0]
            count_avail = max(1, self.sprites.count(gt))
            seed = SimSeed(
                seed_id=self._next_seed_id,
                ground_truth=gt,
                position_cm=0.0,
                lane_offset=self._rng.uniform(-0.55, 0.55),
                radius_px=self._rng.randint(24, 30),
                variant_idx=self._rng.randrange(count_avail),
                angle_deg=self._rng.uniform(0.0, 360.0),
                noisy_pred=gt,
                noisy_conf=self._rng.uniform(0.84, 0.98),
            )
            self._next_seed_id += 1
            self.seeds.append(seed)
            return seed

    def fire_diverter(self, tray_key: str, track_id: int | None = None) -> bool:
        with self._lock:
            if self.estop_active:
                return False
            self.active_pusher_tray = tray_key
            self.active_pusher_until = time.monotonic() + 0.28
            target: SimSeed | None = None
            if track_id is not None:
                for s in self.seeds:
                    if s.seed_id == track_id and not s.sorted_done:
                        target = s
                        break
            if target is None:
                candidates = [
                    s for s in self.seeds
                    if not s.sorted_done and abs(s.position_cm - self.cfg.pusher_zone_cm) <= 9.0
                ]
                if candidates:
                    target = min(candidates, key=lambda s: abs(s.position_cm - self.cfg.pusher_zone_cm))
            if target is not None:
                target.sorted_done = True
                target.routed_tray = tray_key
                target.assigned_decision = tray_key
                self.tray_counts[tray_key] = self.tray_counts.get(tray_key, 0) + 1
                self.total_sorted += 1
                if tray_key == target.ground_truth:
                    self.correct_sorts += 1
                elif target.ground_truth == 'mature' and tray_key != 'mature':
                    self.false_rejections += 1
                return True
            return False

    def step(self, dt: float) -> list[dict[str, Any]]:
        with self._lock:
            now = time.monotonic()
            if self.active_pusher_until and now > self.active_pusher_until:
                self.active_pusher_tray = None
                self.active_pusher_until = 0.0

            if not self.running or self.estop_active:
                return []

            delta_cm = self.cfg.belt_speed_cms * max(0.0, min(dt, 0.2))
            self.encoder_cm += delta_cm
            self.encoder_pulses = int(round(self.encoder_cm * self.cfg.encoder_pulses_per_cm))

            interval = 60.0 / max(1.0, self.cfg.spawn_rate_spm)
            self._spawn_accum_sec += dt
            if self._spawn_accum_sec >= interval:
                self._spawn_accum_sec -= interval
                self.spawn_seed()

            sensor_hit = False
            alive: list[SimSeed] = []
            for s in self.seeds:
                s.position_cm += delta_cm
                if abs(s.position_cm - self.cfg.optical_sensor_cm) <= 2.2:
                    sensor_hit = True
                if s.sorted_done:
                    s.lateral_deflect = min(1.0, s.lateral_deflect + dt * 4.0)
                elif s.position_cm > self.cfg.pusher_zone_cm + 9.0:
                    self.missed_actuations += 1
                    s.sorted_done = True
                    s.routed_tray = 'recheck'
                    self.tray_counts['recheck'] += 1
                    self.total_sorted += 1
                if s.position_cm <= self.cfg.belt_length_cm + 4.0 and s.lateral_deflect < 1.0:
                    alive.append(s)
            self.seeds = alive
            self.optical_sensor_triggered = sensor_hit
            return self._camera_detections_locked()

    def _camera_detections_locked(self) -> list[dict[str, Any]]:
        dets: list[dict[str, Any]] = []
        cam_half_cm = 9.0
        w, h = 960, 540
        for s in self.seeds:
            rel_cm = s.position_cm - self.cfg.camera_zone_cm
            if abs(rel_cm) > cam_half_cm:
                continue
            if self._rng.random() < self.cfg.uncertain_prob:
                other = [c for c in CLASS_ORDER if c != s.ground_truth]
                cls_pred = self._rng.choice(other)
                conf = self._rng.uniform(0.45, 0.65)
            elif self._rng.random() < self.cfg.noise_flip_prob:
                other = [c for c in CLASS_ORDER if c != s.ground_truth]
                cls_pred = self._rng.choice(other)
                conf = self._rng.uniform(0.58, 0.78)
            else:
                cls_pred = s.ground_truth
                conf = self._rng.uniform(0.85, 0.98)
            s.noisy_pred = cls_pred
            s.noisy_conf = conf
            s.detected = True

            cx = int(w * (0.5 + s.lane_offset * 0.48))
            cy = int(h * (0.5 + (rel_cm / (2.0 * cam_half_cm)) * 0.85))
            r = s.radius_px
            cid = CLASS_ORDER.index(cls_pred)
            dets.append({
                'xyxy': (float(cx - r), float(cy - r), float(cx + r), float(cy + r)),
                'conf': float(conf),
                'raw_cls_id': cid,
                'raw_class': cls_pred,
                'track_id': s.seed_id,
                'ground_truth': s.ground_truth,
            })
        return dets

    def _draw_light_belt_frame(self, width: int, height: int) -> np.ndarray:
        """Render a clean food-grade light neutral PU conveyor belt (matches real training paper domain)."""
        frame = np.full((height, width, 3), (222, 226, 232), dtype=np.uint8)
        belt_l = int(width * 0.14)
        belt_r = int(width * 0.86)
        # Clean matte white/off-white food-grade belt surface
        cv2.rectangle(frame, (belt_l, 0), (belt_r, height), (236, 238, 241), -1)
        # Brushed aluminum side rails
        cv2.rectangle(frame, (belt_l - 16, 0), (belt_l, height), (186, 192, 200), -1)
        cv2.rectangle(frame, (belt_r, 0), (belt_r + 16, height), (186, 192, 200), -1)
        cv2.line(frame, (belt_l, 0), (belt_l, height), (156, 163, 175), 1)
        cv2.line(frame, (belt_r, 0), (belt_r, height), (156, 163, 175), 1)

        # Subtle moving transverse belt seams
        px_per_cm = height / 18.0
        offset_px = int((self.encoder_cm * px_per_cm) % 72)
        for y in range(offset_px - 72, height, 72):
            cv2.line(frame, (belt_l + 4, y), (belt_r - 4, y), (222, 226, 232), 1)

        # Subtle vertical lighting vignette near rails for depth
        for i in range(10):
            tone = 224 + i
            cv2.line(frame, (belt_l + 1 + i, 0), (belt_l + 1 + i, height), (tone, tone + 2, tone + 4), 1)
            cv2.line(frame, (belt_r - 1 - i, 0), (belt_r - 1 - i, height), (tone, tone + 2, tone + 4), 1)
        return frame

    def render_camera_frame(self, width: int = 960, height: int = 540) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Render a realistic top-down camera frame containing REAL lotus seed photographs."""
        with self._lock:
            frame = self._draw_light_belt_frame(width, height)
            cam_half_cm = 9.0
            dets = self._camera_detections_locked()
            det_by_id = {d['track_id']: d for d in dets}

            for s in self.seeds:
                rel_cm = s.position_cm - self.cfg.camera_zone_cm
                if abs(rel_cm) > cam_half_cm + 2.5:
                    continue
                cx = int(width * (0.5 + s.lane_offset * 0.48))
                cy = int(height * (0.5 + (rel_cm / (2.0 * cam_half_cm)) * 0.85))
                target_sz = int(s.radius_px * 2.15)
                sprite = self.sprites.get_sprite(s.ground_truth, s.variant_idx, target_size=target_sz, angle_deg=s.angle_deg)
                bbox = None
                if sprite is not None:
                    bbox = alpha_blit_bgra(frame, sprite, cx, cy, add_shadow=True)
                else:
                    # Safe fallback only if assets directory missing
                    cv2.circle(frame, (cx, cy), s.radius_px, (120, 150, 90), -1)
                    bbox = (cx - s.radius_px, cy - s.radius_px, cx + s.radius_px, cy + s.radius_px)

                if bbox is not None and s.seed_id in det_by_id:
                    x1, y1, x2, y2 = bbox
                    det_by_id[s.seed_id]['xyxy'] = (float(x1), float(y1), float(x2), float(y2))

            return frame, dets

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            acc = (100.0 * self.correct_sorts / self.total_sorted) if self.total_sorted > 0 else 0.0
            return {
                'running': self.running,
                'estop_active': self.estop_active,
                'belt_length_cm': self.cfg.belt_length_cm,
                'camera_zone_cm': self.cfg.camera_zone_cm,
                'optical_sensor_cm': self.cfg.optical_sensor_cm,
                'pusher_zone_cm': self.cfg.pusher_zone_cm,
                'camera_to_pusher_cm': self.cfg.pusher_zone_cm - self.cfg.camera_zone_cm,
                'belt_speed_cms': self.cfg.belt_speed_cms,
                'encoder_cm': round(self.encoder_cm, 2),
                'encoder_pulses': self.encoder_pulses,
                'spawn_rate_spm': self.cfg.spawn_rate_spm,
                'optical_sensor_triggered': self.optical_sensor_triggered,
                'active_pusher_tray': self.active_pusher_tray,
                'real_assets_count': self.sprites.count(),
                'seeds': [
                    {
                        'seed_id': s.seed_id,
                        'ground_truth': s.ground_truth,
                        'variant_idx': s.variant_idx,
                        'angle_deg': s.angle_deg,
                        'position_cm': s.position_cm,
                        'lane_offset': s.lane_offset,
                        'sorted_done': s.sorted_done,
                        'routed_tray': s.routed_tray,
                        'lateral_deflect': s.lateral_deflect,
                    }
                    for s in self.seeds
                ],
                'tray_counts': dict(self.tray_counts),
                'total_sorted': self.total_sorted,
                'sorting_accuracy_pct': round(acc, 2),
                'missed_actuations': self.missed_actuations,
                'false_rejections': self.false_rejections,
                'tray_labels': dict(CLASS_TRAY_MAP),
            }
