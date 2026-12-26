"""Temporal tracking, hysteresis stabilization, box EMA smoothing, and uncertain-seed recheck routing.

Reuses scripts.lotus_video.TrackAggregator and adds:
- quality- & border-weighted confidence voting
- hysteresis anti-flicker class stabilization (`switch_hysteresis`)
- per-track bounding-box EMA smoothing (`box_ema_alpha`)
- direction-aware counting line checks (prevents reverse-motion double counts)
- uncertain/recheck routing when vote_share < min_vote_share
- one-time finalization events suitable for SQLite logging and actuation scheduling
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from scripts.lotus_video import LOTUS_CLASS_NAMES, TrackAggregator
from vision.counting.line_counter import crossed_with_direction


@dataclass
class FinalizedSeedEvent:
    track_id: int
    predicted_class: str
    final_decision: str  # 'immature' | 'mature' | 'overripe' | 'recheck'
    vote_share: float
    mean_conf: float
    frames_seen: int
    centroid_xy: tuple[float, float]
    frame_idx: int


class TemporalTrackManager:
    """Wraps TrackAggregator with industrial sorting decision, hysteresis & event finalization."""

    def __init__(
        self,
        class_names: dict[int, str] = LOTUS_CLASS_NAMES,
        count_mode: str = 'counting_line',
        min_track_frames: int = 3,
        vote_strategy: str = 'confidence_sum',
        counting_line: tuple[tuple[int, int], tuple[int, int]] | None = None,
        trail_len: int = 24,
        vote_window: int | None = 15,
        min_vote_share: float = 0.65,
        min_track_seconds: float = 0.0,
        source_fps: float = 30.0,
        cross_direction: str = 'any',
        route_uncertain_to_recheck: bool = True,
        switch_hysteresis: float = 0.12,
        box_ema_alpha: float = 0.65,
    ) -> None:
        self.cross_direction = cross_direction
        self.route_uncertain_to_recheck = route_uncertain_to_recheck
        self.min_vote_share = min_vote_share
        self.switch_hysteresis = max(0.0, min(0.5, float(switch_hysteresis)))
        self.box_ema_alpha = max(0.1, min(1.0, float(box_ema_alpha)))
        self.aggregator = TrackAggregator(
            class_names=class_names,
            count_mode=count_mode,
            min_track_frames=min_track_frames,
            vote_strategy=vote_strategy,
            counting_line=counting_line,
            trail_len=trail_len,
            vote_window=vote_window,
            min_vote_share=0.0,  # handled explicitly below for recheck routing
            min_track_seconds=min_track_seconds,
            source_fps=source_fps,
        )
        self._dir_crossed: set[int] = set()
        self._finalized: dict[int, FinalizedSeedEvent] = {}
        self._stable_cls: dict[int, int] = {}
        self._smooth_boxes: dict[int, tuple[float, float, float, float]] = {}
        self._hysteresis_switches: int = 0
        self.max_track_idle_frames: int = 300
        self.counts: dict[str, int] = {'immature': 0, 'mature': 0, 'overripe': 0, 'recheck': 0}

    def reset(self) -> None:
        self.aggregator = TrackAggregator(
            class_names=self.aggregator.class_names,
            count_mode=self.aggregator.count_mode,
            min_track_frames=self.aggregator.min_track_frames,
            vote_strategy=self.aggregator.vote_strategy,
            counting_line=self.aggregator.counting_line,
            trail_len=self.aggregator.trail_len,
            vote_window=self.aggregator.vote_window,
            min_vote_share=0.0,
            min_track_seconds=self.aggregator.min_track_seconds,
            source_fps=self.aggregator.source_fps,
        )
        self._dir_crossed.clear()
        self._finalized.clear()
        self._stable_cls.clear()
        self._smooth_boxes.clear()
        self._hysteresis_switches = 0
        self.counts = {'immature': 0, 'mature': 0, 'overripe': 0, 'recheck': 0}

    def prune_stale_tracks(self, current_frame_idx: int, max_age_frames: int | None = None) -> int:
        """Evict old inactive track histories to keep memory bounded during 24/7 industrial shifts."""
        limit = int(self.max_track_idle_frames if max_age_frames is None else max_age_frames)
        if limit <= 0:
            return 0
        stale_ids = [
            tid for tid, state in self.aggregator.tracks.items()
            if (current_frame_idx - int(state.get('last_frame', current_frame_idx))) > limit
        ]
        for tid in stale_ids:
            self.aggregator.tracks.pop(tid, None)
            self._finalized.pop(tid, None)
            self._stable_cls.pop(tid, None)
            self._smooth_boxes.pop(tid, None)
            self._dir_crossed.discard(tid)
        return len(stale_ids)

    def set_counting_line(self, line: tuple[tuple[int, int], tuple[int, int]] | None) -> None:
        self.aggregator.counting_line = line

    def _class_vote_shares(self, track_id: int) -> dict[int, float]:
        state = self.aggregator.tracks.get(track_id)
        if not state:
            return {}
        if self.aggregator.vote_strategy == 'majority':
            counts = state['class_frame_counts']
            total = float(sum(counts.values()))
            if total <= 0:
                return {}
            return {int(cid): float(cnt) / total for cid, cnt in counts.items()}
        sums = state['class_conf_sums']
        total = float(sum(sums.values()))
        if total <= 0:
            return {}
        return {int(cid): float(val) / total for cid, val in sums.items()}

    def _update_hysteresis_class(self, track_id: int) -> tuple[int, float]:
        shares = self._class_vote_shares(track_id)
        if not shares:
            cid = self.aggregator.resolved_class_id(track_id)
            return cid, self.aggregator.vote_share(track_id)

        best_cid, best_share = max(shares.items(), key=lambda kv: kv[1])
        prev_cid = self._stable_cls.get(track_id)
        if prev_cid is None or prev_cid not in shares:
            self._stable_cls[track_id] = best_cid
            return best_cid, best_share

        if best_cid != prev_cid:
            prev_share = shares.get(prev_cid, 0.0)
            if (best_share - prev_share) >= self.switch_hysteresis:
                self._stable_cls[track_id] = best_cid
                self._hysteresis_switches += 1
                return best_cid, best_share
            return prev_cid, prev_share
        return prev_cid, best_share

    def _update_smoothed_box(
        self,
        track_id: int,
        raw_xyxy: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        prev = self._smooth_boxes.get(track_id)
        if prev is None or self.box_ema_alpha >= 0.999:
            box = tuple(float(v) for v in raw_xyxy)
        else:
            a = self.box_ema_alpha
            box = tuple(a * float(c) + (1.0 - a) * float(p) for c, p in zip(raw_xyxy, prev))
        self._smooth_boxes[track_id] = box  # type: ignore[assignment]
        return box  # type: ignore[return-value]

    def get_smoothed_box(
        self,
        track_id: int | None,
        fallback_xyxy: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        if track_id is not None and int(track_id) in self._smooth_boxes:
            return self._smooth_boxes[int(track_id)]
        return tuple(float(v) for v in fallback_xyxy)  # type: ignore[return-value]

    def update(self, frame_idx: int, detections: list[dict[str, Any]]) -> list[FinalizedSeedEvent]:
        """Update tracker history with quality-weighted detections and return newly finalized events."""
        prev_pts: dict[int, tuple[float, float]] = {}
        weighted_dets: list[dict[str, Any]] = []
        for det in detections:
            tid = det.get('track_id')
            if tid is not None and tid in self.aggregator.tracks and self.aggregator.tracks[tid]['trail']:
                prev_pts[int(tid)] = tuple(self.aggregator.tracks[tid]['trail'][-1])
            if tid is not None and int(tid) >= 0:
                self._update_smoothed_box(int(tid), det['xyxy'])
            # Apply frame/border quality weight into confidence_sum voting
            vw = float(det.get('vote_weight', 1.0))
            if abs(vw - 1.0) > 1e-3:
                d_copy = dict(det)
                d_copy['conf'] = max(0.01, float(det.get('conf', 0.0)) * vw)
                weighted_dets.append(d_copy)
            else:
                weighted_dets.append(det)

        self.aggregator.update(frame_idx, weighted_dets)

        newly_finalized: list[FinalizedSeedEvent] = []
        line = self.aggregator.counting_line
        for det in detections:
            tid = det.get('track_id')
            if tid is None or tid < 0:
                continue
            tid = int(tid)
            self._update_hysteresis_class(tid)
            if tid in self._finalized:
                continue

            state = self.aggregator.tracks[tid]
            curr_pt = tuple(state['trail'][-1])

            if self.aggregator.count_mode == 'counting_line' and line is not None:
                if tid in prev_pts and tid not in self._dir_crossed:
                    if crossed_with_direction(prev_pts[tid], curr_pt, line, self.cross_direction):
                        self._dir_crossed.add(tid)
                eligible = (tid in self._dir_crossed) and (state['frames_seen'] >= self.aggregator.min_track_frames)
            else:
                eligible = state['frames_seen'] >= self.aggregator.min_track_frames

            if not eligible:
                continue

            elapsed_sec = (state['last_frame'] - state['first_frame']) / max(self.aggregator.source_fps, 1e-6)
            if elapsed_sec < self.aggregator.min_track_seconds:
                continue

            cid, vote_share = self._update_hysteresis_class(tid)
            predicted_class = self.aggregator.class_names[cid]
            obs = list(state['observations'])
            mean_conf = (sum(c for _, c in obs) / len(obs)) if obs else float(det.get('conf', 0.0))

            if vote_share < self.min_vote_share:
                if self.route_uncertain_to_recheck:
                    final_decision = 'recheck'
                else:
                    continue
            else:
                final_decision = predicted_class

            ev = FinalizedSeedEvent(
                track_id=tid,
                predicted_class=predicted_class,
                final_decision=final_decision,
                vote_share=vote_share,
                mean_conf=mean_conf,
                frames_seen=int(state['frames_seen']),
                centroid_xy=curr_pt,
                frame_idx=frame_idx,
            )
            self._finalized[tid] = ev
            self.counts[final_decision] = self.counts.get(final_decision, 0) + 1
            newly_finalized.append(ev)

        if frame_idx > 0 and (frame_idx % 60 == 0):
            self.prune_stale_tracks(frame_idx)

        return newly_finalized

    @property
    def class_switches(self) -> int:
        return self.aggregator.class_switches

    @property
    def stable_class_switches(self) -> int:
        return self._hysteresis_switches

    def get_track_decision(self, track_id: int) -> tuple[str, float, bool]:
        if track_id in self._finalized:
            ev = self._finalized[track_id]
            return ev.final_decision, ev.vote_share, True
        if track_id in self.aggregator.tracks:
            cid, share = self._update_hysteresis_class(track_id)
            return self.aggregator.class_names[cid], share, False
        return 'unknown', 0.0, False
