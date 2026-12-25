"""Temporal tracking, stabilization, and uncertain-seed recheck routing.

Reuses scripts.lotus_video.TrackAggregator and adds:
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
    """Wraps TrackAggregator with industrial sorting decision & event finalization."""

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
    ) -> None:
        self.cross_direction = cross_direction
        self.route_uncertain_to_recheck = route_uncertain_to_recheck
        self.min_vote_share = min_vote_share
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
        self.counts = {'immature': 0, 'mature': 0, 'overripe': 0, 'recheck': 0}

    def set_counting_line(self, line: tuple[tuple[int, int], tuple[int, int]] | None) -> None:
        self.aggregator.counting_line = line

    def update(self, frame_idx: int, detections: list[dict[str, Any]]) -> list[FinalizedSeedEvent]:
        """Update tracker history and return newly finalized seed events on this frame."""
        prev_pts: dict[int, tuple[float, float]] = {}
        for det in detections:
            tid = det.get('track_id')
            if tid is not None and tid in self.aggregator.tracks and self.aggregator.tracks[tid]['trail']:
                prev_pts[int(tid)] = tuple(self.aggregator.tracks[tid]['trail'][-1])

        self.aggregator.update(frame_idx, detections)

        newly_finalized: list[FinalizedSeedEvent] = []
        line = self.aggregator.counting_line
        for det in detections:
            tid = det.get('track_id')
            if tid is None or tid < 0:
                continue
            tid = int(tid)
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

            cid = self.aggregator.resolved_class_id(tid)
            predicted_class = self.aggregator.class_names[cid]
            vote_share = self.aggregator.vote_share(tid)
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

        return newly_finalized

    @property
    def class_switches(self) -> int:
        return self.aggregator.class_switches

    @property
    def stable_class_switches(self) -> int:
        return self.aggregator.stable_class_switches

    def get_track_decision(self, track_id: int) -> tuple[str, float, bool]:
        if track_id in self._finalized:
            ev = self._finalized[track_id]
            return ev.final_decision, ev.vote_share, True
        if track_id in self.aggregator.tracks:
            cid = self.aggregator.resolved_class_id(track_id)
            return self.aggregator.class_names[cid], self.aggregator.vote_share(track_id), False
        return 'unknown', 0.0, False
