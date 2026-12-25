"""Model registry discovery and Ultralytics/ONNX detector loader wrapper."""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.lotus_models import detector_metadata, load_detector
from scripts.lotus_video import LOTUS_CLASS_NAMES, _extract_detections, _reset_tracker, resolve_device
from scripts.lotus_yolo11_refinement import PARENT_SHA256

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class DiscoveredModel:
    name: str
    path: str
    rel_path: str
    group: str
    size_mb: float
    suffix: str
    is_parent_selected: bool = False
    sha256_prefix: str = ''
    sha256_verified: bool = False


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def discover_models(root: Path = REPO_ROOT) -> list[DiscoveredModel]:
    """Scan runs/detect/ and root for trained .pt/.onnx weights, prioritizing rebalanced2048."""
    items: list[DiscoveredModel] = []
    detect_dir = root / 'runs' / 'detect'
    candidates: list[Path] = []
    if detect_dir.is_dir():
        for ext in ('*.pt', '*.onnx'):
            candidates.extend(detect_dir.rglob(ext))
    models_dir = root / 'models'
    if models_dir.is_dir():
        for ext in ('*.pt', '*.onnx'):
            candidates.extend(models_dir.rglob(ext))

    seen: set[str] = set()
    for p in sorted(candidates):
        if p.name.startswith('epoch') and p.name != 'epoch0.pt':
            continue
        if p.name == 'last.pt':
            continue
        key = str(p.resolve())
        if key in seen:
            continue
        seen.add(key)
        try:
            rel = p.relative_to(root).as_posix()
        except ValueError:
            rel = str(p)
        parts = Path(rel).parts
        group = parts[2] if len(parts) > 3 and parts[0] == 'runs' and parts[1] == 'detect' else parts[0]
        run_label = p.parent.parent.name if p.parent.name == 'weights' else p.stem
        size_mb = round(p.stat().st_size / (1024 * 1024), 2)
        is_parent = 'yolo11n_lotus_appearance_v7_chroma_v2_rebalanced2048' in rel and p.name == 'best.pt'
        sha_prefix = ''
        sha_ok = False
        if is_parent:
            full = file_sha256(p)
            sha_prefix = full[:16]
            sha_ok = (full == PARENT_SHA256)
        items.append(
            DiscoveredModel(
                name=run_label,
                path=str(p.resolve()),
                rel_path=rel,
                group=group,
                size_mb=size_mb,
                suffix=p.suffix.lower(),
                is_parent_selected=is_parent,
                sha256_prefix=sha_prefix,
                sha256_verified=sha_ok,
            )
        )

    def _sort_key(m: DiscoveredModel) -> tuple[int, int, str]:
        return (
            0 if m.is_parent_selected else 1,
            0 if m.group == 'rebalanced2048' else (1 if m.group == 'yolo11_refinement' else 2),
            m.rel_path,
        )

    items.sort(key=_sort_key)
    return items


def load_benchmark_csv(root: Path = REPO_ROOT) -> list[dict[str, str]]:
    csv_path = root / 'reports' / 'master_rebalanced2048_models.csv'
    if not csv_path.is_file():
        return []
    with csv_path.open('r', encoding='utf-8') as f:
        return list(csv.DictReader(f))


class LotusDetectorService:
    """Loads and runs YOLO/RT-DETR/ONNX checkpoints using the project's native loaders."""

    def __init__(self) -> None:
        self.model: Any = None
        self.weights_path: str | None = None
        self.meta: dict[str, Any] = {}
        self.device: str = resolve_device('auto')

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self, weights_path: str | Path, device: str = 'auto') -> dict[str, Any]:
        path = Path(weights_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f'Model weights not found: {path}')
        model = load_detector(str(path))
        self.model = model
        self.weights_path = str(path)
        self.device = resolve_device(device)
        meta: dict[str, Any] = {
            'weights_path': str(path),
            'weights_name': path.parent.parent.name if path.parent.name == 'weights' else path.stem,
            'device': self.device,
            'size_mb': round(path.stat().st_size / (1024 * 1024), 2),
        }
        try:
            meta.update(detector_metadata(model))
        except Exception:
            meta.update({'model_family': 'onnx' if path.suffix.lower() == '.onnx' else 'yolo', 'architecture': path.stem})
        self.meta = meta
        return meta

    def reset_tracker(self) -> None:
        if self.model is not None:
            _reset_tracker(self.model)

    def detect_or_track(
        self,
        model_input_bgr: Any,
        plan: dict[str, Any] | None,
        orig_w: int,
        orig_h: int,
        imgsz: int = 1280,
        conf: float = 0.25,
        iou: float = 0.70,
        max_det: int = 1000,
        tracker: str = 'bytetrack.yaml',
        use_track: bool = True,
        preprocess_mode: str = 'lotus_letterbox',
    ) -> list[dict[str, Any]]:
        if self.model is None:
            raise RuntimeError('No model loaded.')
        kwargs: dict[str, Any] = {
            'imgsz': imgsz,
            'conf': conf,
            'iou': iou,
            'max_det': max_det,
            'device': self.device,
            'verbose': False,
        }
        if preprocess_mode == 'lotus_letterbox':
            kwargs['rect'] = False
        if use_track:
            res = self.model.track(source=model_input_bgr, persist=True, tracker=tracker, **kwargs)[0]
        else:
            res = self.model.predict(source=model_input_bgr, **kwargs)[0]
        return _extract_detections(res, plan, orig_w, orig_h, LOTUS_CLASS_NAMES)
