"""Shared model registry and native Ultralytics loaders for Lotus experiments."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    family: str
    architecture: str
    pretrained: str
    run_name: str
    postprocess: str


MODEL_SPECS = {
    'YOLO11n': ModelSpec('yolo', 'yolo11n', 'yolo11n.pt', 'yolo11n_lotus_appearance_v3', 'class-aware NMS'),
    'YOLOv8n': ModelSpec('yolo', 'yolov8n', 'yolov8n.pt', 'yolov8n_lotus_appearance_v3', 'class-aware NMS'),
    'YOLO26x': ModelSpec('yolo', 'yolo26x', 'yolo26x.pt', 'yolo26x_lotus_accuracy_v3', 'one-to-many head + class-aware NMS (accuracy profile)'),
    'RT-DETR-X': ModelSpec('rtdetr', 'rtdetr-x', 'rtdetr-x.pt', 'rtdetr_x_lotus_accuracy_v3', 'native Transformer decoder (NMS-free)'),
}


def default_checkpoint(root, model_name):
    """Find a checkpoint by experiment version, including grouped local runs."""
    detect = Path(root) / 'runs/detect'
    spec = MODEL_SPECS[model_name]
    prefix = spec.architecture.replace('-', '_')
    current = detect / 'rebalanced2048' / f'{prefix}_lotus_appearance_v7_chroma_v2_rebalanced2048/weights/best.pt'
    if current.is_file():
        return current
    for tag, group in [('appearance_v7_chroma_v2', 'v7_appearance_only'),
                       ('appearance_v7_chroma', 'v7_appearance_only'),
                       ('hardneg_v6', 'v6_hardneg'), ('hardneg_v5', 'v5_hardneg')]:
        filename = f'{prefix}_lotus_{tag}_crop2048/weights/best.pt'
        for parent in (detect / group, detect):
            candidate = parent / filename
            if candidate.is_file():
                return candidate
    filename = f'{spec.run_name}_crop2048/weights/best.pt'
    for parent in (detect / 'v3_appearance', detect):
        candidate = parent / filename
        if candidate.is_file():
            return candidate
    return detect / 'v6_hardneg' / f'{prefix}_lotus_hardneg_v6_crop2048/weights/best.pt'


_LEGACY_SCALES = {(0.33, 0.25): 'n', (0.33, 0.5): 's', (0.67, 0.75): 'm', (1.0, 1.0): 'l', (1.0, 1.25): 'x'}


def _legacy_architecture(model, config):
    """Older checkpoints (e.g. early yolov8n.pt) omit yaml_file/scale; infer from blocks and multipliers."""
    blocks = {type(m).__name__ for m in model.model.modules()}
    if 'C2f' not in blocks or 'C3k2' in blocks:
        return ''
    key = (round(float(config.get('depth_multiple', 0)), 2), round(float(config.get('width_multiple', 0)), 2))
    scale = _LEGACY_SCALES.get(key, '')
    return 'yolov8' + scale if scale else ''


def model_architecture(model):
    config = model.model.yaml
    name = Path(config.get('yaml_file') or '').stem
    scale = config.get('scale') or ''
    if not name:
        return _legacy_architecture(model, config)
    if name in {'yolo26', 'yolo11', 'yolov8'} and scale:
        name += scale
    return name


def load_detector(weights, family='auto'):
    """Snapshots named best.pt/weights_used.pt retain their actual model family."""
    from ultralytics import RTDETR, YOLO
    if family == 'auto':
        path = Path(weights)
        if path.stem.startswith('rtdetr'):
            family = 'rtdetr'
        elif path.is_file() and path.suffix == '.pt':
            from ultralytics.nn.tasks import RTDETRDetectionModel, torch_safe_load
            checkpoint, _ = torch_safe_load(str(path))
            network = checkpoint.get('ema') or checkpoint.get('model')
            family = 'rtdetr' if isinstance(network, RTDETRDetectionModel) else 'yolo'
            del network, checkpoint
        else:
            family = 'yolo'
    if family not in {'yolo', 'rtdetr'}:
        raise ValueError(f'Unknown model family: {family}')
    return (RTDETR if family == 'rtdetr' else YOLO)(str(weights))


def load_registered(name, weights):
    spec = MODEL_SPECS[name]
    model = load_detector(weights, spec.family)
    if model.task != 'detect' or model_architecture(model) != spec.architecture:
        raise ValueError(f'{name}: expected {spec.architecture}, received {model_architecture(model)}')
    if name == 'YOLO26x':
        head = model.model.model[-1]
        if getattr(head, 'cv2', None) is None:
            raise ValueError('YOLO26 accuracy profile requires the unfused one-to-many head')
        model.model.end2end = False
    return model


def detector_metadata(model):
    """Describe the effective runtime branch rather than inferring NMS from a model name."""
    from ultralytics import RTDETR
    transformer = isinstance(model, RTDETR)
    end2end = bool(getattr(model.model, 'end2end', False))
    return dict(model_family='rtdetr' if transformer else 'yolo', architecture=model_architecture(model),
                postprocess='native NMS-free' if transformer or end2end else 'class-aware NMS',
                nms_iou_effective=not (transformer or end2end))
