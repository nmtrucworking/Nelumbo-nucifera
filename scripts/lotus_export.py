"""Shared benchmark specification, summary table, and ZIP/Google Drive export helper for Lotus training runs."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
import pandas as pd
import torch
import ultralytics
import yaml

try:
    from .lotus_dataset import NAMES
    from .lotus_models import MODEL_SPECS, detector_metadata, load_registered, default_checkpoint
except ImportError:
    from lotus_dataset import NAMES
    from lotus_models import MODEL_SPECS, detector_metadata, load_registered, default_checkpoint


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _safe_f1(p, r) -> float | None:
    if p is None or r is None:
        return None
    p, r = float(p), float(r)
    return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0


def _resolve_active_run_dir(root_dir: Path, model_key: str, run_dir: Path | None = None,
                            run_name: str | None = None) -> Path:
    if run_dir is not None and (Path(run_dir) / 'weights/best.pt').is_file():
        return Path(run_dir).resolve()
    spec = MODEL_SPECS[model_key]
    prefix = spec.architecture.replace('-', '_')
    detect_dir = root_dir / 'runs/detect'
    preferred = default_checkpoint(root_dir, model_key)
    if preferred.is_file():
        return preferred.parent.parent.resolve()
    candidates = sorted(
        [
            d for d in detect_dir.rglob(f'{prefix}*')
            if d.is_dir()
            and not any(tag in d.name for tag in ('_validation', '_test'))
            and (d / 'weights/best.pt').is_file()
        ],
        key=lambda d: (d / 'weights/best.pt').stat().st_mtime,
    )
    fallback = detect_dir / (run_name or f'{prefix}_lotus_hardneg_v6_crop2048')
    return candidates[-1].resolve() if candidates else Path(run_dir or fallback).resolve()


def _extract_det_metrics(det_metrics, split_name: str, model_label: str, run_label: str):
    box = det_metrics.box
    speed = dict(getattr(det_metrics, 'speed', {}) or {})
    pre_ms = float(speed.get('preprocess', 0.0))
    inf_ms = float(speed.get('inference', 0.0))
    post_ms = float(speed.get('postprocess', 0.0))
    total_ms = pre_ms + inf_ms + post_ms
    fps = (1000.0 / total_ms) if total_ms > 0 else None

    mp, mr = float(box.mp), float(box.mr)
    overall = {
        'split': split_name,
        'precision': mp,
        'recall': mr,
        'f1': _safe_f1(mp, mr),
        'mAP50': float(box.map50),
        'mAP75': float(box.map75),
        'mAP50_95': float(box.map),
        'fitness': float(det_metrics.fitness),
        'preprocess_ms': pre_ms,
        'inference_ms': inf_ms,
        'postprocess_ms': post_ms,
        'total_ms_per_image': total_ms,
        'fps': fps,
        'save_dir': str(getattr(det_metrics, 'save_dir', '')),
    }

    nt_per_cls = getattr(det_metrics, 'nt_per_class', None)
    nt_per_img = getattr(det_metrics, 'nt_per_image', None)
    measured = {int(cid): idx for idx, cid in enumerate(box.ap_class_index)}
    per_class_rows = []
    for cid, cname in enumerate(NAMES):
        idx = measured.get(cid)
        p_val = float(box.p[idx]) if idx is not None else None
        r_val = float(box.r[idx]) if idx is not None else None
        f1_val = float(box.f1[idx]) if (idx is not None and len(box.f1) > idx) else _safe_f1(p_val, r_val)
        per_class_rows.append({
            'model': model_label,
            'run_name': run_label,
            'split': split_name,
            'class_id': cid,
            'class_name': cname,
            'target_images': int(nt_per_img[cid]) if nt_per_img is not None and len(nt_per_img) > cid else None,
            'target_instances': int(nt_per_cls[cid]) if nt_per_cls is not None and len(nt_per_cls) > cid else None,
            'precision': p_val,
            'recall': r_val,
            'f1': f1_val,
            'mAP50': float(box.ap50[idx]) if idx is not None else None,
            'mAP50_95': float(box.ap[idx]) if idx is not None else None,
        })

    cm_df = None
    cm_obj = getattr(det_metrics, 'confusion_matrix', None)
    if cm_obj is not None and getattr(cm_obj, 'matrix', None) is not None:
        mat = np.asarray(cm_obj.matrix)
        row_labels = [f'pred_{n}' for n in NAMES] + ['pred_background']
        col_labels = [f'true_{n}' for n in NAMES] + ['true_background']
        if mat.shape == (len(row_labels), len(col_labels)):
            cm_df = pd.DataFrame(mat.astype(int), index=row_labels, columns=col_labels)
            immature_gt_total = int(mat[:, 0].sum())
            immature_to_mature = int(mat[1, 0])
            overall['cm_immature_to_mature_count'] = immature_to_mature
            overall['cm_immature_to_mature_rate'] = (
                immature_to_mature / immature_gt_total if immature_gt_total > 0 else None
            )
    return overall, per_class_rows, cm_df


def export_benchmark_bundle(
    root: Path,
    model_key: str,
    run_dir: Path | None = None,
    run_name: str | None = None,
    data_dir: Path | None = None,
    device: str = '0',
    validation_metrics=None,
    test_metrics=None,
    run_val_if_missing: bool = True,
    pack_artifacts: bool = True,
    export_formats: list[str] | tuple[str, ...] = (),
    include_last_pt: bool = False,
    include_eval_runs: bool = True,
    save_to_drive: bool = True,
    drive_export_dir: Path = Path('/content/drive/MyDrive/lotus_exports'),
    download_via_browser: bool = False,
) -> dict | None:
    """Export architecture specs, summary CSVs, and optional ZIP archive (with Google Drive backup)."""
    from IPython.display import display
    from ultralytics.utils.torch_utils import get_flops, get_num_gradients, get_num_params

    root = Path(root).resolve()
    in_colab = importlib.util.find_spec('google.colab') is not None
    active_run_dir = _resolve_active_run_dir(root, model_key, run_dir=run_dir, run_name=run_name)
    best_pt = active_run_dir / 'weights/best.pt'
    if not best_pt.is_file():
        print(f'Chưa có best.pt tại {best_pt} — hãy chạy huấn luyện trước khi xuất thông số.')
        return None

    data_dir = Path(data_dir or (root / 'yolo_dataset_rebalanced2048_colorpreserve')).resolve()
    run_label = active_run_dir.name
    exp_path = active_run_dir / 'experiment.json'
    exp_info = json.loads(exp_path.read_text(encoding='utf-8')) if exp_path.is_file() else {}
    args_path = active_run_dir / 'args.yaml'
    trainer_args = yaml.safe_load(args_path.read_text(encoding='utf-8')) if args_path.is_file() else {}
    eval_imgsz = int(exp_info.get('imgsz') or trainer_args.get('imgsz') or 2048)
    eval_batch = int(exp_info.get('batch') or trainer_args.get('batch') or 1)

    print(f'[Export 1/4] Nạp checkpoint: {best_pt}', flush=True)
    loaded_model = load_registered(model_key, best_pt)
    runtime_meta = detector_metadata(loaded_model)
    net = loaded_model.model
    n_params = int(get_num_params(net))
    n_grads = int(get_num_gradients(net))
    n_layers = len(list(net.modules()))
    print('[Export 2/4] Đo kiến trúc/FLOPs và tạo báo cáo; chưa sao lưu Drive.', flush=True)
    gflops_640 = round(float(get_flops(net, imgsz=640)), 3)
    gflops_eval = round(float(get_flops(net, imgsz=eval_imgsz)), 3)
    best_size_mb = round(best_pt.stat().st_size / (1024 ** 2), 3)
    best_sha256 = _sha256_file(best_pt)
    last_pt = active_run_dir / 'weights/last.pt'
    last_size_mb = round(last_pt.stat().st_size / (1024 ** 2), 3) if last_pt.is_file() else None

    architecture_specs = {
        'model_name': model_key,
        **runtime_meta,
        'initial_weights': exp_info.get('initial_weights', MODEL_SPECS[model_key].pretrained),
        'layers': n_layers,
        'parameters': n_params,
        'parameters_millions': round(n_params / 1e6, 3),
        'gradients': n_grads,
        'gflops_at_640': gflops_640,
        'gflops_at_train_imgsz': gflops_eval,
        'train_imgsz': eval_imgsz,
        'best_pt_size_mb': best_size_mb,
        'last_pt_size_mb': last_size_mb,
        'best_pt_sha256': best_sha256,
    }

    gpu_name = (
        torch.cuda.get_device_name(0) if torch.cuda.is_available()
        else ('Apple Silicon MPS' if str(device) == 'mps' else 'CPU')
    )
    gpu_vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        if torch.cuda.is_available() else None
    )

    history_summary = {}
    csv_file = active_run_dir / 'results.csv'
    if csv_file.is_file():
        hist_df = pd.read_csv(csv_file)
        hist_df.columns = hist_df.columns.str.strip()
        if len(hist_df) > 0:
            sel_col = 'metrics/mAP50-95(B)'
            best_idx = int(hist_df[sel_col].idxmax()) if sel_col in hist_df else len(hist_df) - 1
            best_row = hist_df.loc[best_idx]
            last_row = hist_df.iloc[-1]
            total_time_s = float(last_row['time']) if 'time' in hist_df else None
            history_summary = {
                'epochs_logged': int(len(hist_df)),
                'best_epoch': int(best_row['epoch']) if 'epoch' in best_row else best_idx + 1,
                'last_epoch': int(last_row['epoch']) if 'epoch' in last_row else len(hist_df),
                'total_train_time_sec': round(total_time_s, 2) if total_time_s is not None else None,
                'total_train_time_min': round(total_time_s / 60.0, 2) if total_time_s is not None else None,
                'sec_per_epoch': round(total_time_s / len(hist_df), 2) if total_time_s is not None else None,
                'best_epoch_val_precision': float(best_row.get('metrics/precision(B)', np.nan)),
                'best_epoch_val_recall': float(best_row.get('metrics/recall(B)', np.nan)),
                'best_epoch_val_mAP50': float(best_row.get('metrics/mAP50(B)', np.nan)),
                'best_epoch_val_mAP50_95': float(best_row.get('metrics/mAP50-95(B)', np.nan)),
            }

    val_obj = validation_metrics
    val_yaml = data_dir / ('data_val_real.yaml' if (data_dir / 'data_val_real.yaml').is_file() else 'data.yaml')
    if val_obj is None and run_val_if_missing and val_yaml.is_file():
        val_obj = load_registered(model_key, best_pt).val(
            data=str(val_yaml), split='val', imgsz=eval_imgsz, batch=eval_batch,
            conf=0.001, iou=0.7, max_det=1000, device=device, workers=0,
            agnostic_nms=False, augment=False, plots=True,
            project=str(active_run_dir.parent), name=run_label + '_validation', exist_ok=True,
        )

    val_overall, all_per_class_rows = {}, []
    if val_obj is not None:
        val_overall, val_cls_rows, val_cm_df = _extract_det_metrics(val_obj, 'val', model_key, run_label)
        all_per_class_rows.extend(val_cls_rows)
        if val_cm_df is not None:
            val_cm_df.to_csv(active_run_dir / 'confusion_matrix_val.csv')

    test_overall = {'evaluated': False}
    if test_metrics is not None:
        t_ov, t_cls_rows, t_cm_df = _extract_det_metrics(test_metrics, 'test', model_key, run_label)
        test_overall = {'evaluated': True, **t_ov}
        all_per_class_rows.extend(t_cls_rows)
        if t_cm_df is not None:
            t_cm_df.to_csv(active_run_dir / 'confusion_matrix_test.csv')

    exported_paths = []
    for fmt in export_formats:
        exp_model = load_registered(model_key, best_pt)
        out_file = Path(exp_model.export(format=fmt, imgsz=eval_imgsz, dynamic=False, simplify=(fmt == 'onnx')))
        exported_paths.append({
            'format': fmt,
            'path': out_file.relative_to(root).as_posix(),
            'size_mb': round(out_file.stat().st_size / (1024 ** 2), 3),
            'sha256': _sha256_file(out_file),
        })

    aug_cfg = exp_info.get('augmentation') or {}
    environment_info = {
        'exported_at_utc': datetime.now(timezone.utc).isoformat(),
        'in_colab': in_colab,
        'device': str(device),
        'gpu_name': gpu_name,
        'gpu_vram_gb': gpu_vram_gb,
        'ultralytics_version': exp_info.get('ultralytics', ultralytics.__version__),
        'torch_version': exp_info.get('torch', torch.__version__),
        'cuda_version': torch.version.cuda,
        'git_commit': exp_info.get('git_commit'),
    }

    benchmark_report = {
        'run_name': run_label,
        'run_dir': str(active_run_dir),
        'architecture': architecture_specs,
        'environment': environment_info,
        'training_contract': exp_info,
        'trainer_args': trainer_args,
        'training_history': history_summary,
        'validation': val_overall,
        'test': test_overall,
        'per_class': all_per_class_rows,
        'exported_formats': exported_paths,
    }
    val_by_cls = {r['class_name']: r for r in all_per_class_rows if r['split'] == 'val'}
    test_by_cls = {r['class_name']: r for r in all_per_class_rows if r['split'] == 'test'}
    summary_row = {
        'model': model_key,
        'architecture': runtime_meta['architecture'],
        'model_family': runtime_meta['model_family'],
        'postprocess': runtime_meta['postprocess'],
        'run_name': run_label,
        'profile': exp_info.get('profile'),
        'completed': exp_info.get('completed', False),
        'dataset_fingerprint': exp_info.get('dataset_fingerprint'),
        'gpu_name': gpu_name,
        'params_M': architecture_specs['parameters_millions'],
        'gflops_640': gflops_640,
        'gflops_train_imgsz': gflops_eval,
        'best_pt_mb': best_size_mb,
        'imgsz': eval_imgsz,
        'batch': eval_batch,
        'epochs_completed': exp_info.get('epochs_completed', history_summary.get('epochs_logged')),
        'best_epoch': history_summary.get('best_epoch'),
        'train_time_min': history_summary.get('total_train_time_min'),
        'sec_per_epoch': history_summary.get('sec_per_epoch'),
        'val_mAP50': val_overall.get('mAP50', history_summary.get('best_epoch_val_mAP50')),
        'val_mAP50_95': val_overall.get('mAP50_95', history_summary.get('best_epoch_val_mAP50_95')),
        'val_immature_mAP50_95': val_by_cls.get('immature', {}).get('mAP50_95'),
        'val_mature_mAP50_95': val_by_cls.get('mature', {}).get('mAP50_95'),
        'val_overripe_mAP50_95': val_by_cls.get('overripe', {}).get('mAP50_95'),
        'val_immature_to_mature_rate': val_overall.get('cm_immature_to_mature_rate'),
        'test_evaluated': test_overall.get('evaluated', False),
        'test_mAP50_95': test_overall.get('mAP50_95'),
        'test_immature_mAP50_95': test_by_cls.get('immature', {}).get('mAP50_95'),
    }

    (active_run_dir / 'benchmark_specs.json').write_text(
        json.dumps(benchmark_report, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    summary_df = pd.DataFrame([summary_row])
    summary_df.to_csv(active_run_dir / 'benchmark_summary.csv', index=False)
    per_class_df = pd.DataFrame(all_per_class_rows)
    if not per_class_df.empty:
        per_class_df.to_csv(active_run_dir / 'benchmark_per_class.csv', index=False)

    display(pd.DataFrame([architecture_specs]))
    display(summary_df.round(4))
    if not per_class_df.empty:
        display(per_class_df.round(4))

    if pack_artifacts:
        folders = [active_run_dir]
        if include_eval_runs:
            for suffix in ('_validation', '_test'):
                for extra_dir in sorted(active_run_dir.parent.glob(f'{run_label}{suffix}*')):
                    if extra_dir.is_dir() and extra_dir not in folders:
                        folders.append(extra_dir)
        out_bundle_dir = Path('/content') if in_colab else (root / 'outputs')
        out_bundle_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        zip_path = out_bundle_dir / f'{run_label}_benchmark_{stamp}.zip'

        archived_count = 0
        print(f'[Export 3/4] Đóng gói ZIP local: {zip_path}', flush=True)
        with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for folder in folders:
                for item in sorted(folder.rglob('*')):
                    if not item.is_file() or (not include_last_pt and item.name == 'last.pt'):
                        continue
                    archive.write(item, item.relative_to(root).as_posix())
                    archived_count += 1
                    if archived_count % 25 == 0:
                        print(f'  ZIP: đã ghi {archived_count} tệp', flush=True)
        print(f'Đã đóng gói {archived_count} file ({zip_path.stat().st_size / 1024**2:.2f} MB) -> {zip_path}')

        if in_colab and save_to_drive:
            from google.colab import drive
            if not Path('/content/drive/MyDrive').is_dir():
                drive.mount('/content/drive')
            drive_export_dir = Path(drive_export_dir)
            drive_export_dir.mkdir(parents=True, exist_ok=True)
            print(f'[Export 4/4] Chép {zip_path.stat().st_size / 1024**2:.2f} MB lên Drive; ZIP local đã có tại {zip_path}', flush=True)
            shutil.copy2(zip_path, drive_export_dir / zip_path.name)
            run_report_drive = drive_export_dir / f'{run_label}_reports'
            run_report_drive.mkdir(parents=True, exist_ok=True)
            for rep in active_run_dir.glob('*.csv'):
                shutil.copy2(rep, run_report_drive / rep.name)
            for rep in active_run_dir.glob('*.json'):
                shutil.copy2(rep, run_report_drive / rep.name)
            print('Đã sao lưu lên Google Drive:', drive_export_dir / zip_path.name)

        if in_colab and download_via_browser:
            from google.colab import files
            files.download(str(zip_path))

    return benchmark_report
