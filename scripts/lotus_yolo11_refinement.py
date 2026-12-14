"""Controlled YOLO11n continuation, validated on real validation only."""
from pathlib import Path
import json
import zipfile

from scripts.lotus_dataset import digest
from scripts.lotus_complete_dataset import STANDARD_FINGERPRINT

PARENT_RUN = 'yolo11n_lotus_appearance_v7_chroma_v2_rebalanced2048'
PARENT_SHA256 = '0b26503e2a420fb4db3a7c94ffe34feaae374ba29575c47fdbfa637058a8a79c'


def refinement_profile(name='gentle_geometry'):
    """A/B profiles share parent, LR and epoch budget; vary geometric augmentation."""
    common=dict(lr0=0.00005,lrf=0.1,warmup_epochs=1.0,freeze=0)
    if name=='continue_control':
        return dict(common,degrees=15.0,translate=0.08,scale=0.5,mosaic=0.5,close_mosaic=10)
    if name=='gentle_geometry':
        return dict(common,degrees=5.0,translate=0.02,scale=0.15,mosaic=0.0,close_mosaic=0)
    raise ValueError('Unknown refinement profile; use continue_control or gentle_geometry')


def resolve_parent_checkpoint(root, preferred=None, drive_export_dir=None):
    """Require the reviewed epoch-48 weights, never silently fall back to COCO."""
    root=Path(root)
    candidate=Path(preferred) if preferred else root/'runs/detect/rebalanced2048'/PARENT_RUN/'weights/best.pt'
    if candidate.is_file():
        if digest(candidate)!=PARENT_SHA256:raise ValueError('Parent checkpoint SHA256 differs from reviewed epoch-48 model')
        return candidate
    if preferred is not None:
        raise FileNotFoundError(f'Explicit parent checkpoint missing: {candidate}')
    if drive_export_dir is not None:
        archives=sorted(Path(drive_export_dir).glob(PARENT_RUN+'_benchmark_*.zip'),reverse=True)
        for archive in archives:
            with zipfile.ZipFile(archive) as z:
                for member in z.namelist():
                    if not member.endswith('/weights/best.pt'):continue
                    content=z.read(member)
                    import hashlib
                    if hashlib.sha256(content).hexdigest()!=PARENT_SHA256:continue
                    candidate.parent.mkdir(parents=True,exist_ok=True)
                    with candidate.open('xb') as handle:handle.write(content)
                    return candidate
    raise FileNotFoundError('Reviewed YOLO11n epoch-48 checkpoint not found. Set PARENT_WEIGHTS_OVERRIDE or mount Drive containing its benchmark ZIP. No COCO fallback.')


def validation_selection(baseline_map, candidate_map, baseline_op, candidate_op, map_tolerance=0.005, f1_tolerance=0.005):
    """Explicit trade-off guard, not a statistically established significance test."""
    for row in (baseline_op,candidate_op):
        if row['val_split']!='val':raise ValueError('Selection must use real validation only')
    if int(baseline_op['images'])!=int(candidate_op['images']):raise ValueError('Validation sample count differs')
    keys=('immature_gt_objects','mature_gt_objects','ground_truth_objects')
    if any(int(baseline_op[k])!=int(candidate_op[k]) for k in keys):raise ValueError('Validation ground truth differs')
    checks=dict(
        map_preserved=candidate_map>=baseline_map-map_tolerance,
        macro_f1_preserved=float(candidate_op['op_macro_f1'])>=float(baseline_op['op_macro_f1'])-f1_tolerance,
        immature_to_mature_not_worse=float(candidate_op['immature_to_mature_rate'])<=float(baseline_op['immature_to_mature_rate'])+1e-9,
        mature_to_immature_not_worse=float(candidate_op['mature_to_immature_rate'])<=float(baseline_op['mature_to_immature_rate'])+1e-9,
    )
    strict_gain=(candidate_map>baseline_map+1e-6 or float(candidate_op['op_macro_f1'])>float(baseline_op['op_macro_f1'])+1e-6
                 or float(candidate_op['immature_to_mature_rate'])<float(baseline_op['immature_to_mature_rate'])-1e-9
                 or float(candidate_op['mature_to_immature_rate'])<float(baseline_op['mature_to_immature_rate'])-1e-9)
    promote=all(checks.values()) and strict_gain
    return dict(promote_candidate=promote,checks=checks,strict_gain=bool(strict_gain),
                baseline_map50_95=float(baseline_map),candidate_map50_95=float(candidate_map),
                map_tolerance=map_tolerance,macro_f1_tolerance=f1_tolerance,
                decision='candidate' if promote else 'keep_parent',
                rationale='Engineering guard on 115 real validation images; not proof of generalization.')


def parent_contract():
    return dict(parent_run=PARENT_RUN,parent_sha256=PARENT_SHA256,dataset_fingerprint=STANDARD_FINGERPRINT,
                initialization='warm start from best.pt epoch48; resume=False; optimizer reset',
                selection_split='real validation only',test_used_for_tuning=False)
