"""Controlled YOLO11n continuation, validated on real validation only."""
from pathlib import Path
import json
import zipfile
import hashlib
from collections import Counter

import yaml

from scripts.lotus_dataset import digest
from scripts.lotus_complete_dataset import STANDARD_FINGERPRINT

PARENT_RUN = 'yolo11n_lotus_appearance_v7_chroma_v2_rebalanced2048'
PARENT_SHA256 = '0b26503e2a420fb4db3a7c94ffe34feaae374ba29575c47fdbfa637058a8a79c'
REFINEMENT_VERSION = 6
MULTI_SCENE_PROFILES = ('multi_scene600','multi_cls_only','pair_margin_cls','pair_margin_control')


def refinement_profile(name='pair_margin_cls'):
    """Share parent/LR; geometry controls and composition ablations are separate."""
    common=dict(lr0=0.00005,lrf=0.1,warmup_epochs=1.0,freeze=0)
    if name in ('multi_cls_only','pair_margin_cls','pair_margin_control'):
        # Standard YOLO11n: modules 0..22 backbone/neck, module23 Detect.
        # Native Ultralytics also keeps frozen BatchNorm running stats fixed.
        result=dict(common,freeze=list(range(23))+['23.cv2'],
                    degrees=5.0,translate=0.02,scale=0.15,mosaic=0.0,close_mosaic=0)
        if name in ('pair_margin_cls','pair_margin_control'):
            result['warmup_bias_lr']=common['lr0']
        return result
    if name=='continue_control':
        return dict(common,degrees=15.0,translate=0.08,scale=0.5,mosaic=0.5,close_mosaic=10)
    if name in ('gentle_geometry','real_mix150','multi_scene600'):
        return dict(common,degrees=5.0,translate=0.02,scale=0.15,mosaic=0.0,close_mosaic=0)
    raise ValueError('Unknown refinement profile')


def audit_refinement_trainability(trainer, profile):
    """Fail before training if cls-only freezing did not survive trainer setup."""
    from ultralytics.utils.torch_utils import unwrap_model
    network=unwrap_model(trainer.model)
    trainable=[name for name,p in network.named_parameters() if p.requires_grad]
    if profile in ('multi_cls_only','pair_margin_cls','pair_margin_control'):
        if not trainable or any(not name.startswith('model.23.cv3.') for name in trainable):
            raise ValueError('Expected only YOLO11n Detect.cv3 classification parameters to be trainable')
        required=[f'model.{i}.' for i in range(23)]+['model.23.cv2.','.dfl']
        if any(name not in trainer.freeze_layer_names for name in required):
            raise ValueError('Native freeze configuration missing; frozen BatchNorm stats would not be protected')
    report=dict(profile=profile,trainable_parameter_names=trainable,
                trainable_parameters=sum(p.numel() for p in network.parameters() if p.requires_grad),
                total_parameters=sum(p.numel() for p in network.parameters()),
                freeze_layer_names=list(trainer.freeze_layer_names),
                frozen_batchnorm_policy='native BaseTrainer._model_train sets frozen BatchNorm2d to eval')
    (Path(trainer.save_dir)/'trainability.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def prepare_refinement_data(data_dir, view_dir, profile='pair_margin_cls', seed=42):
    """Select existing train images without copying pixels or changing the standard.

    real_mix150 changes only train composition relative to gentle_geometry.
    multi_scene600 retains all multi scenes and 50 real singles per class.
    Selection is deterministic, independent of predictions and validation labels.
    The returned contract hashes portable relative paths and source hashes.
    """
    from scripts.lotus_complete_dataset import load_standard_dataset
    refinement_profile(profile)  # Reject typos before creating files.
    data_dir, view_dir = Path(data_dir).resolve(), Path(view_dir).resolve()
    if view_dir == data_dir or data_dir in view_dir.parents:
        raise ValueError('Training view must be outside the frozen dataset')
    manifest, fingerprint, _ = load_standard_dataset(data_dir)
    if fingerprint != STANDARD_FINGERPRINT:
        raise ValueError('Training view requires the frozen standard fingerprint')
    rows = manifest['splits']['train']
    real = [r for r in rows if r['kind'] in ('real_single','real_multi')]
    synthetic = [r for r in rows if r['kind']=='synthetic_multi']
    if len(real)+len(synthetic)!=len(rows):
        raise ValueError('Unknown training sample kind')
    rank=lambda r: hashlib.sha256(f'{seed}:{r["id"]}'.encode()).hexdigest()
    if profile in MULTI_SCENE_PROFILES:
        # Parent already learned all real singles. Retain all real multi scenes
        # and 50 single-seed exemplars per class for this final adaptation.
        singles=[]
        for cid in range(len(manifest['names'])):
            pool=[r for r in real if r['kind']=='real_single' and r['classes']==[cid]]
            if len(pool)<50:raise ValueError(f'Need 50 real single train images of class {cid}')
            singles.extend(sorted(pool,key=rank)[:50])
        real=[r for r in real if r['kind']=='real_multi']+singles
    count = 150 if profile=='real_mix150' else len(synthetic)
    if profile in MULTI_SCENE_PROFILES:count=600
    if len(synthetic)<count:raise ValueError('Not enough synthetic train images')
    ranked = sorted(synthetic,key=rank)
    selected = sorted(real+ranked[:count],key=lambda r:r['image'])
    held_out = {r['image'] for split in ('val','test') for r in manifest['splits'][split]}
    paths = [r['image'] for r in selected]
    if len(set(paths))!=len(paths) or held_out.intersection(paths):
        raise ValueError('Duplicate or held-out image in training view')
    for row in selected:
        for field, prefix in (('image','images'),('label','labels')):
            rel=Path(row[field])
            path=(data_dir/rel).resolve()
            if rel.is_absolute() or '..' in rel.parts or rel.parts[:2]!=(prefix,'train') or data_dir not in path.parents:
                raise ValueError('Unsafe/non-train path in training view')
            if not path.is_file():raise FileNotFoundError(path)
    val_rows=[r for r in manifest['splits']['val'] if r['kind'] in ('real_single','real_multi')]
    if not real or not val_rows:raise ValueError('Real training/validation images missing')
    counts=dict(Counter(r['kind'] for r in selected))
    boxes={kind:dict(Counter(str(int(c)) for r in selected if r['kind']==kind for c in r['classes']))
           for kind in sorted(counts)}
    contract=dict(policy='existing_train_subset_v1',profile=profile,seed=seed,
                  dataset_fingerprint=fingerprint,train_images=len(selected),counts=counts,
                  bbox_counts_by_kind_and_class=boxes,val_real_images=len(val_rows),
                  samples=[dict(id=r['id'],image=r['image'],label=r['label'],
                                image_sha256=r['image_sha256'],label_sha256=r['label_sha256']) for r in selected],
                  synthetic_selection='sha256(seed:id) ascending; no validation mining',
                  test_used_for_tuning=False)
    if profile in MULTI_SCENE_PROFILES:
        contract['single_selection']='50 per class; sha256(seed:id); all real_multi retained'
    contract['training_view_fingerprint']=hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    view_dir.mkdir(parents=True,exist_ok=True)
    train_list=view_dir/'train.txt';val_list=view_dir/'val.txt'
    train_list.write_text(''.join(str(data_dir/r['image'])+'\n' for r in selected))
    val_list.write_text(''.join(str(data_dir/r['image'])+'\n' for r in val_rows))
    config=dict(path=str(data_dir),train=str(train_list),val=str(val_list),
                nc=len(manifest['names']),names=dict(enumerate(manifest['names'])))
    config_path=view_dir/'data.yaml'
    config_path.write_text(yaml.safe_dump(config,sort_keys=False))
    multi_rows=[r for r in val_rows if r['kind']=='real_multi']
    multi_list=view_dir/'val_real_multi.txt'
    multi_list.write_text(''.join(str(data_dir/r['image'])+'\n' for r in multi_rows))
    (view_dir/'data_val_real_multi.yaml').write_text(yaml.safe_dump(dict(config,val=str(multi_list)),sort_keys=False))
    (view_dir/'training_view.json').write_text(json.dumps(contract,indent=2,ensure_ascii=False)+'\n')
    return config_path,contract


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


def validation_selection(baseline_map, candidate_map, baseline_op, candidate_op, map_tolerance=0.005, f1_tolerance=0.005,
                         baseline_dense_map=None, candidate_dense_map=None, dense_tolerance=0.01,
                         baseline_multi_map=None, candidate_multi_map=None,
                         baseline_multi_op=None, candidate_multi_op=None, require_multi_gain=False):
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
    if (baseline_dense_map is None)!=(candidate_dense_map is None):
        raise ValueError('Both parent and candidate dense validation scores are required')
    if baseline_dense_map is not None:
        checks['dense_map_preserved']=candidate_dense_map>=baseline_dense_map-dense_tolerance
    strict_gain=(candidate_map>baseline_map+1e-6 or float(candidate_op['op_macro_f1'])>float(baseline_op['op_macro_f1'])+1e-6
                 or float(candidate_op['immature_to_mature_rate'])<float(baseline_op['immature_to_mature_rate'])-1e-9
                 or float(candidate_op['mature_to_immature_rate'])<float(baseline_op['mature_to_immature_rate'])-1e-9)
    if require_multi_gain:
        if any(x is None for x in (baseline_multi_map,candidate_multi_map,baseline_multi_op,candidate_multi_op)):
            raise ValueError('Video-oriented selection requires real multi validation for both models')
        for row in (baseline_multi_op,candidate_multi_op):
            if row['val_split']!='val_real_multi' or int(row['images'])<1:
                raise ValueError('Expected nonempty real multi validation subset')
        for key in ('images',)+keys:
            if int(baseline_multi_op[key])!=int(candidate_multi_op[key]):
                raise ValueError('Real multi validation ground truth differs')
        checks['real_multi_map_preserved']=candidate_multi_map>=baseline_multi_map-map_tolerance
        checks['real_multi_f1_preserved']=float(candidate_multi_op['op_macro_f1'])>=float(baseline_multi_op['op_macro_f1'])-f1_tolerance
        for key in ('immature_to_mature_rate','mature_to_immature_rate'):
            checks['real_multi_'+key+'_not_worse']=float(candidate_multi_op[key])<=float(baseline_multi_op[key])+1e-9
        checks['real_multi_gain']=(candidate_multi_map>baseline_multi_map+1e-6 or
            float(candidate_multi_op['op_macro_f1'])>float(baseline_multi_op['op_macro_f1'])+1e-6 or
            any(float(candidate_multi_op[k])<float(baseline_multi_op[k])-1e-9 for k in ('immature_to_mature_rate','mature_to_immature_rate')))
        strict_gain=bool(strict_gain or checks['real_multi_gain'])
    promote=all(checks.values()) and strict_gain
    return dict(promote_candidate=promote,checks=checks,strict_gain=bool(strict_gain),
                baseline_map50_95=float(baseline_map),candidate_map50_95=float(candidate_map),
                map_tolerance=map_tolerance,macro_f1_tolerance=f1_tolerance,
                baseline_dense_map50_95=baseline_dense_map,candidate_dense_map50_95=candidate_dense_map,
                dense_map_tolerance=dense_tolerance,
                require_real_multi_gain=require_multi_gain,
                baseline_real_multi_map50_95=baseline_multi_map,candidate_real_multi_map50_95=candidate_multi_map,
                decision='candidate' if promote else 'keep_parent',
                rationale='Engineering guard on 115 real validation images; not proof of generalization.')


def parent_contract():
    return dict(parent_run=PARENT_RUN,parent_sha256=PARENT_SHA256,dataset_fingerprint=STANDARD_FINGERPRINT,
                initialization='warm start from best.pt epoch48; resume=False; optimizer reset',
                selection_split='real validation only',test_used_for_tuning=False)


def prepare_test_evaluation(run_dir, decision=None, expected_fingerprint=STANDARD_FINGERPRINT):
    """Permit requested diagnostic testing without promoting a rejected candidate.

    Persisted validation decisions take precedence over globals left in a kernel.
    A missing/stale decision means diagnostic-only evaluation, never promotion.
    """
    run_dir=Path(run_dir)
    weights=run_dir/'weights/best.pt'
    if not weights.is_file():raise FileNotFoundError(f'Candidate checkpoint missing: {weights}')
    contract=json.loads((run_dir/'experiment.json').read_text())
    if not contract.get('completed'):raise ValueError('Training contract is not completed')
    if contract.get('dataset_fingerprint')!=expected_fingerprint:raise ValueError('Checkpoint dataset fingerprint differs from current standard')
    selection_file=run_dir/'validation_selection.json'
    source='memory'
    issue=None
    if selection_file.is_file():
        try:decision=json.loads(selection_file.read_text());source='validation_selection.json'
        except (ValueError,OSError) as exc:
            decision=None;source='unavailable';issue=f'Could not read saved selection: {exc}'
    if not isinstance(decision,dict):
        decision=None;source='unavailable'
    weights_sha=digest(weights)
    applicable=decision is not None
    if applicable:
        if decision.get('dataset_fingerprint')!=expected_fingerprint:
            applicable=False;issue='Selection belongs to another/unspecified dataset'
        elif decision.get('candidate_sha256'):
            if decision['candidate_sha256']!=weights_sha:
                applicable=False;issue='Selection belongs to a different checkpoint'
        elif Path(decision.get('candidate_weights','')).parent.parent.name!=run_dir.name:
            applicable=False;issue='Selection belongs to another/unspecified run'
    promoted=bool(applicable and decision.get('promote_candidate') is True)
    context=dict(evaluation_role='selected_candidate' if promoted else 'diagnostic_candidate_not_promoted',
                 recommended_model='candidate' if promoted else 'keep_parent',
                 validation_decision_source=source,validation_decision_applicable=applicable,
                 selection_issue=issue,validation_checks=decision.get('checks',{}) if applicable else {},
                 promote_candidate=promoted,weights=str(weights),weights_sha256=weights_sha,
                 dataset_fingerprint=expected_fingerprint,manual_test_requested=True,
                 test_results_must_not_change_validation_selection=True)
    (run_dir/'test_evaluation_context.json').write_text(json.dumps(context,indent=2,ensure_ascii=False)+'\n')
    return context
