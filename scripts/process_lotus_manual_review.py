"""Validate reviewed decisions and stage an annotation overlay; sources stay frozen."""
from pathlib import Path
import json,hashlib,shutil,collections,sys
from scripts.lotus_test_subsets import box_iou_xyxy
root=Path(__file__).resolve().parents[1];folder=root/'reports/manual_review';source=Path(sys.argv[1]).resolve()
d=json.loads(source.read_text());m=json.loads((folder/'review_manifest.json').read_text());cards={c['id']:c for c in m['cards']};ims={i['id']:i for i in m['images']};sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert d['schema']==m['schema'] and d['dataset_fingerprint']==m['dataset_fingerprint'] and d['checkpoint_sha256']==m['checkpoint_sha256']
assert set(d['decisions'])==set(cards)
for im in ims.values():
 for path,field in [('path','image_sha256'),('label_path','label_sha256')]:assert sha(root/'yolo_dataset_rebalanced2048_colorpreserve'/im[path])==im[field]
(folder/'lotus_review_decisions.json').write_bytes(source.read_bytes())
proposals=collections.defaultdict(list);pending=[];noops=[]
for ident,a in d['decisions'].items():
 c=cards[ident];im=ims[c['image_id']];gi=c['gt_index'];verdict=a.get('verdict');label=a.get('proposed_label')
 assert verdict in ('keep','change_label','not_seed','uncertain','missing_seed','duplicate')
 if label not in (None,''):assert label in ('0','1','2')
 if verdict=='uncertain' or verdict=='change_label' and label in (None,''):
  pending.append(dict(reason='uncertain_or_unspecified_label',ids=[ident],decision=a));continue
 if gi is None:
  if verdict=='not_seed':noops.append(dict(id=ident,reason='confirmed_background_no_annotation_to_remove'));continue
  overlap,gi=max((box_iou_xyxy(c['bbox'],g[1:5]),i) for i,g in enumerate(im['gt']))
  if overlap<.8:
   pending.append(dict(reason='possible_missing_seed_needs_manual_bbox',ids=[ident],suggested_label=label,proposal_bbox=c['bbox']));continue
 if verdict=='not_seed':value='remove'
 elif label not in (None,''):value=int(label)
 elif verdict=='keep':value=int(im['gt'][gi][0])
 else:
  pending.append(dict(reason='requires_geometry_decision',ids=[ident]));continue
 proposals[(c['image_id'],gi)].append(dict(id=ident,value=value))
changes=[]
for (im_id,gi),pp in proposals.items():
 values={p['value'] for p in pp};im=ims[im_id];old=int(im['gt'][gi][0])
 if len(values)>1:
  pending.append(dict(reason='conflicting_labels_same_existing_box',image_id=im_id,gt_index=gi,ids=[p['id'] for p in pp],proposals=pp));continue
 value=next(iter(values))
 if value==old:noops.append(dict(ids=[p['id'] for p in pp],reason='label_unchanged'));continue
 changes.append(dict(image_id=im_id,gt_index=gi,old_label=old,new_label=value,review_ids=[p['id'] for p in pp]))
overlay=folder/'corrections';overlay.mkdir(exist_ok=True)
for im_id in {c['image_id'] for c in changes}:
 im=ims[im_id];path=root/'yolo_dataset_rebalanced2048_colorpreserve'/im['label_path'];lines=path.read_text().splitlines();patch={c['gt_index']:c for c in changes if c['image_id']==im_id};updated=[]
 assert len(lines)==len(im['gt'])
 for gi,line in enumerate(lines):
  if gi not in patch:updated.append(line);continue
  new=patch[gi]['new_label']
  if new=='remove':continue
  fields=line.split();assert int(fields[0])==patch[gi]['old_label'];fields[0]=str(new);updated.append(' '.join(fields))
 target=overlay/im['label_path'];target.parent.mkdir(parents=True,exist_ok=True);target.write_text('\n'.join(updated)+'\n')
plan=dict(schema='lotus_review_overlay_v1',status='partial_pending_geometry_and_conflicts',dataset_fingerprint=m['dataset_fingerprint'],review_sha256=sha(source),source_dataset_unchanged=True,train_images_added=0,changes=changes,pending=pending,noops=noops)
(overlay/'corrections.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
print('VERDICTS',dict(collections.Counter(a['verdict'] for a in d['decisions'].values())))
print('LABEL_CHANGES',sum(c['new_label']!='remove' for c in changes),'REMOVE',sum(c['new_label']=='remove' for c in changes),'FILES',len({c['image_id'] for c in changes}),'PENDING',len(pending))
print('PENDING_REASONS',dict(collections.Counter(x['reason'] for x in pending)))
