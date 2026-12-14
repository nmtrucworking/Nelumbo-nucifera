"""Build a draft validation-only annotation revision, with no copied images."""
from pathlib import Path
import copy,csv,hashlib,json,os
from collections import Counter
from scripts.lotus_complete_dataset import load_standard_dataset
from scripts.lotus_test_subsets import box_iou_xyxy,match_predictions_greedy,summarize_image_diagnostics
from scripts.lotus_yolo11_refinement import resolve_parent_checkpoint


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(root):
 root=Path(root);folder=root/'reports/manual_review';data=root/'yolo_dataset_rebalanced2048_colorpreserve'
 original,fp,_=load_standard_dataset(data)
 review=json.loads((folder/'review_manifest.json').read_text());first=json.loads((folder/'corrections/corrections.json').read_text());second=json.loads((folder/'corrections/followup_plan.json').read_text())
 assert fp==review['dataset_fingerprint']==first['dataset_fingerprint']==second['dataset_fingerprint']
 assert digest(folder/'lotus_review_decisions.json')==first['review_sha256']
 assert digest(folder/'lotus_review_followup.json')==second['source_sha256']
 assert digest(resolve_parent_checkpoint(root))==review['checkpoint_sha256']['parent']
 assert digest(root/'runs/detect/yolo11_refinement/yolo11n_ft_pair_margin_cls_ep48_e50/weights/best.pt')==review['checkpoint_sha256']['candidate']
 images={r['id']:r for r in original['splits']['val']};changes={(c['image_id'],c['gt_index']):c['new_label'] for c in first['changes']}
 additions=[];ignored=[];noops=[]
 for item in second['items']:
  image=images[item['image_id']];gi=item['gt_index']
  if item['delete_requested']:
   if gi is None:
    iou,match=max((box_iou_xyxy(item['suggested_bbox'],g[1:5]),i) for i,g in enumerate(image['boxes']))
    if iou>=.8:gi=match
   if gi is not None:changes[(image['id'],gi)]='remove'
   ignored.append(dict(image_id=image['id'],bbox=item['suggested_bbox'],source_id=item['id'],reason='reviewer requested removal; ignore for diagnostic, not proof of background'))
   continue
  label=item['instruction'].get('proposed_label')
  assert label in ('0','1','2')
  box=item['manual_bbox'] or item['suggested_bbox']
  assert len(box)==4 and 0<=box[0]<box[2]<=image['width'] and 0<=box[1]<box[3]<=image['height']
  additions.append(dict(image_id=image['id'],label=int(label),bbox=box,geometry_source='manual' if item['manual_bbox'] else 'model_proposal_unverified',source_id=item['id']))
 rows=[];stats=Counter()
 for src in original['splits']['val']:
  if not src['kind'].startswith('real_'):continue
  row=copy.deepcopy(src);new=[]
  for gi,g in enumerate(src['boxes']):
   value=changes.get((src['id'],gi),int(g[0]))
   if value=='remove':stats['removed_existing_boxes']+=1;continue
   if value!=int(g[0]):stats['relabeled_boxes']+=1
   new.append([int(value),*g[1:5]])
  for a in additions:
   if a['image_id']==src['id']:new.append([a['label'],*a['bbox']]);stats['added_boxes']+=1
  row['boxes']=new;row['classes']=[int(g[0]) for g in new];rows.append(row)
 out=folder/'review_v1_draft';out.mkdir(exist_ok=True)
 for row in rows:
  src=data/row['image'];target=out/row['image'];target.parent.mkdir(parents=True,exist_ok=True)
  if not target.is_symlink():
   if target.exists():raise FileExistsError(target)
   target.symlink_to(os.path.relpath(src,target.parent))
  assert target.resolve()==src.resolve()
  lines=[]
  for cid,x1,y1,x2,y2 in row['boxes']:
   lines.append(f'{cid} {(x1+x2)/2/row["width"]:.10f} {(y1+y2)/2/row["height"]:.10f} {(x2-x1)/row["width"]:.10f} {(y2-y1)/row["height"]:.10f}')
  label=out/row['label'];label.parent.mkdir(parents=True,exist_ok=True);label.write_text('\n'.join(lines)+'\n');row['label_sha256']=digest(label)
 revision=dict(policy='manual_review_validation_draft_v1',source_dataset_fingerprint=fp,status='draft_two_model_proposed_boxes_unverified',
               assumptions=['delete applies to region/bbox, never entire image','two overripe boxes use model proposals provisionally'],
               ignore_policy='diagnostic only; predictions matched to retained GT have precedence; unmatched predictions overlapping removed region IoU>=.5 ignored',
               changes=[dict(image_id=i,gt_index=g,value=v) for (i,g),v in sorted(changes.items())],additions=additions,ignore_regions=ignored,
               stats=dict(stats),splits={'val':rows},test_used=False,train_modified=False)
 revision['revision_fingerprint']=hashlib.sha256(json.dumps(revision,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 (out/'complete_manifest.json').write_text(json.dumps(revision,ensure_ascii=False,indent=2)+'\n')
 print('REVISION',dict(stats),'real images',len(rows),'boxes',sum(len(x['boxes']) for x in rows),'ignore regions',len(ignored),flush=True)
 # Reuse exact stored predictions; no threshold optimization or model training.
 cached={r['id']:r for r in review['images']};run=root/'runs/detect/yolo11_refinement/yolo11n_ft_pair_margin_cls_ep48_e50';results=[]
 for model,file in [('parent','parent_validation_operating_point_per_image.csv'),('candidate','validation_operating_point_per_image.csv')]:
  old={Path(r['image']).stem:r for r in csv.DictReader((run/file).open()) if r['val_split']=='val'}
  assert set(old)=={r['id'] for r in rows}
  for mode in ('strict_no_ignore','review_ignore_regions'):
   per=[]
   for row in rows:
    if row['id'] not in cached:
     assert not any(i==row['id'] for i,_ in changes) and not any(a['image_id']==row['id'] for a in additions)
     per.append(dict(image_id=row['id'],kind=row['kind'],**{k:int(v) for k,v in old[row['id']].items() if k not in ('image','val_split')}));continue
    predictions=cached[row['id']]['predictions'][model];raw=len(predictions)
    if mode=='review_ignore_regions':
     _,used,_=match_predictions_greedy(predictions,row['boxes'],.5)
     regions=[x['bbox'] for x in ignored if x['image_id']==row['id']]
     predictions=[p for i,p in enumerate(predictions) if i in used or not any(box_iou_xyxy(p[1:5],box)>=.5 for box in regions)]
    per.append(dict(image_id=row['id'],kind=row['kind'],ignored_predictions=raw-len(predictions),**summarize_image_diagnostics(predictions,row['boxes'])))
   for split in ('val','val_real_multi'):
    selected=[r for r in per if split=='val' or r['kind']=='real_multi'];s=Counter()
    for r in selected:s.update({k:v for k,v in r.items() if isinstance(v,(int,float))})
    f1=[]
    for name in ('immature','mature','overripe'):
     f1.append(2*s['correct_'+name]/(s[name+'_gt_objects']+s['predicted_'+name]))
    results.append(dict(model=model,protocol=mode,split=split,images=len(selected),gt_objects=s['ground_truth_objects'],op_macro_f1=sum(f1)/3,
       immature_to_mature=s['immature_to_mature'],immature_gt=s['immature_gt_objects'],mature_to_immature=s['mature_to_immature'],mature_gt=s['mature_gt_objects'],
       unmatched_predictions=s['unmatched_predictions'],ignored_predictions=s['ignored_predictions']))
 with (out/'diagnostic_comparison.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
 (out/'diagnostic_comparison.json').write_text(json.dumps(results,indent=2)+'\n')
 # All source images/labels must remain frozen.
 _,after,_=load_standard_dataset(data);assert fp==after
 print(json.dumps(results,indent=2),flush=True)
 return revision


if __name__=='__main__':build(Path(__file__).resolve().parents[1])
