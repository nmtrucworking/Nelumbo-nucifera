"""Create a local review queue from validation only; never modify source labels."""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from scripts.lotus_complete_dataset import load_standard_dataset
from scripts.lotus_models import load_registered
from scripts.lotus_yolo11_refinement import resolve_parent_checkpoint
from scripts.lotus_test_subsets import match_predictions_greedy, box_iou_xyxy


def encoded(im, size):
    im=im.copy();im.thumbnail(size)
    buffer=io.BytesIO();im.save(buffer,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()


def prepare(root):
    root=Path(root).resolve();data=root/'yolo_dataset_rebalanced2048_colorpreserve'
    manifest,fp,_=load_standard_dataset(data)
    run=root/'runs/detect/yolo11_refinement/yolo11n_ft_pair_margin_cls_ep48_e50'
    selected=set()
    for name in ('validation_operating_point_per_image.csv','parent_validation_operating_point_per_image.csv'):
        for row in csv.DictReader((run/name).open()):
            if row['val_split']=='val' and any(int(row[k]) for k in ('wrong_label','missed_objects','unmatched_predictions')):
                selected.add(Path(row['image']).stem)
    rows=[r for r in manifest['splits']['val'] if r['kind']=='real_multi' or r['id'] in selected]
    models=dict(parent=load_registered('YOLO11n',resolve_parent_checkpoint(root)),
                candidate=load_registered('YOLO11n',run/'weights/best.pt'))
    images=[];cards=[];control={0:0,1:0,2:0}
    for ri,row in enumerate(rows,1):
        image=Image.open(data/row['image']).convert('RGB');truth=row['boxes'];preds={};matches={};extras=[]
        for label,model in models.items():
            result=model.predict(source=str(data/row['image']),imgsz=2048,device='cpu',conf=.25,iou=.7,max_det=1000,agnostic_nms=False,augment=False,verbose=False)[0]
            b=result.boxes
            pred=[[int(c),*xy,float(s)] for xy,c,s in zip(b.xyxy.tolist(),b.cls.tolist(),b.conf.tolist())] if b is not None else []
            pairs,used,_=match_predictions_greedy(pred,truth,.5)
            preds[label]=pred;matches[label]={gi:dict(prediction=pred[pi],iou=float(iou)) for iou,pi,gi in pairs}
            extras.extend((label,pi,p) for pi,p in enumerate(pred) if pi not in used)
        annotated=image.copy();draw=ImageDraw.Draw(annotated)
        for gi,gt in enumerate(truth):
            draw.rectangle(gt[1:5],outline='#00bfff',width=5);draw.text((gt[1]+3,gt[2]+3),str(gi+1),font=ImageFont.load_default(size=32),fill='white',stroke_width=2,stroke_fill='black')
        images.append(dict(id=row['id'],source=row.get('source'),path=row['image'],label_path=row['label'],
                           image_sha256=row['image_sha256'],label_sha256=row['label_sha256'],kind=row['kind'],
                           width=image.width,height=image.height,gt=truth,predictions=preds,
                           preview=encoded(annotated,(1150,1150))))
        def crop(box):
            x1,y1,x2,y2=box;pad=max(x2-x1,y2-y1)*.12
            return encoded(image.crop((max(0,int(x1-pad)),max(0,int(y1-pad)),min(image.width,int(x2+pad)),min(image.height,int(y2+pad)))),(400,400))
        for gi,gt in enumerate(truth):
            wrong=any(gi not in matches[k] or int(matches[k][gi]['prediction'][0])!=int(gt[0]) for k in models)
            if not wrong and control[int(gt[0])]>=2:continue
            if not wrong:control[int(gt[0])]+=1
            cards.append(dict(id=row['id']+':gt:'+str(gi),image_id=row['id'],gt_index=gi,
                              type='gt_issue' if wrong else 'control',current_label=int(gt[0]),bbox=gt[1:5],
                              crop=crop(gt[1:5]),models={k:matches[k].get(gi) for k in models}))
        for label,pi,pred in extras:
            existing=next((c for c in cards if c['image_id']==row['id'] and
                c['type']=='unmatched_prediction' and label not in c['models'] and
                box_iou_xyxy(c['bbox'],pred[1:5])>=.8),None)
            if existing is not None:
                existing['models'][label]=dict(prediction=pred,iou=None)
                continue
            cards.append(dict(id=row['id']+':fp:'+label+':'+str(pi),image_id=row['id'],gt_index=None,
                              type='unmatched_prediction',current_label=None,bbox=pred[1:5],crop=crop(pred[1:5]),
                              models={label:dict(prediction=pred,iou=None)}))
        print(f'Review preparation {ri}/{len(rows)}: {row["id"]}',flush=True)
    payload=dict(schema='lotus_manual_review_v1',dataset_fingerprint=fp,split='val_real_only',
                 checkpoint_sha256={k:hashlib.sha256(Path(model.ckpt_path).read_bytes()).hexdigest() for k,model in models.items()},
                 protocol=dict(conf=.25,nms_iou=.7,matching_iou=.5,imgsz=2048,device='cpu'),
                 images=images,cards=cards)
    out=root/'reports/manual_review';out.mkdir(parents=True,exist_ok=True)
    template=(root/'scripts/lotus_manual_review.html').read_text()
    serialized=json.dumps(payload,ensure_ascii=False).replace('</','<\\/')
    (out/'lotus_review.html').write_text(template.replace('__PAYLOAD__',serialized))
    portable=json.loads(json.dumps(payload))
    for r in portable['images']:r.pop('preview')
    for r in portable['cards']:r.pop('crop')
    (out/'review_manifest.json').write_text(json.dumps(portable,ensure_ascii=False,indent=2)+'\n')
    print('READY',len(images),'images',len(cards),'review cards',out/'lotus_review.html',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    prepare(Path(__file__).resolve().parents[1])
