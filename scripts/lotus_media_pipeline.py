"""Auditable media inference: inventory, fixed sampling, tracking and temporal votes."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from datetime import datetime

import cv2
from PIL import Image,ImageOps
import yaml
import ultralytics

from scripts.lotus_models import load_registered
from scripts.lotus_yolo11_refinement import resolve_parent_checkpoint
from scripts.lotus_video import VideoRunConfig,run_video_pipeline,preprocess_frame_bgr,_extract_detections,draw_frame_annotations,resolve_device,get_video_info

IMAGE_EXT={'.jpg','.jpeg','.png','.webp'}
VIDEO_EXT={'.mp4','.mov','.avi','.mkv'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def inventory(root):
    root=Path(root);data=root/'dataset';m=json.loads((root/'yolo_dataset_rebalanced2048_colorpreserve/complete_manifest.json').read_text())
    sources={r['source']:split for split,rows in m['base_records'].items() for r in rows}
    known={r[k] for rows in m['base_records'].values() for r in rows for k in ('sha256','pixel_sha256')}
    known.update(r['image_sha256'] for rows in m['splits'].values() for r in rows)
    history_hash=set();history_name=set()
    for p in (root/'runs').rglob('*.csv'):
        if p.name not in ('input_images.csv','per_image.csv','image_summary.csv','detections.csv','prediction_summary.csv','summary.csv'):continue
        for row in csv.DictReader(p.open()):
            for value in row.values():
                if value and Path(value).suffix.lower() in IMAGE_EXT:history_name.add(Path(value).name)
            for key in ('sha256','image_sha256','pixel_sha256'):
                if row.get(key):history_hash.add(row[key])
    for base in ('runs','reports'):
        for p in (root/base).rglob('*.json'):
            if p.name not in ('metadata.json','video_protocol.json','protocol.json') or p.stat().st_size>3_000_000:continue
            try:d=json.loads(p.read_text())
            except (ValueError,OSError):continue
            if not isinstance(d,dict):continue
            for item in d.get('inputs',[]):
                if isinstance(item,dict):
                    if item.get('sha256'):history_hash.add(item['sha256'])
                    if item.get('path'):history_name.add(Path(item['path']).name)
            v=d.get('video_sha256')
            if isinstance(v,str):history_hash.add(v)
            elif isinstance(v,dict):history_hash.update(v.values());history_name.update(v)
            for key in ('video','video_path'):
                if isinstance(d.get(key),str):history_name.add(Path(d[key]).name)
    rows=[]
    for p in sorted(data.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXT|VIDEO_EXT:continue
        h=sha(p);kind='image' if p.suffix.lower() in IMAGE_EXT else 'video';pixel=None
        if kind=='image' and p.relative_to(data).as_posix() not in sources and h not in known:
            with Image.open(p) as im:
                rgb=ImageOps.exif_transpose(im).convert('RGB');pixel=hashlib.sha256(f'{rgb.width}x{rgb.height}:RGB:'.encode()+rgb.tobytes()).hexdigest()
        split=sources.get(p.relative_to(data).as_posix())
        related=p.stem in {Path(n).stem for n in history_name if Path(n).suffix.lower() in VIDEO_EXT}
        status='known_dataset_source' if split is not None or h in known or pixel in known else 'previous_run_hash' if h in history_hash else 'previous_run_filename' if p.name in history_name else 'possible_related_video_capture' if related else 'no_logged_use_found'
        rows.append(dict(path=p.relative_to(root).as_posix(),kind=kind,sha256=h,status=status,standard_split=split,
                         novelty_claim='No proof of unseen capture; near-duplicates and external history unverified' if status=='no_logged_use_found' else 'Already exposed or historical use recorded'))
    return rows


def run(root,inputs,output,sample_fps=5.0,imgsz=2048,device='auto',max_frames=None,duration=None,*,
        vote_window_seconds=3.0,min_vote_share=.65,min_track_seconds=.4,min_track_frames=3,track_buffer_seconds=1.0):
    root=Path(root);output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):raise FileExistsError('Choose an empty output directory')
    output.mkdir(parents=True,exist_ok=True)
    if not math.isfinite(sample_fps) or sample_fps<=0:raise ValueError('sample_fps must be positive')
    if any(not math.isfinite(v) or v<=0 for v in (vote_window_seconds,track_buffer_seconds)):raise ValueError('Time windows must be positive')
    drive=Path('/content/drive/MyDrive/lotus_exports')
    weights=resolve_parent_checkpoint(root,drive_export_dir=drive if drive.is_dir() else None);model=None;device=resolve_device(device)
    inputs=[Path(p).resolve() for p in inputs]
    if not inputs or any(not p.is_file() for p in inputs):raise FileNotFoundError('Missing media inputs')
    protocol=dict(completed=False,phase='pipeline_development_not_blind_evaluation',model='YOLO11n parent epoch48',weights=str(weights),weights_sha256=sha(weights),
                  target_sample_fps=sample_fps,imgsz=imgsz,conf=.25,nms_iou=.7,color_balance='none',
                  max_source_duration_seconds=duration,max_sampled_frames=max_frames,
                  temporal=dict(min_observations=min_track_frames,min_duration_seconds=min_track_seconds,vote_window_seconds=vote_window_seconds,min_vote_share=min_vote_share,track_buffer_seconds=track_buffer_seconds),
                  metric_limit='No GT metrics: counts/stability/speed are not accuracy; temporal votes cannot repair persistent wrong labels.',
                  inputs=[dict(path=str(p),sha256=sha(p)) for p in inputs])
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    summary=[]
    for index,p in enumerate(inputs):
        out=output/f'{index:03d}_{p.stem}';out.mkdir()
        if p.suffix.lower() in VIDEO_EXT:
            info=get_video_info(p)
            if info['fps']<=0:raise ValueError('Video FPS is unavailable; supply a video with known timing')
            stride=max(1,round(info['fps']/sample_fps));actual=info['fps']/stride
            tracker=yaml.safe_load((Path(ultralytics.__file__).parent/'cfg/trackers/bytetrack.yaml').read_text())
            tracker['track_buffer']=max(1,round(actual*track_buffer_seconds));tracker_path=out/'tracker.yaml';tracker_path.write_text(yaml.safe_dump(tracker))
            cfg=VideoRunConfig(input_size=imgsz,device=device,conf=.25,iou=.7,sample_fps=sample_fps,
                min_track_frames=min_track_frames,min_track_seconds=min_track_seconds,vote_window=max(min_track_frames,round(vote_window_seconds*actual)),min_vote_share=min_vote_share,
                tracker=str(tracker_path),max_frames=max_frames,max_duration_seconds=duration,model_label='YOLO11n parent',color_balance='none',draw_trails=False,compact_labels=True)
            result=run_video_pipeline(weights,p,out,cfg)
            summary.append(dict(input=str(p),kind='video',frames=result['meta']['frames_processed'],
                                sampling_fps=actual,processing_fps=result['meta']['effective_fps'],**result['confirmed_counts']))
        elif p.suffix.lower() in IMAGE_EXT:
            if model is None:model=load_registered('YOLO11n',weights)
            with Image.open(p) as im:rgb=ImageOps.exif_transpose(im).convert('RGB')
            import numpy as np
            image=cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2BGR)
            canvas,plan=preprocess_frame_bgr(image,input_size=imgsz,color_balance='none')
            result=model.predict(source=canvas,imgsz=imgsz,conf=.25,iou=.7,device=device,max_det=1000,rect=False,augment=False,verbose=False)[0]
            dets=_extract_detections(result,plan,image.shape[1],image.shape[0],model.names)
            counts={name:sum(d['raw_class']==name for d in dets) for name in model.names.values()}
            annotated=draw_frame_annotations(image,dets,None,VideoRunConfig(input_size=imgsz,mode='predict'),counts,counts,0)
            if not cv2.imwrite(str(out/'prediction.jpg'),annotated):raise OSError('Image output write failed')
            (out/'detections.json').write_text(json.dumps(dets,indent=2)+'\n')
            summary.append(dict(input=str(p),kind='image',frames=1,sampling_fps=None,processing_fps=None,**counts))
        else:raise ValueError('Unsupported media extension')
    with (output/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    protocol['completed']=True
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    return summary


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--inventory',action='store_true');parser.add_argument('--inputs',nargs='*',type=Path)
    parser.add_argument('--sample-fps',type=float,default=5);parser.add_argument('--imgsz',type=int,default=2048);parser.add_argument('--device',default='auto')
    parser.add_argument('--max-frames',type=int);parser.add_argument('--duration',type=float);parser.add_argument('--output',type=Path)
    parser.add_argument('--vote-window-seconds',type=float,default=3);parser.add_argument('--min-vote-share',type=float,default=.65)
    parser.add_argument('--min-track-seconds',type=float,default=.4);parser.add_argument('--min-track-frames',type=int,default=3)
    parser.add_argument('--track-buffer-seconds',type=float,default=1)
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    if args.inventory:
        rows=inventory(root);out=args.output or root/'reports/pipeline_media_inventory.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(rows,indent=2)+'\n')
        from collections import Counter
        print(dict(Counter((r['kind'],r['status']) for r in rows)));print(out)
    else:
        out=args.output or root/'runs/pipeline'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        print(run(root,args.inputs or [],out,args.sample_fps,args.imgsz,args.device,args.max_frames,args.duration,
                  vote_window_seconds=args.vote_window_seconds,min_vote_share=args.min_vote_share,
                  min_track_seconds=args.min_track_seconds,min_track_frames=args.min_track_frames,track_buffer_seconds=args.track_buffer_seconds))


if __name__=='__main__':main()
