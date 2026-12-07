"""Object-safe square cropping for train; label-independent letterbox for held-out images."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

try:
    from .lotus_dataset import EXTENSIONS, digest, make_manifest, prepare_dataset, signature, summary, audit_dataset, dataset_config
except ImportError:
    from lotus_dataset import EXTENSIONS, digest, make_manifest, prepare_dataset, signature, summary, audit_dataset, dataset_config

POLICY = 'safe_square_train_crop_else_letterbox_v1'


def plan_transform(width, height, boxes, size=2048, crop_allowed=True, margin_fraction=0.02):
    """Use a largest inscribed square, positioned to contain every box and context margin."""
    if size < 32 or size % 32:
        raise ValueError('size must be a positive multiple of 32 (at least 32)')
    if not 0 <= margin_fraction < 0.5:
        raise ValueError('margin_fraction must be in [0, 0.5)')
    mode, reason, crop = 'letterbox', 'held_out_or_unlabeled', [0, 0, width, height]
    if crop_allowed and boxes:
        side = min(width, height)
        margin = math.ceil(side * margin_fraction)
        left = max(0, math.floor(min(b[1] for b in boxes))-margin)
        top = max(0, math.floor(min(b[2] for b in boxes))-margin)
        right = min(width, math.ceil(max(b[3] for b in boxes))+margin)
        bottom = min(height, math.ceil(max(b[4] for b in boxes))+margin)
        # Feasible integer intervals for a square containing the full protected object region.
        low_x, high_x = max(0, right-side), min(left, width-side)
        low_y, high_y = max(0, bottom-side), min(top, height-side)
        if low_x <= high_x and low_y <= high_y:
            x = min(max(round((width-side)/2), low_x), high_x)
            y = min(max(round((height-side)/2), low_y), high_y)
            crop = [x, y, x+side, y+side]
            mode, reason = 'crop', 'all_boxes_and_margin_preserved'
        else:
            reason = 'square_would_cut_object_or_margin'
    cw, ch = crop[2]-crop[0], crop[3]-crop[1]
    scale = min(size/cw, size/ch)
    rw, rh = max(1, round(cw*scale)), max(1, round(ch*scale))
    pad_x, pad_y = (size-rw)//2, (size-rh)//2
    return dict(mode=mode, reason=reason, input_size=[width,height], output_size=[size,size], crop=crop,
                resized_size=[rw,rh], scale_x=rw/cw, scale_y=rh/ch, pad_left=pad_x, pad_top=pad_y,
                margin_fraction=margin_fraction)


def transform_boxes(boxes, plan):
    out = []
    x0,y0,_,_ = plan['crop']
    sx,sy = plan['scale_x'],plan['scale_y']
    px,py = plan['pad_left'],plan['pad_top']
    for cid,x1,y1,x2,y2 in boxes:
        if not (plan['crop'][0] <= x1 < x2 <= plan['crop'][2] and
                plan['crop'][1] <= y1 < y2 <= plan['crop'][3]):
            raise ValueError('Crop would truncate an object; refuse to clip/drop its bbox')
        out.append([int(cid),(x1-x0)*sx+px,(y1-y0)*sy+py,(x2-x0)*sx+px,(y2-y0)*sy+py])
    return out


def render_image(rgb, plan):
    image = rgb.crop(tuple(plan['crop']))
    if image.size != tuple(plan['resized_size']):
        image = image.resize(tuple(plan['resized_size']), Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', tuple(plan['output_size']), (114,114,114))
    canvas.paste(image, (plan['pad_left'], plan['pad_top']))
    return canvas


def source_inventory(source):
    records = []
    for path in sorted(source.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        annotation = path.with_suffix('.json')
        records.append(dict(source=path.relative_to(source).as_posix(), sha256=digest(path),
                            annotation_sha256=digest(annotation) if annotation.exists() else None))
    return records


def audit_preprocessed(root):
    root = Path(root)
    manifest = json.loads((root/'preprocessing_manifest.json').read_text())
    if manifest['policy'] != POLICY:
        raise ValueError('Unexpected preprocessing policy')
    expected = set()
    for record in manifest['images']:
        path = root/record['source']
        expected.add(path)
        if digest(path) != record['output_sha256']:
            raise ValueError(f'Processed image changed: {path}')
        with Image.open(path) as image:
            if image.size != (manifest['size'],manifest['size']) or image.getexif().get(274,1) != 1:
                raise ValueError(f'Incorrect processed dimensions/orientation: {path}')
        if record['annotation_sha256']:
            annotation = path.with_suffix('.json')
            expected.add(annotation)
            data = json.loads(annotation.read_text())
            if digest(annotation) != record['output_annotation_sha256'] or data['sha256'] != record['output_sha256']:
                raise ValueError(f'Processed annotation changed: {annotation}')
            if len(data['boxes']) != record['objects'] or [b[0] for b in data['boxes']] != record['classes']:
                raise ValueError('Object count/class changed during preprocessing')
            size = manifest['size']
            for _,x1,y1,x2,y2 in data['boxes']:
                if not (0 <= x1 < x2 <= size and 0 <= y1 < y2 <= size):
                    raise ValueError('Processed bbox outside image')
    actual = {p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS|{'.json'}
              and p.name != 'preprocessing_manifest.json'}
    if actual != expected:
        raise ValueError('Unmanifested/missing processed files')
    return manifest


def preprocess_dataset(source, output, size=2048, seed=42, groups=None, margin_fraction=0.02):
    source,output = Path(source).resolve(),Path(output).resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError('Processed output must be outside the source dataset')
    groups_sha256 = digest(groups) if groups is not None else None
    if output.exists():
        existing = audit_preprocessed(output)
        settings = dict(policy=POLICY, size=size, seed=seed, margin_fraction=margin_fraction,
                        groups_sha256=groups_sha256)
        # A published snapshot can be verified by hashes without decoding the original images.
        if 'groups_sha256' in existing:
            if any(existing.get(key) != value for key,value in settings.items()):
                raise ValueError('Preprocessing settings changed: choose a NEW processed output directory')
            if existing['inventory_fingerprint'] != signature(source_inventory(source)):
                raise ValueError('Source images/annotations changed: choose a NEW processed output directory')
            return existing
    original = make_manifest(source,seed=seed,groups=groups)
    split_map = {r['source']:split for split,rows in original['splits'].items() for r in rows}
    inventory = source_inventory(source)
    contract = dict(policy=POLICY, size=size, seed=seed, margin_fraction=margin_fraction, groups_sha256=groups_sha256,
                    raw_fingerprint=original['source_fingerprint'], inventory_fingerprint=signature(inventory),
                    split_membership={s:[r['source'] for r in rows] for s,rows in original['splits'].items()})
    if output.exists():
        existing = audit_preprocessed(output)
        if any(existing.get(key) != value for key,value in contract.items()):
            raise ValueError('Source or preprocessing settings changed: choose a NEW processed output directory')
        return existing
    output.parent.mkdir(parents=True,exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.lotus-preprocess-',dir=output.parent))
    results = []
    try:
        for index,item in enumerate(inventory,1):
            relative = item['source']
            path,target = source/relative,stage/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert('RGB')
            annotation = path.with_suffix('.json')
            record = json.loads(annotation.read_text()) if annotation.exists() else None
            boxes = record['boxes'] if record else []
            if record and (record.get('sha256') != item['sha256'] or
                           (record.get('width'),record.get('height')) != rgb.size):
                raise ValueError(f'Stale annotation, review before preprocessing: {annotation}')
            split = split_map.get(relative,'excluded')
            plan = plan_transform(*rgb.size,boxes,size,crop_allowed=split=='train',margin_fraction=margin_fraction)
            new_boxes = transform_boxes(boxes,plan)
            transformed = render_image(rgb,plan)
            if target.suffix.lower() in {'.jpg','.jpeg'}:
                transformed.save(target,quality=97,subsampling=0)
            else:
                transformed.save(target)
            row = dict(**item,split=split,transform=plan,objects=len(boxes),classes=[int(b[0]) for b in boxes],
                       output_sha256=digest(target),output_annotation_sha256=None,
                       small_boxes_under_16px=sum(min(b[3]-b[1],b[4]-b[2])<16 for b in new_boxes))
            if record:
                st = target.stat()
                record.update(path=relative,size=st.st_size,mtime_ns=st.st_mtime_ns,sha256=row['output_sha256'],
                              width=size,height=size,boxes=new_boxes,
                              preprocessing=dict(source_sha256=item['sha256'],source_annotation_sha256=item['annotation_sha256'],
                                                 source_path=relative,**plan))
                target.with_suffix('.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
                row['output_annotation_sha256'] = digest(target.with_suffix('.json'))
            results.append(row)
            if index%100==0 or index==len(inventory):
                print(f'Preprocessed {index}/{len(inventory)} images',flush=True)
        # Refuse to publish a snapshot if the original images/annotations changed during this run.
        if source_inventory(source) != inventory:
            raise ValueError('Source changed during preprocessing; retry with a stable source')
        manifest = dict(**contract, images=results,
                        summary=dict(images=len(results),objects=sum(r['objects'] for r in results),
                                     modes=dict(Counter(r['transform']['mode'] for r in results)),
                                     classes=dict(Counter(c for r in results for c in r['classes']))))
        (stage/'preprocessing_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
        audit_preprocessed(stage)
        stage.rename(output)
        return manifest
    except BaseException:
        shutil.rmtree(stage)
        raise


def prepare_preprocessed_dataset(output, source, processed, size=2048, seed=42, groups=None):
    preprocessing = preprocess_dataset(source,processed,size=size,seed=seed,groups=groups)
    output, processed = Path(output).resolve(), Path(processed).resolve()
    if output.exists():
        manifest, _ = audit_dataset(output)
        records = {r['source']:r for r in preprocessing['images']}
        if manifest['seed'] != seed or manifest['val_fraction'] != 0.2:
            raise ValueError('Cached dataset has different split settings')
        for split,rows in manifest['splits'].items():
            for row in rows:
                record = records.get(row['source'])
                if (record is None or record['split'] != split
                        or row['sha256'] != record['output_sha256']
                        or row['annotation_sha256'] != record['output_annotation_sha256']
                        or row['classes'] != record['classes']):
                    raise ValueError('Cached YOLO export does not match processed source; choose a NEW output')
        # data.yaml from Git must point to the current Colab/Kaggle/local checkout.
        import yaml
        (output/'data.yaml').write_text(yaml.safe_dump(dataset_config(output),sort_keys=False))
        print('Dùng dataset đã xử lý và chia sẵn; đã kiểm tra hash, nhãn và split (không resize lại).')
    else:
        manifest = prepare_dataset(output,source=processed,seed=seed,groups=groups)
    actual = {s:[r['source'] for r in rows] for s,rows in manifest['splits'].items()}
    if actual != preprocessing['split_membership']:
        raise ValueError('Preprocessing changed split membership; do not train on this export')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('dataset'))
    parser.add_argument('--processed',type=Path,default=Path('dataset_processed/2048'))
    parser.add_argument('--output',type=Path,default=Path('yolo_dataset_v3_crop2048'))
    parser.add_argument('--size',type=int,default=2048)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--groups',type=Path)
    args = parser.parse_args()
    manifest = prepare_preprocessed_dataset(args.output,args.source,args.processed,args.size,args.seed,args.groups)
    print(json.dumps(summary(manifest),ensure_ascii=False,indent=2))
