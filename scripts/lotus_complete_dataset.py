"""Build one YOLO export: real single/multi seeds and strict multi-seed copy-paste.

Original sources/base exports stay intact. Real pairs are moved within a staging
export into their bbox-count groups. Test never supplies augmentation cutouts.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
import tempfile
import tarfile

import cv2
import yaml

from scripts.lotus_dataset import NAMES, audit_dataset, digest, signature, yolo_text
from scripts import lotus_dense_synthesis as synthesis

CHROMA_POLICY = 'lotus_complete_strict_multiseed_chroma_v2'
POLICY = 'lotus_complete_strict_multiseed_source_color_v1'
STANDARD_DIR = 'yolo_dataset_rebalanced2048_colorpreserve'
STANDARD_FINGERPRINT = '8aafcf23dfee54d1da819de69dd7e4ccf0d5e66857979d0ff0705042ffc796c1'
STANDARD_LOADER_VERSION = 2


def load_standard_dataset(output=None):
    """Read the frozen export directly; never create source/base/synthetic copies."""
    output = Path(output or Path(__file__).resolve().parents[1] / STANDARD_DIR).resolve()
    data, fingerprint = audit_complete_dataset(output)
    stamp = output / 'STANDARD.json'
    if stamp.is_file() and json.loads(stamp.read_text())['fingerprint'] != fingerprint:
        raise ValueError('Frozen standard fingerprint changed; create an explicit new revision')
    real_paths = {r['id']:r for rows in data['splits'].values() for r in rows if r['kind'].startswith('real_')}
    real = dict(policy=data['base_policy'],names=data['names'],redistribution=data.get('redistribution'),
                grouping=(data.get('redistribution') or {}).get('group_limit','Exact pixel groups; capture independence unverified'),
                splits={s:[dict(r,image=real_paths[r['id']]['image'],label=real_paths[r['id']]['label'])
                           for r in rows] for s,rows in data['base_records'].items()})
    return data, fingerprint, real


def _install_standard_stage(stage, output, expected_fingerprint):
    """Replace an incomplete runtime copy only after the replacement is verified."""
    stage, output = Path(stage), Path(output)
    data, fingerprint, _ = load_standard_dataset(stage)
    if fingerprint != expected_fingerprint:raise ValueError('Replacement fingerprint mismatch')
    if not output.exists():
        stage.rename(output)
        return
    if not output.is_dir() or output.is_symlink():raise ValueError('Dataset target is not a regular directory')
    expected = {Path(r[k]) for rows in data['splits'].values() for r in rows for k in ('image','label')}
    expected.update(Path(n) for n in ('complete_manifest.json','STANDARD.json','val_real.txt','data.yaml',
                                     'data_val_real.yaml','data_val_dense.yaml','data_val_combined.yaml'))
    metadata_names={'README.md','statistics.csv','per_image.csv','verification.json','color_preservation_verification.json'}
    extras=[]
    for path in output.rglob('*'):
        if not path.is_file() and not path.is_symlink():continue
        rel=path.relative_to(output)
        if rel in expected or path.name=='.DS_Store' or path.suffix=='.cache':continue
        metadata=(rel.parts[0]=='provenance' or rel.as_posix() in metadata_names or
                  (len(rel.parts)==1 and path.stem.startswith('preview') and path.suffix in ('.png','.jpg')))
        if metadata and not path.is_symlink():
            target=stage/rel;target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():shutil.copy2(path,target)
        else:extras.append(rel)
    backup=Path(tempfile.mkdtemp(prefix='.'+output.name+'-repair-',dir=output.parent))
    backup.rmdir()
    output.rename(backup)
    try:stage.rename(output)
    except BaseException:
        backup.rename(output)
        raise
    if extras:
        recovered=Path(tempfile.mkdtemp(prefix='.'+output.name+'-extra-files-',dir=output.parent))
        for rel in extras:
            target=recovered/rel;target.parent.mkdir(parents=True,exist_ok=True)
            (backup/rel).rename(target)
        print(f'Preserved {len(extras)} unrecognized local files outside dataset: {recovered}',flush=True)
    shutil.rmtree(backup)


def _download_standard_dataset(output, expected_fingerprint):
    """Use the local frozen export, or fetch that exact committed export on Colab.

    No preprocessing, redistribution or augmentation is performed here.
    """
    output = Path(output).resolve()
    import subprocess
    import urllib3
    root = output.parent
    commit = subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    url = f'https://raw.githubusercontent.com/nmtrucworking/Nelumbo-nucifera/{commit}/{output.name}'
    http = urllib3.PoolManager(retries=urllib3.Retry(total=3,backoff_factor=0.3))
    response = http.request('GET',url+'/complete_manifest.json',timeout=30.0)
    if response.status != 200:
        raise FileNotFoundError('Standard dataset absent locally and in the checked-out commit. Copy the standard folder or publish it before training; no dataset will be regenerated.')
    stage = Path(tempfile.mkdtemp(prefix='.lotus-standard-',dir=root))
    try:
        (stage/'complete_manifest.json').write_bytes(response.data)
        data = json.loads(response.data)
        if data['synthesis_fingerprint'] != expected_fingerprint:
            raise ValueError('Repo dataset fingerprint differs from the selected standard; no cache or dataset will be substituted')
        if signature({k:v for k,v in data.items() if k!='synthesis_fingerprint'}) != expected_fingerprint:
            raise ValueError('Repo manifest integrity check failed')
        tasks=[]
        for rows in data['splits'].values():
            for row in rows:
                for field in ('image','label'):
                    relative=Path(row[field])
                    if relative.is_absolute() or '..' in relative.parts:
                        raise ValueError('Unsafe standard manifest path')
                    (stage/relative).parent.mkdir(parents=True,exist_ok=True)
                (stage/row['label']).write_text(yolo_text(row))
                tasks.append((row['image'],row['image_sha256']))
        def fetch(item):
            relative, expected_sha = item
            local=output/relative
            if local.is_file() and not local.is_symlink() and digest(local)==expected_sha:
                shutil.copy2(local,stage/relative)
                return
            result=http.request('GET',url+'/'+relative,timeout=60.0)
            if result.status != 200:raise OSError(f'Standard image download failed: {relative}')
            (stage/relative).write_bytes(result.data)
            if digest(stage/relative)!=expected_sha:raise ValueError(f'Downloaded image hash mismatch: {relative}')
        with ThreadPoolExecutor(max_workers=8) as pool:
            for count, _ in enumerate(pool.map(fetch,tasks),1):
                if count % 100 == 0 or count == len(tasks):
                    print(f'Downloading frozen standard: {count}/{len(tasks)} images',flush=True)
        audit_complete_dataset(stage)
        write_configs(stage,output)
        (stage/'STANDARD.json').write_text(json.dumps(dict(fingerprint=data['synthesis_fingerprint'],images=sum(map(len,data['splits'].values()))),indent=2)+'\n')
        _install_standard_stage(stage,output,expected_fingerprint)
        return data
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise


def _restore_standard_cache(archive, output, expected_fingerprint):
    """Extract only regular files inside the named dataset, then verify all hashes."""
    output = Path(output).resolve()
    stage = Path(tempfile.mkdtemp(prefix='.lotus-cache-',dir=output.parent))
    try:
        with tarfile.open(archive,'r:') as handle:
            seen = set()
            for member in handle:
                relative = Path(member.name)
                if relative.is_absolute() or '..' in relative.parts or not relative.parts or relative.parts[0] != output.name:
                    raise ValueError('Unsafe or unrelated dataset archive path')
                if member.isdir():continue
                if not member.isfile() or len(relative.parts) < 2:
                    raise ValueError('Dataset cache may contain only regular files')
                target = stage / Path(*relative.parts[1:])
                if target in seen:raise ValueError('Repeated file in dataset archive')
                seen.add(target)
                target.parent.mkdir(parents=True,exist_ok=True)
                with handle.extractfile(member) as src, target.open('wb') as dst:
                    shutil.copyfileobj(src,dst)
        data, fingerprint, _ = load_standard_dataset(stage)
        if fingerprint != expected_fingerprint:raise ValueError('Drive cache fingerprint mismatch')
        write_configs(stage,output)
        _install_standard_stage(stage,output,expected_fingerprint)
        return data
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise


def _save_standard_cache(output, archive, replace=False):
    """Save a single atomic Drive cache; never create another repository export."""
    output, archive = Path(output), Path(archive)
    if archive.exists() and not replace:return
    archive.parent.mkdir(parents=True,exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.'+archive.name+'.',suffix='.partial',dir=archive.parent)
    import os
    os.close(descriptor)
    temporary = Path(temporary)
    try:
        with tarfile.open(temporary,'w:') as handle:
            for path in sorted(output.rglob('*')):
                if path.is_symlink():raise ValueError('Refusing symlink in frozen dataset cache')
                if path.is_file() and path.suffix != '.cache' and path.name != '.DS_Store':
                    handle.add(path,arcname=(Path(output.name)/path.relative_to(output)).as_posix(),recursive=False)
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)


def ensure_standard_dataset(output=None, drive_cache_dir=None, expected_fingerprint=STANDARD_FINGERPRINT):
    """Local -> matching Drive cache -> exact repo export; save new cache if absent.

    No dependency on any old Drive archive, preprocessing or synthetic rebuild.
    The returned YAML always points to local runtime storage, not mounted Drive.
    """
    output = Path(output or Path(__file__).resolve().parents[1] / STANDARD_DIR).resolve()
    archive = None
    invalid_cache = False
    if drive_cache_dir is not None:
        cache = Path(drive_cache_dir).resolve()
        if cache == output or cache.is_relative_to(output):raise ValueError('Drive cache must be outside the standard export')
        archive = cache / f'{output.name}_{expected_fingerprint[:16]}.tar'
    data = None
    if output.exists():
        if not output.is_dir() or output.is_symlink():raise ValueError('Dataset path must be a regular directory')
        manifest_file=output/'complete_manifest.json'
        if manifest_file.is_file():
            try:local_manifest=json.loads(manifest_file.read_text())
            except json.JSONDecodeError:local_manifest=None
            if isinstance(local_manifest,dict) and local_manifest.get('synthesis_fingerprint')!=expected_fingerprint:
                raise ValueError('Local dataset differs from the selected frozen standard; refusing replacement')
        try:
            data, fingerprint, _ = load_standard_dataset(output)
        except (FileNotFoundError,ValueError,KeyError,TypeError) as exc:
            print(f'Incomplete or damaged local dataset ({exc}); restoring exact frozen standard.',flush=True)
        else:
            if fingerprint != expected_fingerprint:raise ValueError('Local dataset differs from the selected frozen standard')
            write_configs(output)
            print('Verified frozen dataset on local runtime disk.',flush=True)
    if data is None:
        if archive is not None and archive.is_file():
            print(f'Restoring fingerprint-matched Drive cache: {archive.name}',flush=True)
            try:data = _restore_standard_cache(archive,output,expected_fingerprint)
            except (ValueError,OSError,tarfile.TarError,KeyError) as exc:
                print(f'Drive cache rejected ({exc}); downloading the exact standard from repo.',flush=True)
                invalid_cache = True
        if data is None:
            print('No valid cache for the new dataset. Downloading from the checked-out repo commit.',flush=True)
            data = _download_standard_dataset(output,expected_fingerprint)
    if archive is not None and (not archive.exists() or invalid_cache):
        print(f'Saving verified dataset cache to Drive: {archive.name}',flush=True)
        try:_save_standard_cache(output,archive,replace=invalid_cache)
        except OSError as exc:
            print(f'Drive cache was not saved ({exc}). Verified local dataset is available for this session.',flush=True)
        else:print('Drive dataset cache saved.',flush=True)
    return data


def write_statistics(output, data):
    output = Path(output)
    statistics = []
    per_image = []
    for split, rows in data['splits'].items():
        for kind in ('real_single', 'real_multi', 'synthetic_multi'):
            group = [r for r in rows if r['kind'] == kind]
            sizes = [len(r['boxes']) for r in group]
            classes = Counter(cid for r in group for cid in r['classes'])
            statistics.append(dict(split=split, kind=kind, images=len(group), boxes=sum(sizes),
                                   min_boxes=min(sizes, default=0), max_boxes=max(sizes, default=0),
                                   **{n:classes[c] for c,n in enumerate(NAMES)}))
        per_image.extend(dict(split=split, kind=r['kind'], image=r['image'], label=r['label'],
                              boxes=len(r['boxes']), image_sha256=r['image_sha256']) for r in rows)
    for name, rows in [('statistics.csv',statistics), ('per_image.csv',per_image)]:
        with (output / name).open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
    lines = ['# Dataset hoàn chỉnh — 14/12/2026', '',
             'Dùng `data.yaml` để train YOLO/RT-DETR. Ảnh 2048×2048, ba lớp: 0 immature, 1 mature, 2 overripe.', '',
             '| Split | Thật đơn hạt | Thật đa hạt | Copy-paste đa hạt | Tổng ảnh | Tổng bbox |',
             '|---|---:|---:|---:|---:|---:|']
    for split, rows in data['splits'].items():
        c = Counter(r['kind'] for r in rows)
        lines.append(f"| {split} | {c['real_single']} | {c['real_multi']} | {c['synthetic_multi']} | {len(rows)} | {sum(len(r['boxes']) for r in rows)} |")
    lines += ['', '## Cấu trúc và cấu hình', '',
              '- `images/{train,val,test}/{real_single,real_multi,synthetic_multi}`: ảnh theo nhóm. Test không có synthetic.',
              '- `labels/` có cấu trúc tương ứng; ảnh và nhãn luôn di chuyển cùng nhau.',
              '- `data.yaml`: train đầy đủ, validation gồm thật + tổng hợp, test thật.',
              '- `data_val_real.yaml`: validation chỉ 104 ảnh thật, dùng `val_real.txt`.',
              '- `data_val_dense.yaml`: validation chỉ 80 ảnh copy-paste.',
              '- `complete_manifest.json`: bbox, hash, split, nguồn từng cutout/nền, seed và fingerprint.',
              '- `statistics.csv`: thống kê theo nhóm/lớp; `per_image.csv`: toàn bộ danh sách ảnh.', '',
              '## Quy tắc xây dựng', '',
              '77 ảnh thật đa hạt được chuyển vào `real_multi` trong export mới. Ảnh gốc và bộ cơ sở được giữ nguyên để tái lập; không di chuyển ảnh test vào train. 621 ảnh thật đã được bổ sung đầy đủ, không đổi pixel, bbox hoặc split.', '',
              '680 ảnh mới được tạo bằng copy-paste: tách nền hạt bằng GrabCut, ghép alpha với bóng/che khuất và ánh sáng chroma_v2 không phụ thuộc lớp. Nguồn train chỉ tạo train; nguồn validation chỉ tạo validation; không lấy test làm nguồn. Mỗi ảnh được nhận bắt buộc có ít nhất 2 bbox; cảnh không đạt được thử lại tối đa 30 lần với seed xác định.', '',
              'Synthetic tái sử dụng hạt và nền đã có, không phải mẫu chụp độc lập mới. Tập train vẫn chỉ có 2 ảnh thật đa hạt; cần bổ sung ảnh nhiều hạt chụp thật từ phiên/lô riêng để kiểm chứng khả năng khái quát. Tính đúng bbox tự động chưa thay thế việc duyệt chất lượng mask và độ tự nhiên toàn bộ cảnh.', '',
              '## Tái lập và xác minh', '',
              'Chạy từ root: `.venv/bin/python -m scripts.lotus_complete_dataset`. Lần chạy lại kiểm tra export đã có; nếu nguồn/tham số đổi phải chọn output mới, không ghi đè dataset cũ.', '',
              f"Policy: `{data['policy']}`. Fingerprint: `{data['synthesis_fingerprint']}`.", '',
              'Notebook train đã chuyển sang dataset này và tên run mới `_complete2048`. Chưa huấn luyện model trên bộ mới; các checkpoint cũ không được coi là kết quả của dataset mới.']
    if data['policy'] == POLICY:
        lines = [line.replace('Dataset hoàn chỉnh —', 'Dataset giữ màu nguồn —')
                 .replace('`data.yaml`: train đầy đủ, validation gồm thật + tổng hợp, test thật.',
                          '`data.yaml`: train đầy đủ, validation chỉ 104 ảnh thật, test thật. `data_val_combined.yaml` giữ tùy chọn validation kết hợp.')
                 .replace('ghép alpha với bóng/che khuất và ánh sáng chroma_v2 không phụ thuộc lớp',
                          'ghép alpha và che khuất, giữ màu cutout gốc: không đổi WB, hue/saturation, gamma, exposure, không thêm bóng/AO hoặc làm mềm cảm biến; synthetic lưu PNG lossless')
                 .replace('`_complete2048`', '`_colorpreserve2048`') for line in lines]
        lines += ['', 'Giữ màu nghĩa là bước photometry trả lại đúng giá trị RGB/BGR đầu vào của cutout sau biến đổi hình học. Nội suy khi resize/xoay và trộn alpha ở biên vẫn có thể thay đổi pixel; không cam kết toàn bộ ảnh ghép giống màu tuyệt đối ảnh nguồn.',
                  '', 'Bản chroma_v2 trước đó giữ tại `yolo_dataset_complete2048` để đối chứng. Hai bản có cùng nguồn, split, seed và bố cục; cần train riêng để đo tỷ lệ nhầm immature ↔ mature trên validation thật. Việc giảm lệch màu chưa chứng minh giảm lỗi YOLO.']
    real_val = sum(r['kind'].startswith('real_') for r in data['splits']['val'])
    lines = [line.replace('104 ảnh thật', f'{real_val} ảnh thật') for line in lines]
    if data.get('redistribution'):
        lines = [line.replace('không di chuyển ảnh test vào train.',
                              'ảnh đa hạt được phân bổ lại có chủ đích: 54 train / 12 validation / 11 test.')
                 .replace('không đổi pixel, bbox hoặc split.',
                          'không đổi pixel hoặc bbox; ảnh đơn hạt giữ split cũ.')
                 .replace('Tập train vẫn chỉ có 2 ảnh thật đa hạt;',
                          'Tập train hiện có 54 ảnh thật đa hạt;')
                 .replace('`_colorpreserve2048`', '`_rebalanced2048`') for line in lines]
        lines = [line for line in lines if not line.startswith('Bản chroma_v2 trước đó')]
        lines += ['', '## Split mới và khả năng so sánh', '',
                  '74 ảnh đa hạt từ test cũ đã được phân bổ lại cùng 3 ảnh đa hạt cũ. 51 ảnh từ test cũ chuyển vào train, 12 chuyển vào validation, 11 giữ ở test. 3 ảnh đa hạt train/validation cũ đi vào train mới. Không đưa ảnh train crop theo bbox sang evaluation mới.',
                  'Test mới có 39 ảnh thật (28 đơn + 11 đa hạt). Đây là split mới của dữ liệu đã từng được sử dụng trong dự án, không phải holdout chưa từng xem. Không so trực tiếp điểm test mới với điểm trên 102 ảnh test cũ. Phải train lại model theo split mới trước khi đánh giá.',
                  'Copy-paste được tạo lại hoàn toàn từ nguồn của split mới. Không tái sử dụng ảnh synthetic cũ có thể chứa hạt từ validation/test mới. CSV redistribution.csv ở bộ cơ sở ghi toàn bộ ánh xạ split.']
    (output / 'README.md').write_text('\n'.join(lines)+'\n')


def write_configs(output, final_path=None):
    output = Path(output)
    neutral = json.loads((output / 'complete_manifest.json').read_text())['policy'] == POLICY
    cfg = dict(path=str(Path(final_path or output).resolve()), train='images/train',
               val='images/val', test='images/test', nc=3, names=dict(enumerate(NAMES)))
    for name, val in [('data.yaml', 'val_real.txt' if neutral else 'images/val'),
                      ('data_val_combined.yaml', 'images/val'), ('data_val_real.yaml', 'val_real.txt'),
                      ('data_val_dense.yaml', 'images/val/synthetic_multi')]:
        (output / name).write_text(yaml.safe_dump(dict(cfg, val=val), sort_keys=False))
    images = sorted((output / 'images/val/real_single').glob('*.jpg')) + sorted((output / 'images/val/real_multi').glob('*.jpg'))
    (output / 'val_real.txt').write_text(''.join('./' + p.relative_to(output).as_posix() + '\n' for p in images))


def audit_complete_dataset(output, base_dir=None):
    output = Path(output)
    data = json.loads((output / 'complete_manifest.json').read_text())
    if data['policy'] not in (POLICY, CHROMA_POLICY) or data['names'] != NAMES:
        raise ValueError('Unexpected complete dataset policy/classes')
    if signature({k:v for k,v in data.items() if k != 'synthesis_fingerprint'}) != data['synthesis_fingerprint']:
        raise ValueError('Manifest fingerprint changed')
    source_split = {r['id']: split for split, rows in data['base_records'].items() for r in rows}
    expected, owners, real_ids = set(), {}, set()
    for split, rows in data['splits'].items():
        if split not in ('train', 'val', 'test'):
            raise ValueError('Invalid split')
        for row in rows:
            image, label = output / row['image'], output / row['label']
            if not row['image'].startswith(f'images/{split}/') or not row['label'].startswith(f'labels/{split}/'):
                raise ValueError('Split/path mismatch')
            if not image.resolve().is_relative_to(output.resolve()) or not label.resolve().is_relative_to(output.resolve()):
                raise ValueError('Unsafe image/label path')
            expected.update((image, label))
            if digest(image) != row['image_sha256'] or digest(label) != row['label_sha256']:
                raise ValueError('Image/label hash changed: ' + row['image'])
            ids = synthesis._parse_and_validate_yolo_label(label)
            if Counter(ids) != Counter(row['classes']) or len(ids) != len(row['boxes']):
                raise ValueError('Label/manifest disagreement')
            if label.read_text() != yolo_text(row):
                raise ValueError('YOLO coordinates differ from manifest')
            if owners.setdefault(row['image_sha256'], split) != split:
                raise ValueError('Duplicate exported image across splits')
            for sid in row['source_ids']:
                if source_split.get(sid) != split:
                    raise ValueError('Cross-split augmentation provenance')
            if row['kind'] == 'synthetic_multi':
                if split == 'test' or len(ids) < 2:
                    raise ValueError('Synthetic image must be multi-seed and train/val only')
                expected_sources = {i['source_id'] for i in row['provenance']['instances']}
                bg = row['provenance']['background_source_id']
                if bg != 'fallback_gray': expected_sources.add(bg)
                if set(row['source_ids']) != expected_sources:
                    raise ValueError('Incomplete synthetic source provenance')
                if data['policy'] == POLICY and (
                    row['provenance']['photometry_policy'] != 'source_color_identity_v1'
                    or row['provenance']['wb_bgr'] != [1.0, 1.0, 1.0]
                    or row['provenance']['sensor_downscale'] != 1.0
                    or image.suffix != '.png'
                ):
                    raise ValueError('Source-color export has unexpected photometry/encoding')
            else:
                wanted = 'real_multi' if len(ids) >= 2 else 'real_single' if len(ids) == 1 else 'real_negative'
                if row['kind'] != wanted or source_split.get(row['id']) != split:
                    raise ValueError('Real image grouped incorrectly')
                real_ids.add(row['id'])
    actual = {p for folder in ('images', 'labels') for p in (output / folder).rglob('*') if p.is_file() and p.suffix != '.cache' and p.name != '.DS_Store'}
    if actual != expected or len(real_ids) != len(source_split):
        raise ValueError('Missing/extra data or missing real source')
    if base_dir is not None:
        manifest, fp = audit_dataset(base_dir)
        if fp != data['source_fingerprint'] or manifest['splits'] != data['base_records']:
            raise ValueError('Base dataset changed')
        originals = {r['id']: r for rows in manifest['splits'].values() for r in rows}
        for split, rows in data['splits'].items():
            for row in rows:
                if row['kind'].startswith('real_'):
                    old = originals[row['id']]
                    if row['image_sha256'] != old['export_sha256'] or row['boxes'] != old['boxes']:
                        raise ValueError('Real image or boxes changed')
    return data, data['synthesis_fingerprint']


def generate_multi(stage, split, cutouts, backgrounds, count, size, seed, workers, appearance_mode='preserve_color'):
    by_class = {cid:[c for c in cutouts if c['class_id'] == cid] for cid in range(3)}
    schedule = synthesis.allocate_scene_regimes(count, seed, include_distractors=False)
    def one(index):
        scene_seed = seed * 1000003 + index
        for attempt in range(30):
            img, boxes, _, details = synthesis._synthesize_scene(
                by_class, backgrounds, size, random.Random(scene_seed + attempt * 1000000007),
                schedule[index], (0.26, 0.85) if split == 'train' else (0.36, 1.08),
                return_details=True, include_distractors=False, appearance_mode=appearance_mode)
            if len(boxes) >= 2: break
        else: raise ValueError(f'Could not create >=2 labeled seeds: {split}/{index}')
        identifier = f'synth_{split}_{index:04d}'
        suffix = '.png' if appearance_mode == 'preserve_color' else '.jpg'
        image = Path('images') / split / 'synthetic_multi' / (identifier + suffix)
        label = Path('labels') / split / 'synthetic_multi' / (identifier + '.txt')
        encoding = [cv2.IMWRITE_PNG_COMPRESSION, 3] if suffix == '.png' else [cv2.IMWRITE_JPEG_QUALITY, 95]
        if not cv2.imwrite(str(stage / image), img, encoding):
            raise OSError('Unable to write synthetic image')
        instance_sources = {i['source_id'] for i in details['instances']}
        if details['background_source_id'] != 'fallback_gray': instance_sources.add(details['background_source_id'])
        record = dict(id=identifier, kind='synthetic_multi', image=image.as_posix(), label=label.as_posix(),
                      width=size, height=size, boxes=boxes, classes=[int(b[0]) for b in boxes],
                      source_ids=sorted(instance_sources), provenance={k:v for k,v in details.items() if k not in ('stages', 'lighting')},
                      scene_seed=scene_seed + attempt * 1000000007, attempts=attempt + 1, regime=schedule[index])
        (stage / label).write_text(yolo_text(record))
        record.update(image_sha256=digest(stage / image), label_sha256=digest(stage / label))
        return record
    for folder in ('images', 'labels'):
        (stage / folder / split / 'synthetic_multi').mkdir(parents=True, exist_ok=True)
    result = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(one, range(count)):
            result.append(row)
            if len(result) % 25 == 0 or len(result) == count:
                print(f'Copy-paste {split}: {len(result)}/{count} (all >=2 bbox)', flush=True)
    return result


def prepare_complete_dataset(base_dir, output, train_synth_count=600, val_synth_count=80,
                             size=2048, seed=42, workers=4, rebuild_on_mismatch=False,
                             include_distractors=False, appearance_mode='preserve_color'):
    if include_distractors or appearance_mode not in ('chroma_v2', 'preserve_color'):
        raise ValueError('Complete dataset supports source color or chroma_v2, without foreign distractors')
    if train_synth_count < 0 or val_synth_count < 0 or workers < 1:
        raise ValueError('Invalid synthesis counts/workers')
    base_dir, output = Path(base_dir).resolve(), Path(output).resolve()
    base, fp = audit_dataset(base_dir)
    settings = dict(policy=POLICY if appearance_mode == 'preserve_color' else CHROMA_POLICY,
                    source_fingerprint=fp, train_synth_count=train_synth_count,
                    val_synth_count=val_synth_count, size=size, seed=seed)
    if output.exists():
        existing, _ = audit_complete_dataset(output, base_dir)
        if any(existing.get(k) != v for k,v in settings.items()):
            raise ValueError('Complete export settings changed; choose a NEW output path')
        write_configs(output)
        write_statistics(output, existing)
        return existing
    if any(r['width'] != size or r['height'] != size for rows in base['splits'].values() for r in rows):
        raise ValueError('Base image dimensions must match requested export size')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.lotus-complete-', dir=output.parent))
    splits = {s:[] for s in ('train','val','test')}
    old_threads = cv2.getNumThreads()
    old_workers = synthesis._SYNTH_WORKERS
    cv2.setNumThreads(1)
    synthesis._SYNTH_WORKERS = workers
    try:
        for split, rows in base['splits'].items():
            for old in rows:
                kind = 'real_multi' if len(old['boxes']) >= 2 else 'real_single' if old['boxes'] else 'real_negative'
                paths = {}
                for folder, suffix in [('images', '.jpg'), ('labels', '.txt')]:
                    target = stage / folder / split / (old['id'] + suffix)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(base_dir / folder / split / target.name, target)
                    grouped = target.parent / kind / target.name
                    grouped.parent.mkdir(exist_ok=True)
                    target.rename(grouped)
                    paths['image' if folder == 'images' else 'label'] = grouped.relative_to(stage).as_posix()
                row = dict(id=old['id'], source=old['source'], kind=kind, **paths,
                           width=size, height=size, boxes=old['boxes'], classes=old['classes'],
                           source_ids=[old['id']], image_sha256=old['export_sha256'], label_sha256=digest(stage / paths['label']))
                splits[split].append(row)
        for split, count, offset in [('train',train_synth_count,0), ('val',val_synth_count,1000)]:
            if not count: continue
            print(f'Extracting split-isolated copy-paste pool: {split}', flush=True)
            cutouts, backgrounds = synthesis.prepare_synthesis_pool(base_dir, split, class_independent=True)
            print(f'{split}: {len(cutouts)} cutouts, {len(backgrounds)} backgrounds', flush=True)
            splits[split].extend(generate_multi(stage, split, cutouts, backgrounds, count, size, seed + offset, workers, appearance_mode))
            del cutouts, backgrounds
        counts = dict(train_real=len(base['splits']['train']), train_synth=train_synth_count,
                      train_total=len(splits['train']), train_hard_negative_only=0,
                      val_real=len(base['splits']['val']), val_dense=val_synth_count,
                      val_combined=len(splits['val']), val_hard_negative_only=0, test=len(splits['test']))
        data = dict(**settings, names=NAMES, base_policy=base['policy'],
                    redistribution=base.get('redistribution'),
                    photometry_policy='source_color_identity_v1' if appearance_mode == 'preserve_color' else 'class_independent_chroma_v2',
                    counts=counts, base_records=base['splits'], splits=splits,
                    minimum_synthetic_boxes=2,
                    lighting_regimes_train_synth=dict(Counter(r['provenance']['lighting_regime'] for r in splits['train'] if r['kind']=='synthetic_multi')))
        data['synthesis_fingerprint'] = signature(data)
        (stage / 'complete_manifest.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
        write_configs(stage, output)
        write_statistics(stage, data)
        audit_complete_dataset(stage, base_dir)
        stage.rename(output)
        print(f'Complete dataset verified and saved: {output}', flush=True)
        return data
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise
    finally:
        cv2.setNumThreads(old_threads)
        synthesis._SYNTH_WORKERS = old_workers


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-new',action='store_true',help='Explicitly build a NEW revision from a supplied base')
    parser.add_argument('--base',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--appearance-mode',choices=['preserve_color','chroma_v2'],default='preserve_color')
    parser.add_argument('--train-synth',type=int,default=600)
    parser.add_argument('--val-synth',type=int,default=80)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if not args.build_new:
        if args.base or args.output:parser.error('--base/--output require --build-new')
        data, fingerprint, _ = load_standard_dataset()
        print('Frozen standard verified:',fingerprint)
        print(json.dumps(data['counts'],indent=2))
    else:
        if not args.base or not args.output:parser.error('--build-new requires explicit --base and --output')
        if (args.output/'STANDARD.json').exists():parser.error('Cannot rebuild the frozen standard')
        prepare_complete_dataset(args.base,args.output,args.train_synth,args.val_synth,workers=args.workers,appearance_mode=args.appearance_mode)
