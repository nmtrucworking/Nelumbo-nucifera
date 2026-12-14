"""Prepare the current reviewed Lotus sources; never mix dataset/test into training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps
import yaml

NAMES = ['immature', 'mature', 'overripe']
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
POLICY = 'lotus_v3_external_test_80_20'
REBALANCED_POLICY = 'lotus_rebalanced_multiseed_v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_record(image, source):
    """Sidecar path/mtime are historical; content hash and EXIF dimensions govern validity."""
    annotation = image.with_suffix('.json')
    if not annotation.is_file():
        raise ValueError(f'Missing annotation: {image}')
    record = json.loads(annotation.read_text())
    with Image.open(image) as raw:
        rgb = ImageOps.exif_transpose(raw).convert('RGB')
        width, height = rgb.size
        pixels = hashlib.sha256(f'{width}x{height}:RGB:'.encode() + rgb.tobytes()).hexdigest()
    sha = digest(image)
    if record.get('sha256') != sha or (record.get('width'), record.get('height')) != (width, height):
        raise ValueError(f'Stale hash or dimensions: {annotation}')
    boxes = record.get('boxes')
    if not isinstance(boxes, list):
        raise ValueError(f'Missing boxes: {annotation}')
    if not boxes and record.get('negative_verified') is not True:
        raise ValueError(f'Empty boxes require negative_verified=true: {annotation}')
    for box in boxes:
        if not isinstance(box, list) or len(box) != 5 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box):
            raise ValueError(f'Invalid bbox: {annotation}')
        cid, x1, y1, x2, y2 = box
        if cid != int(cid) or cid not in range(3) or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f'Invalid class/coordinates: {annotation}')
    return dict(source=image.relative_to(source).as_posix(), sha256=sha, pixel_sha256=pixels,
                annotation_sha256=digest(annotation), width=width, height=height,
                boxes=boxes, classes=[int(b[0]) for b in boxes])


def scan_sources(source):
    source = Path(source)
    records = []
    for folder in [*NAMES, 'test']:
        root = source / folder
        if not root.is_dir():
            raise ValueError(f'Missing source directory: {root}')
        files = sorted(p for p in root.rglob('*') if p.suffix.lower() in EXTENSIONS and p.is_file())
        if not files:
            raise ValueError(f'No images: {root}')
        records.extend(read_record(p, source) for p in files)
    return records


def load_groups(path, sources):
    if path is None:
        return {}
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'path', 'group'} <= set(reader.fieldnames or []):
            raise ValueError('Groups CSV requires path,group columns')
        rows = list(reader)
    groups = {}
    for row in rows:
        key, group = row['path'].strip(), row['group'].strip()
        if key not in sources or not group or key in groups:
            raise ValueError(f'Unknown/duplicate path or blank group: {key}')
        groups[key] = group
    if set(groups) != sources:
        raise ValueError('Groups CSV must cover all reviewed source images, including test')
    return groups


def make_manifest(source, seed=42, groups=None, val_fraction=0.2):
    if not 0 < val_fraction < 1:
        raise ValueError('val_fraction must be between zero and one')
    records = scan_sources(source)
    group_map = load_groups(groups, {r['source'] for r in records})
    # Union both exact pixel duplicates and declared capture/specimen groups.
    parent = {r['source']: r['source'] for r in records}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    def union(a, b):
        parent[find(a)] = find(b)
    pixels, declared = {}, {}
    for r in records:
        key = r['source']
        union(key, pixels.setdefault(r['pixel_sha256'], key))
        if key in group_map:
            union(key, declared.setdefault(group_map[key], key))
    components = defaultdict(list)
    for r in records:
        components[find(r['source'])].append(r)
    pools, test, skipped = defaultdict(list), [], []
    for component in components.values():
        is_test = {r['source'].startswith('test/') for r in component}
        if len(is_test) != 1:
            raise ValueError('Test overlaps training by pixels or declared group: ' + str([r['source'] for r in component]))
        unique = {}
        for r in component:
            old = unique.get(r['pixel_sha256'])
            if old:
                if sorted(old['boxes']) != sorted(r['boxes']):
                    raise ValueError(f'Conflicting duplicate annotations: {old["source"]}, {r["source"]}')
                skipped.append(dict(path=r['source'], reason='duplicate_pixels', retained=old['source']))
            else:
                unique[r['pixel_sha256']] = r
        rows = list(unique.values())
        group_id = signature(sorted(r['source'] for r in component))[:20]
        for r in rows:
            r['group'] = group_id
            r['id'] = signature(r['source'])[:20]
        if True in is_test:
            test.extend(rows)
        else:
            # Stratify groups by their object class composition, never by folder name alone.
            key = tuple(sorted({c for r in rows for c in r['classes']}))
            pools[key].append(rows)
    train, val = [], []
    rng = random.Random(seed)
    for key, components in sorted(pools.items()):
        rng.shuffle(components)
        if len(components) < 2:
            train.extend(components[0])
            continue
        target = max(1, round(sum(map(len, components)) * val_fraction))
        chosen = []
        for component in components[:-1]:
            if len(chosen) < target:
                chosen.extend(component)
            else:
                train.extend(component)
        val.extend(chosen)
        train.extend(components[-1])
    if not train or not val or not test:
        raise ValueError('All three splits must be nonempty')
    for split, rows in [('train', train), ('val', val)]:
        if {c for r in rows for c in r['classes']} != set(range(3)):
            raise ValueError(f'{split} must contain all three classes; revise groups or collect data')
    return dict(policy=POLICY, seed=seed, val_fraction=val_fraction, names=NAMES,
                source_fingerprint=signature(records),
                grouping=('declared groups + exact pixels' if group_map else
                          'exact pixels only; capture/specimen independence unverified'),
                splits={k: sorted(v, key=lambda r: r['source']) for k, v in [('train', train), ('val', val), ('test', test)]},
                skipped=skipped)


def yolo_text(record):
    w, h = record['width'], record['height']
    return ''.join(f'{int(c)} {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n'
                   for c, x1, y1, x2, y2 in record['boxes'])


def dataset_config(output):
    return dict(path=str(Path(output).resolve()), train='images/train', val='images/val', test='images/test',
                nc=3, names=dict(enumerate(NAMES)))


def audit_dataset(output):
    output = Path(output)
    manifest = json.loads((output / 'manifest.json').read_text())
    if manifest['policy'] not in (POLICY, REBALANCED_POLICY) or manifest['names'] != NAMES or set(manifest['splits']) != {'train', 'val', 'test'}:
        raise ValueError('Unexpected dataset contract')
    expected, owners, identifiers = set(), {}, set()
    for split, rows in manifest['splits'].items():
        for r in rows:
            identifier = r['id']
            if identifier in identifiers or len(identifier) != 20 or any(c not in '0123456789abcdef' for c in identifier):
                raise ValueError('Duplicate or invalid image ID')
            identifiers.add(identifier)
            for key in ('sha256', 'pixel_sha256', 'group'):
                owner = owners.setdefault((key, r[key]), split)
                if owner != split:
                    raise ValueError(f'Cross-split leakage: {r["source"]}')
            image = output / 'images' / split / (identifier + '.jpg')
            label = output / 'labels' / split / (identifier + '.txt')
            expected.update((image, label))
            if not image.is_file() or digest(image) != r['export_sha256'] or label.read_text() != yolo_text(r):
                raise ValueError(f'Export changed: {r["source"]}')
    actual = {p for folder in ('images', 'labels') for p in (output / folder).rglob('*') if p.is_file() and p.suffix != '.cache'}
    if actual != expected:
        raise ValueError(f'Unexpected or missing export files: {actual ^ expected}')
    return manifest, signature(manifest)


def prepare_dataset(output, source=None, seed=42, groups=None, val_fraction=0.2):
    output = Path(output).resolve()
    source = Path(source or output.parent / 'dataset').resolve()
    manifest = make_manifest(source, seed, groups, val_fraction)
    if output.exists():
        existing, _ = audit_dataset(output)
        keys = ('source_fingerprint', 'policy', 'seed', 'val_fraction', 'grouping')
        desired_splits = {s: [(r['source'], r['group']) for r in rs] for s, rs in manifest['splits'].items()}
        existing_splits = {s: [(r['source'], r['group']) for r in rs] for s, rs in existing['splits'].items()}
        if any(existing[k] != manifest[k] for k in keys) or desired_splits != existing_splits:
            raise ValueError('Source/annotations/split changed: choose a NEW export directory (do not reuse stale labels)')
        (output / 'data.yaml').write_text(yaml.safe_dump(dataset_config(output), sort_keys=False))
        return existing
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.lotus-v3-', dir=output.parent))
    try:
        for split, rows in manifest['splits'].items():
            images, labels = stage / 'images' / split, stage / 'labels' / split
            images.mkdir(parents=True); labels.mkdir(parents=True)
            for r in rows:
                target = images / (r['id'] + '.jpg')
                original = source / r['source']
                with Image.open(original) as im:
                    if original.suffix.lower() in {'.jpg', '.jpeg'} and im.getexif().get(274, 1) == 1:
                        shutil.copy2(original, target)
                    else:
                        ImageOps.exif_transpose(im).convert('RGB').save(target, quality=97, subsampling=0)
                r['export_sha256'] = digest(target)
                (labels / (r['id'] + '.txt')).write_text(yolo_text(r))
        (stage / 'data.yaml').write_text(yaml.safe_dump(dataset_config(output), sort_keys=False))
        (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        audit_dataset(stage)
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage)
        raise
    return manifest


def summary(manifest):
    result = []
    for split, rows in manifest['splits'].items():
        counts = Counter(c for r in rows for c in r['classes'])
        result.append(dict(split=split, images=len(rows), multi_object_images=sum(len(r['boxes']) > 1 for r in rows),
                           **{name: counts[c] for c, name in enumerate(NAMES)}))
    return result


def ensure_base_dataset(base_dir: Path, repo_slug: str = 'nmtrucworking/Nelumbo-nucifera',
                        drive_tar: Path | str | None = None) -> dict:
    """Ensure ``yolo_dataset_v3_crop2048`` exists via local disk, Google Drive ``.tar``, or 32-thread GitHub CDN."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import subprocess
    import urllib3

    base_dir = Path(base_dir).resolve()
    root = base_dir.parent
    if (base_dir / 'manifest.json').is_file():
        manifest, _ = audit_dataset(base_dir)
        return manifest

    if drive_tar and Path(drive_tar).is_file():
        print(f'Extracting cached dataset archive: {drive_tar}', flush=True)
        subprocess.run(['tar', '-xf', str(drive_tar), '-C', str(root)], check=True)
        if (base_dir / 'manifest.json').is_file():
            manifest, _ = audit_dataset(base_dir)
            (base_dir / 'data.yaml').write_text(yaml.safe_dump(dataset_config(base_dir), sort_keys=False), encoding='utf-8')
            return manifest

    commit_sha = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    http = urllib3.PoolManager(num_pools=4, maxsize=32, retries=urllib3.Retry(total=3, backoff_factor=0.3))
    cdn = f'https://raw.githubusercontent.com/{repo_slug}/{commit_sha}/{base_dir.name}'

    raw_manifest = http.request('GET', f'{cdn}/manifest.json', timeout=30.0).data
    manifest_data = json.loads(raw_manifest.decode('utf-8'))
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / 'manifest.json').write_bytes(raw_manifest)
    (base_dir / 'data.yaml').write_text(yaml.safe_dump(dataset_config(base_dir), sort_keys=False), encoding='utf-8')

    tasks = []
    for sp, rows in manifest_data['splits'].items():
        (base_dir / 'images' / sp).mkdir(parents=True, exist_ok=True)
        (base_dir / 'labels' / sp).mkdir(parents=True, exist_ok=True)
        for rec in rows:
            (base_dir / 'labels' / sp / f"{rec['id']}.txt").write_text(yolo_text(rec), encoding='utf-8')
            tasks.append((f"{cdn}/images/{sp}/{rec['id']}.jpg", base_dir / 'images' / sp / f"{rec['id']}.jpg"))

    def _dl(item):
        url, dst = item
        resp = http.request('GET', url, timeout=45.0)
        if resp.status != 200:
            raise RuntimeError(f'HTTP {resp.status}: {url}')
        dst.write_bytes(resp.data)

    print(f'Downloading {len(tasks)} images via 32 CDN streams...', flush=True)
    with ThreadPoolExecutor(max_workers=32) as pool:
        for fut in as_completed([pool.submit(_dl, t) for t in tasks]):
            fut.result()
    manifest, _ = audit_dataset(base_dir)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('dataset'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--groups', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    manifest = prepare_dataset(args.output, args.source, args.seed, args.groups)
    print(json.dumps(summary(manifest), ensure_ascii=False, indent=2))
    print(manifest['grouping'])
