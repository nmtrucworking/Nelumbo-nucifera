#!/usr/bin/env python3
import argparse
import csv
import hashlib
import struct
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageOps

parser = argparse.ArgumentParser(description='Find exact decoded RGB pixel duplicates.')
parser.add_argument('--dataset', type=Path, default=Path('dataset'))
parser.add_argument('--report', type=Path, default=Path('reports/pixel_duplicates.csv'))
parser.add_argument('--delete', action='store_true', help='Delete same-class duplicates after scan')
args = parser.parse_args()
root = args.dataset.resolve()
if not root.is_dir():
    parser.error(f'Dataset not found: {root}')

classes = {'immature', 'mature', 'overripe'}
exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}

def pixel_hash(path):
    with Image.open(path) as source:
        if getattr(source, 'n_frames', 1) != 1:
            raise ValueError('Multi-frame image not supported')
        image = ImageOps.exif_transpose(source).convert('RGB')
        h = hashlib.sha256(struct.pack('>II', *image.size))
        h.update(image.tobytes())
        return h.hexdigest()

def label(path):
    relative = path.relative_to(root)
    return relative.parts[0] if len(relative.parts) > 1 else '(unclassified)'

paths = sorted(p for p in root.rglob('*') if p.is_file() and not p.is_symlink()
               and p.suffix.lower() in exts and not any(x.startswith('.') for x in p.relative_to(root).parts))
groups = defaultdict(list)
errors = []
for path in paths:
    try:
        groups[pixel_hash(path)].append(path)
    except Exception as exc:
        errors.append((path, str(exc)))

report = args.report.resolve()
report.parent.mkdir(parents=True, exist_ok=True)
rows, pending = [], []
duplicate_groups = conflicts = 0
for digest, members in groups.items():
    if len(members) < 2:
        continue
    duplicate_groups += 1
    labels = {label(p) for p in members}
    if len(labels) != 1 or not labels <= classes:
        conflicts += 1
        print('\nREVIEW (mixed/unknown class):')
        for p in members:
            print(' ', p.relative_to(root))
            rows.append([digest, 'REVIEW', label(p), str(p.relative_to(root)), ''])
        continue
    keep = members[0]
    print(f'\nKEEP: {keep.relative_to(root)}')
    rows.append([digest, 'KEEP', label(keep), str(keep.relative_to(root)), str(keep.relative_to(root))])
    for p in members[1:]:
        print(f'  DUPLICATE: {p.relative_to(root)}')
        rows.append([digest, 'DELETE_CANDIDATE', label(p), str(p.relative_to(root)), str(keep.relative_to(root))])
        pending.append((digest, keep, p))

for p, error in errors:
    print(f'ERROR: {p}: {error}')
    rows.append(['', 'ERROR', label(p), str(p.relative_to(root)), error])
with report.open('w', newline='', encoding='utf-8-sig') as file:
    writer = csv.writer(file)
    writer.writerow(['pixel_sha256', 'action', 'class', 'path', 'keep_path_or_error'])
    writer.writerows(rows)

print(f'\nImages found: {len(paths)}')
print(f'Images decoded: {len(paths) - len(errors)}')
print(f'Unique pixel hashes: {len(groups)}')
print(f'Duplicate groups: {duplicate_groups}')
print(f'Redundant images across all groups: {len(paths) - len(errors) - len(groups)}')
print(f'Same-class deletion candidates: {len(pending)}')
print(f'Groups requiring manual review: {conflicts}')
print(f'Decode errors: {len(errors)}')
print(f'Report: {report}')
if not args.delete:
    print('DRY RUN: no images deleted.')
elif errors:
    raise SystemExit('Deletion blocked: resolve decode errors first.')
else:
    # Recheck both files before each deletion. Do not delete label files.
    deleted = 0
    for digest, keep, path in pending:
        if keep.is_symlink() or path.is_symlink() or pixel_hash(keep) != digest or pixel_hash(path) != digest:
            raise SystemExit(f'Image changed since scan; stopped: {path}. Deleted so far: {deleted}')
        path.unlink()
        deleted += 1
    print(f'Deleted: {deleted}')
