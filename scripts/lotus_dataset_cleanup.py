"""Inventory registered datasets; remove only Git-preserved exports and exact copies.

Run from the repository root: python -m scripts.lotus_dataset_cleanup [--apply].
All safety checks finish before deletion. Original images, annotations, splits,
processed data, checkpoints and experiment evaluation snapshots are untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def disposable(path: Path) -> bool:
    return path.name == '.DS_Store' or path.suffix == '.cache'


def files(directory: Path) -> list[Path]:
    result = []
    for path in sorted(directory.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Refusing symlink: {path}')
        if path.is_file() and not disposable(path):
            result.append(path)
    return result


def exact_copy(copy: Path, canonical: Path) -> int:
    if not canonical.is_dir() or canonical.is_symlink():
        raise ValueError(f'Missing/unsafe canonical dataset: {canonical}')
    left = {p.relative_to(copy): p for p in files(copy)}
    right = {p.relative_to(canonical): p for p in files(canonical)}
    if left.keys() != right.keys():
        raise ValueError(f'Duplicate file inventory differs: {copy}')
    for rel, path in left.items():
        if path.read_bytes() != right[rel].read_bytes():
            raise ValueError(f'Duplicate content differs: {path}')
    return len(left)


def verify_retired(directory: Path, root: Path, committed: dict[str, str]) -> int:
    paths = files(directory)
    for path in paths:
        rel = path.relative_to(root).as_posix()
        content = path.read_bytes()
        blob = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
        if committed.get(rel) != blob:
            raise ValueError(f'Not preserved identically in Git HEAD: {rel}')
    return len(paths)


def build_plan(root: Path, registry: dict) -> dict:
    root = root.resolve()
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    tree = subprocess.check_output(['git', '-C', str(root), 'ls-tree', '-rz', 'HEAD'])
    committed = {}
    for entry in tree.split(b'\0'):
        if entry:
            meta, name = entry.split(b'\t', 1)
            mode, kind, blob = meta.decode().split()
            if kind == 'blob' and mode in ('100644', '100755'):
                committed[name.decode()] = blob
    inventory, removals = [], []
    for item in registry['datasets']:
        relative = Path(item['path'])
        directory = root / relative
        if relative.is_absolute() or '..' in relative.parts or relative == Path('.'):
            raise ValueError(f'Unsafe registered path: {relative}')
        if directory.is_symlink() or any(p.is_symlink() for p in directory.parents if p != root.parent):
            raise ValueError(f'Refusing symlink path: {directory}')
        row = dict(item, exists=directory.is_dir())
        if row['exists']:
            all_files = [p for p in directory.rglob('*') if p.is_file()]
            row.update(files=len(all_files), bytes=sum(p.stat().st_size for p in all_files),
                       images=sum(p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff', '.bmp'} for p in all_files))
            for name in ('manifest.json', 'synthesis_manifest.json'):
                manifest = directory / name
                if manifest.is_file():
                    data = json.loads(manifest.read_text())
                    row.update(policy=data.get('policy'),
                               splits={k: len(v) for k, v in data.get('splits', {}).items()})
            if item['role'] == 'retired':
                count = verify_retired(directory, root, committed)
                removals.append(dict(path=item['path'], reason='identical_to_git_commit', verified_files=count, bytes=row['bytes']))
            elif item['role'] == 'duplicate_bundle':
                allowed = set(item['copies'])
                for child in directory.iterdir():
                    if child.name not in allowed and not (child.is_file() and disposable(child)):
                        raise ValueError(f'Unexpected bundle content: {child}')
                verified = {}
                for name in sorted(allowed):
                    child = directory / name
                    if not child.is_dir() or child.is_symlink():
                        raise ValueError(f'Missing/unsafe duplicate: {child}')
                    verified[name] = exact_copy(child, root / name)
                removals.append(dict(path=item['path'], reason='byte_identical_to_canonical', copies=verified, bytes=row['bytes']))
        inventory.append(row)
    return dict(created_at=datetime.now(timezone.utc).isoformat(), git_commit=commit,
                inventory=inventory, removals=removals,
                removable_bytes=sum(r['bytes'] for r in removals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Delete only after every safety check passes')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    registry = json.loads((root / 'dataset_registry.json').read_text())
    plan = build_plan(root, registry)
    report = root / 'reports' / ('dataset_cleanup.json' if args.apply else 'dataset_inventory.json')
    report.parent.mkdir(exist_ok=True)
    # Keep the original cleanup evidence if the command is run again after completion.
    if args.apply and not plan['removals'] and report.exists():
        print('No retired datasets or duplicate bundles remain.')
        return
    plan['applied'] = False
    report.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
    if args.apply:
        for item in plan['removals']:
            shutil.rmtree(root / item['path'])
        plan['applied'] = True
        report.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
    for item in plan['removals']:
        print(f"{'Removed' if args.apply else 'Would remove'}: {item['path']} ({item['bytes'] / 1024**3:.3f} GiB)")
    print(f"Total: {plan['removable_bytes'] / 1024**3:.3f} GiB; report: {report.relative_to(root)}")


if __name__ == '__main__':
    main()
