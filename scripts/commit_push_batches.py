"""Commit all Git-visible changes in bounded logical batches, push after each.

Default: print the exact batch summary without changing Git. Run --apply from
Terminal to execute. Honors .gitignore, preserves branch history, no force push.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STANDARD = 'yolo_dataset_rebalanced2048_colorpreserve'
CAP = 200 * 1024**2


def git(*args, capture=True, check=True):
    result = subprocess.run(['git', '-C', str(ROOT), '-c', 'diff.renames=false', *args],
                            stdout=subprocess.PIPE if capture else None,
                            stderr=subprocess.PIPE if capture else None, check=False)
    if check and result.returncode:
        raise RuntimeError(result.stderr.decode(errors='replace').strip() if capture else f'git {args[0]} failed')
    return result


def plan():
    if git('diff', '--cached', '--name-only').stdout.strip():
        raise RuntimeError('Index already contains staged changes. Finish or unstage them before this script runs.')
    raw = git('status', '--porcelain=v1', '-z', '--untracked-files=all').stdout
    categories = defaultdict(list)
    entries = [r for r in raw.split(b'\0') if r]
    for entry in entries:
        state = entry[:2].decode()
        if 'R' in state or 'C' in state:
            raise RuntimeError('Pre-staged rename/copy needs manual handling')
        name = entry[3:].decode('utf-8', errors='surrogateescape')
        path = ROOT / name
        size = path.stat().st_size if path.is_file() else 0
        if size >= 95 * 1024**2:
            raise RuntimeError(f'File exceeds normal GitHub upload size: {name}')
        if state.strip() == 'D':
            category = 'retire obsolete datasets and removed files'
        elif name.startswith(STANDARD + '/images/'):
            category = 'add frozen colorpreserve images'
        elif name.startswith(STANDARD + '/'):
            category = 'add standard labels and frozen provenance'
        elif name.startswith('runs/'):
            category = 'import verified training run artifacts'
        else:
            category = 'update frozen dataset pipeline notebooks tests and docs'
        categories[category].append((name, size))
    order = ['add frozen colorpreserve images', 'add standard labels and frozen provenance',
             'update frozen dataset pipeline notebooks tests and docs',
             'import verified training run artifacts', 'retire obsolete datasets and removed files']
    batches = []
    for category in order:
        chunk, count = [], 0
        for name, size in sorted(categories[category]):
            if chunk and count + size > CAP:
                batches.append(dict(category=category, files=chunk, bytes=count));chunk=[];count=0
            chunk.append(name);count+=size
        if chunk:batches.append(dict(category=category, files=chunk, bytes=count))
    numbers=defaultdict(int)
    totals={c:sum(b['category']==c for b in batches) for c in order}
    for batch in batches:
        category=batch['category'];numbers[category]+=1
        batch['message'] = ('data: ' if category.startswith(('add','import','retire')) else 'refactor: ') + category
        if totals[category]>1:batch['message']+=f" ({numbers[category]}/{totals[category]})"
    assert sum(len(b['files']) for b in batches)==len(entries)
    assert all(b['bytes']<=CAP for b in batches)
    return batches


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    branch=git('branch','--show-current').stdout.decode().strip()
    if not branch:raise RuntimeError('Detached HEAD: select a branch before committing')
    batches=plan()
    print(f'Branch: {branch}; {len(batches)} commits; maximum 200 MiB of file contents per commit',flush=True)
    for i,batch in enumerate(batches,1):
        print(f"{i:02d}. {batch['message']} | {len(batch['files'])} paths | {batch['bytes']/1024**2:.1f} MiB",flush=True)
    if not args.apply:
        print('Plan only. Execute with --apply to commit and push each batch.',flush=True)
        return
    git('fetch','origin',branch,capture=False)
    if git('merge-base','--is-ancestor',f'origin/{branch}','HEAD',check=False).returncode:
        raise RuntimeError('Remote branch has new commits. Synchronize the branch before running; no force push will be attempted.')
    # Resume a previous interrupted push before creating further commits.
    if git('rev-list','--count',f'origin/{branch}..HEAD').stdout.strip()!=b'0':
        git('push','origin',f'HEAD:refs/heads/{branch}',capture=False)
    for i,batch in enumerate(batches,1):
        for start in range(0,len(batch['files']),200):
            git('add','-A','--',*batch['files'][start:start+200])
        git('commit','--quiet','-m',batch['message'])
        commit=git('rev-parse','--short','HEAD').stdout.decode().strip()
        print(f'Committed {i}/{len(batches)}: {commit}',flush=True)
        git('push','origin',f'HEAD:refs/heads/{branch}',capture=False)
        print(f'Pushed {i}/{len(batches)}: {commit}',flush=True)
    remaining=git('status','--porcelain=v1','--untracked-files=all').stdout
    if remaining.strip():raise RuntimeError('Other changes appeared while running; review git status before another run')
    if git('rev-parse','HEAD').stdout!=git('rev-parse',f'origin/{branch}').stdout:
        raise RuntimeError('Local and remote heads differ after push')
    print('All batches pushed; working tree clean and remote synchronized.',flush=True)


if __name__=='__main__':
    try:main()
    except (RuntimeError,OSError) as error:
        print(f'Stopped: {error}',file=sys.stderr);sys.exit(1)
