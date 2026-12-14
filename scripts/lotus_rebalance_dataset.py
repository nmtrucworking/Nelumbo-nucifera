"""Redistribute reviewed real multi-seed images; freeze the legacy benchmark.

This deliberately retires the external-test contract for the NEW export only.
Single-seed images keep their old membership. Former train/val multi images go
into new train (never into evaluation after annotation-aware train cropping).
"""
from pathlib import Path
from collections import Counter
import copy
import csv
import json
import random
import shutil
import tempfile

import numpy as np
import yaml

from scripts.lotus_dataset import audit_dataset, signature, dataset_config, REBALANCED_POLICY


def choose_splits(manifest, quotas=(54,12,11), seed=42):
    records=[dict(r,legacy_split=s) for s,rows in manifest['splits'].items() for r in rows]
    multi=[r for r in records if len(r['boxes'])>=2]
    if len(multi)!=sum(quotas):
        raise ValueError(f'Multi-image quotas {quotas} do not match {len(multi)} annotated images')
    # Existing groups must remain indivisible; current reviewed manifest has 621 singleton groups.
    if len({r['group'] for r in records})!=len(records):
        raise ValueError('Non-singleton capture groups require group-aware quota allocation')
    fixed=[r for r in multi if r['legacy_split']!='test']
    pool=[r for r in multi if r['legacy_split']=='test']
    if len(fixed)>quotas[0]:raise ValueError('Train quota smaller than fixed former train/val multi images')
    def features(row):
        cls=Counter(row['classes']);n=len(row['boxes'])
        return np.array([cls[c] for c in range(3)]+[int(n<=4),int(5<=n<=12),int(n>=13),int(Path(row['source']).name in IMPURITY_NAMES)],dtype=float)
    # Reuse audited scene labels for stratification only, not for model input.
    from scripts.lotus_test_subsets import TEST_IMPURITY_IMAGES
    IMPURITY_NAMES=TEST_IMPURITY_IMAGES
    f={r['id']:features(r) for r in multi}
    total=sum(f.values());targets=np.outer(np.array(quotas)/len(multi),total)
    rng=random.Random(seed);best=None
    for _ in range(2000):
        order=pool.copy();rng.shuffle(order)
        train_n=quotas[0]-len(fixed)
        parts=[fixed+order[:train_n],order[train_n:train_n+quotas[1]],order[train_n+quotas[1]:]]
        sums=np.array([sum((f[r['id']] for r in part),np.zeros(7)) for part in parts])
        score=float(np.sum((sums-targets)**2/np.maximum(targets,1)))
        score+=1000*sum(np.count_nonzero(row[:3]==0) for row in sums)
        if best is None or score<best[0]:best=(score,parts)
    owners={r['id']:s for s,part in zip(('train','val','test'),best[1]) for r in part}
    splits={s:[] for s in ('train','val','test')}
    changes=[]
    for r in records:
        s=owners[r['id']] if len(r['boxes'])>=2 else r['legacy_split']
        old=r.pop('legacy_split')
        changes.append(dict(id=r['id'],source=r['source'],boxes=len(r['boxes']),legacy_split=old,new_split=s))
        splits[s].append(r)
    for rows in splits.values():rows.sort(key=lambda r:r['source'])
    return splits,changes


def prepare_rebalanced_base(source=Path('yolo_dataset_v3_crop2048'),output=Path('yolo_dataset_rebalanced_base2048')):
    source,output=Path(source).resolve(),Path(output).resolve()
    old,old_fp=audit_dataset(source)
    splits,changes=choose_splits(copy.deepcopy(old))
    result=dict(policy=REBALANCED_POLICY,seed=42,val_fraction=None,names=old['names'],
                source_fingerprint=old['source_fingerprint'],grouping=old['grouping'],splits=splits,skipped=old.get('skipped',[]),
                redistribution=dict(legacy_fingerprint=old_fp,multi_quotas=dict(train=54,val=12,test=11),
                                    singles='old split retained',benchmark_status='New split; not directly comparable to old external-test scores. Historical test images were previously evaluated.',
                                    group_limit='Exact pixel groups only; independent specimen/capture metadata unavailable.'),
                source_locations=changes)
    if output.exists():
        existing,_=audit_dataset(output)
        if existing!=result:raise ValueError('Rebalanced export changed; use a NEW output path')
        return existing
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.lotus-rebalanced-',dir=output.parent))
    try:
        previous={r['id']:s for s,rows in old['splits'].items() for r in rows}
        for split,rows in splits.items():
            for folder,suffix in [('images','.jpg'),('labels','.txt')]:
                (stage/folder/split).mkdir(parents=True,exist_ok=True)
                for row in rows:
                    name=row['id']+suffix
                    shutil.copy2(source/folder/previous[row['id']]/name,stage/folder/split/name)
        (stage/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        (stage/'data.yaml').write_text(yaml.safe_dump(dataset_config(output),sort_keys=False))
        with (stage/'redistribution.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(changes[0]));writer.writeheader();writer.writerows(changes)
        audit_dataset(stage)
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True);raise
    for split,rows in splits.items():print(split,len(rows),'real images;',sum(len(r['boxes'])>=2 for r in rows),'multi-seed',flush=True)
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    prepare_rebalanced_base(args.source,args.output)
