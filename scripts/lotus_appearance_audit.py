"""Audit real YOLO data and extract exploratory ROI features; never fit on test."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.lotus_dataset import NAMES, audit_dataset, digest

COLOR = [f'{space}_{channel}_{stat}' for space, channels in [('lab', 'Lab'), ('hsv', 'SV')]
         for channel in channels for stat in ('median', 'iqr')]
TEXTURE = ['gray_std', 'gradient_median', 'gradient_p90'] + [f'lbp_{i}' for i in range(10)]
SHAPE = ['bbox_aspect', 'mask_fill', 'circularity', 'solidity']


def roi_features(image, box):
    """Class-independent GrabCut estimate. Mask failures are retained in QC."""
    _, x1, y1, x2, y2 = box
    h, w = image.shape[:2]
    a, b = np.floor([x1, y1]).astype(int)
    c, d = np.ceil([x2, y2]).astype(int)
    pad = max(4, round(.12 * max(c-a, d-b)))
    left, top, right, bottom = max(0, a-pad), max(0, b-pad), min(w, c+pad), min(h, d+pad)
    patch = image[top:bottom, left:right]
    scale = min(1., 256 / max(patch.shape[:2]))
    roi = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sx, sy = roi.shape[1] / patch.shape[1], roi.shape[0] / patch.shape[0]
    ax, by, cx, dy = np.rint([(a-left)*sx, (b-top)*sy, (c-left)*sx, (d-top)*sy]).astype(int)
    mask = np.zeros(roi.shape[:2], np.uint8)
    status = 'ok'
    if min(cx-ax, dy-by) < 12:
        return {'mask_status': 'too_small'}, roi, mask
    try:
        cv2.grabCut(roi, mask, (ax, by, cx-ax, dy-by), np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_RECT)
        mask = np.isin(mask, [1, 3]).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {'mask_status': 'empty'}, roi, mask
        contour = max(contours, key=cv2.contourArea)
        dominance = cv2.contourArea(contour) / max(1., sum(cv2.contourArea(c) for c in contours))
        mask[:] = 0
        cv2.drawContours(mask, [contour], -1, 1, -1)
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        fill = mask.sum() / max(1, (cx-ax)*(dy-by))
        if not .15 <= fill <= 1.05 or dominance < .8:
            status = 'review_mask'
        inner = cv2.erode(mask, np.ones((3, 3), np.uint8)).astype(bool)
        if inner.sum() < 32:
            return {'mask_status': 'too_small_mask'}, roi, mask
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        values = {'bbox_aspect': max(x2-x1, y2-y1) / min(x2-x1, y2-y1),
                  'mask_fill': float(fill), 'circularity': 4*np.pi*area/max(1., perimeter**2),
                  'solidity': area/max(1., cv2.contourArea(cv2.convexHull(contour))),
                  'mask_dominance': dominance, 'mask_status': status}
        # Hue is circular and omitted; no class-specific thresholds or whitening.
        for space, channels, indices, arr in [('lab', 'Lab', (0,1,2), lab), ('hsv', 'SV', (1,2), hsv)]:
            for channel, index in zip(channels, indices):
                data = arr[:, :, index][inner].astype(float)/255
                values[f'{space}_{channel}_median'] = np.median(data)
                values[f'{space}_{channel}_iqr'] = np.quantile(data, .75)-np.quantile(data, .25)
        # Texture is measured on a common 96-pixel canvas, in eroded foreground only.
        gray = cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (96, 96), interpolation=cv2.INTER_AREA)
        valid = cv2.erode(cv2.resize(mask, (96,96), interpolation=cv2.INTER_NEAREST), np.ones((5,5), np.uint8)).astype(bool)
        if valid.sum() < 32:
            values['mask_status'] = 'too_small_texture'
            return values, roi, mask
        from skimage.feature import local_binary_pattern
        lbp = local_binary_pattern(gray, 8, 1, method='uniform')
        histogram = np.bincount(lbp[valid].astype(int), minlength=10).astype(float)
        histogram /= histogram.sum()
        values.update({f'lbp_{i}': v for i, v in enumerate(histogram)})
        g = gray.astype(np.float32)/255
        gradient = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        values.update(gray_std=g[valid].std(), gradient_median=np.median(gradient[valid]), gradient_p90=np.quantile(gradient[valid], .9))
        return values, roi, mask
    except cv2.error:
        return {'mask_status': 'grabcut_failed'}, roi, mask


def run(data, output, source=None):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    data, output = Path(data).resolve(), Path(output).resolve()
    if (data / 'complete_manifest.json').is_file():
        from scripts.lotus_complete_dataset import load_standard_dataset
        _, fingerprint, manifest = load_standard_dataset(data)
    else:
        manifest, fingerprint = audit_dataset(data)
    output.mkdir(parents=True, exist_ok=True)
    (output/'mask_preview').mkdir(exist_ok=True)
    counts, objects, hashes, source_errors = [], [], [], []
    # audit_dataset checks bytes, labels, exact hashes and group separation for ALL splits.
    # Test annotations contribute counts only; no test pixels/features/probe scores are read.
    for split, records in manifest['splits'].items():
        counter = Counter(int(b[0]) for r in records for b in r['boxes'])
        counts.append({'split':split, 'images':len(records), 'objects':sum(counter.values()),
                       'multi_images':sum(len(r['boxes'])>1 for r in records),
                       **{name:counter[i] for i,name in enumerate(NAMES)}})
        for record in records:
            if source:
                original = Path(source)/record['source']
                for p, key in [(original, 'sha256'), (original.with_suffix('.json'), 'annotation_sha256')]:
                    if not p.is_file() or digest(p) != record[key]:
                        source_errors.append(str(p))
            if split == 'test':
                continue
            path = data / record['image'] if 'image' in record else data/'images'/split/(record['id']+'.jpg')
            image = cv2.imread(str(path))
            if image is None or image.shape[1::-1] != (record['width'], record['height']):
                raise ValueError(f'Unreadable image/wrong dimensions: {path}')
            with Image.open(path) as pil:
                hashes.append((split, record['id'], imagehash.phash(pil)))
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            for index, box in enumerate(record['boxes']):
                cid,x1,y1,x2,y2 = box
                object_id = f"{record['id']}_{index:03d}"
                features, roi, mask = roi_features(image, box)
                edge = x1 <= 1 or y1 <= 1 or x2 >= record['width']-1 or y2 >= record['height']-1
                overlay = roi.copy()
                contours,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, (0,255,0), 1)
                if not cv2.imwrite(str(output/'mask_preview'/f'{object_id}.jpg'), np.hstack([roi,overlay])):
                    raise OSError(object_id)
                objects.append({'split':split, 'image_id':record['id'], 'source':record['source'],
                                'group':record['group'], 'object_id':object_id, 'class_id':int(cid),
                                'class_name':NAMES[int(cid)], 'bbox_min_px_1024':min(x2-x1,y2-y1)*1024/record['width'],
                                'bbox_area_fraction':(x2-x1)*(y2-y1)/(record['width']*record['height']),
                                'touches_edge':edge, 'image_laplacian_variance':cv2.Laplacian(gray,cv2.CV_64F).var(), **features})
        print(f'Audited {split}: {len(records)} images', flush=True)
    if source_errors:
        raise ValueError(f'Source differs from export; regenerate dataset: {source_errors[:10]}')
    features = pd.DataFrame(objects)
    features.to_csv(output/'roi_features.csv', index=False)
    pd.DataFrame(counts).to_csv(output/'split_counts.csv', index=False)
    near = []
    for i,(s,a,ha) in enumerate(hashes):
        for t,b,hb in hashes[i+1:]:
            if s != t and ha-hb <= 6:
                near.append({'split_a':s,'id_a':a,'split_b':t,'id_b':b,'phash_distance':ha-hb})
    pd.DataFrame(near, columns=['split_a','id_a','split_b','id_b','phash_distance']).to_csv(output/'near_duplicate_candidates.csv',index=False)
    coverage = features.assign(accepted=features.mask_status.eq('ok')).groupby(['split','class_name']).agg(total=('object_id','size'),accepted=('accepted','sum'),edge_boxes=('touches_edge','sum'))
    coverage.to_csv(output/'feature_coverage.csv')
    features[['object_id','mask_status']].assign(accepted='',note='').to_csv(output/'mask_review_template.csv',index=False)
    usable = features[features.mask_status.eq('ok')].dropna(subset=COLOR+TEXTURE+SHAPE)
    train, val = usable.query("split == 'train'"), usable.query("split == 'val'")
    if set(train.class_id) != {0,1,2} or set(val.class_id) != {0,1,2}:
        raise ValueError('Feature QC removed a class; review masks before probing')
    scores, reports = [], {}
    for name, columns in [('dummy',[]),('color',COLOR),('texture',TEXTURE),('shape',SHAPE),('combined',COLOR+TEXTURE+SHAPE)]:
        xtrain = train[columns] if columns else np.zeros((len(train),1))
        xval = val[columns] if columns else np.zeros((len(val),1))
        estimator = (make_pipeline(StandardScaler(), LogisticRegression(C=1., class_weight='balanced', max_iter=2000, random_state=42))
                     if columns else DummyClassifier(strategy='most_frequent'))
        estimator.fit(xtrain,train.class_id)
        predicted = estimator.predict(xval)
        scores.append({'probe':name,'train_n':len(train),'val_n':len(val),
                       'balanced_accuracy':balanced_accuracy_score(val.class_id,predicted),
                       'macro_f1':f1_score(val.class_id,predicted,labels=[0,1,2],average='macro')})
        reports[name] = {'confusion_matrix':confusion_matrix(val.class_id,predicted,labels=[0,1,2]).tolist(),
                         'classification_report':classification_report(val.class_id,predicted,labels=[0,1,2],target_names=NAMES,output_dict=True,zero_division=0)}
    pd.DataFrame(scores).to_csv(output/'probe_scores.csv',index=False)
    (output/'probe_details.json').write_text(json.dumps(reports,indent=2))
    features.query("split == 'train'").groupby('class_name')[COLOR+TEXTURE+SHAPE].median().to_csv(output/'train_feature_medians.csv')
    summary = {'dataset_fingerprint':fingerprint,'grouping':manifest['grouping'],'counts':counts,
               'source_hashes_verified':source is not None,'test_features_read':False,
               'near_duplicate_candidates':len(near),'edge_boxes_train_val':int(features.touches_edge.sum()),
               'bbox_min_px_1024_quantiles':features.bbox_min_px_1024.quantile([0,.05,.5,.95,1]).to_dict(),
               'feature_qc':'provisional automatic masks; inspect previews before interpreting probes',
               'probes':scores}
    (output/'audit.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('yolo_dataset_rebalanced2048_colorpreserve'))
    parser.add_argument('--output',type=Path,default=Path('reports/appearance_v7'))
    parser.add_argument('--source',type=Path,help='Optional processed source tree to verify against manifest')
    args = parser.parse_args()
    run(args.data,args.output,args.source)
