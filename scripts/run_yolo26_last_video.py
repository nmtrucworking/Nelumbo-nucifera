"""Run or resume all videos with the YOLO26x checkpoint supplied in runs/detect/last."""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.lotus_models import load_registered
from scripts.lotus_video import VideoRunConfig, run_video_pipeline, build_comparison_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', type=Path, help='Existing output directory; skip completed videos.')
    args = parser.parse_args()
    source = ROOT / 'runs/detect/last/yolo26x_lotus_hardneg_v6_crop2048/weights/best.pt'
    out = args.resume.resolve() if args.resume else ROOT / 'runs/video' / datetime.now().strftime('yolo26x_last_2048_fp16_%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'execution.json'
    videos = sorted((ROOT / 'dataset/mp4').glob('*.mp4'))
    if args.resume:
        manifest = json.loads(manifest_path.read_text())
    else:
        shutil.copy2(source, out / 'weights_used.pt')
        manifest = dict(source_weights=str(source), weights_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        precision='fp16', input_size=2048, videos=[str(p) for p in videos], completed=[])
    assert hashlib.sha256((out / 'weights_used.pt').read_bytes()).hexdigest() == manifest['weights_sha256'], 'Snapshot hash mismatch'
    assert manifest['input_size'] == 2048 and manifest['precision'] == 'fp16'
    manifest['status'] = 'running'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print('Output:', out, flush=True)
    model = load_registered('YOLO26x', out / 'weights_used.pt')
    model.overrides['quantize'] = 16
    results = []
    try:
        for video in videos:
            folder = out / video.stem
            metadata = folder / 'metadata.json'
            if metadata.exists():
                meta = json.loads(metadata.read_text())
                assert meta['frames_processed'] == meta['video_info']['frame_count'], 'Incomplete saved video'
                result = {'meta': meta, 'confirmed_counts': meta['confirmed_counts']}
                print('Skip completed:', video.name, flush=True)
            else:
                print('Running:', video.name, flush=True)
                cfg = VideoRunConfig(input_size=2048, device='mps', model_label='YOLO26x last (train 2048)', save_video=True)
                result = run_video_pipeline(model, video, folder, cfg)
            results.append(result)
            counts, speed = build_comparison_tables(results)
            counts.to_csv(out / 'comparison_counts.csv', index=False)
            speed.to_csv(out / 'comparison_speed.csv', index=False)
            manifest['completed'] = [r['meta']['video'] for r in results]
            manifest_path.write_text(json.dumps(manifest, indent=2))
        manifest['status'] = 'complete'
    except KeyboardInterrupt:
        manifest['status'] = 'interrupted'
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
