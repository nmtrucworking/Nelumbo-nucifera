"""Fast checkpoint delivery without importing torch, profiling or inference."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
import zipfile


def file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def export_checkpoint_bundle(run_dir, out_dir):
    run=Path(run_dir).resolve();out=Path(out_dir).resolve()
    weights=run/'weights/best.pt'
    if not weights.is_file():raise FileNotFoundError(weights)
    contract=json.loads((run/'experiment.json').read_text())
    if contract.get('completed') is not True:raise ValueError('Training contract is not completed')
    files=[weights]+sorted(p for p in run.iterdir() if p.is_file() and p.suffix in ('.json','.csv','.yaml'))
    if any(p.is_symlink() for p in files):raise ValueError('Unexpected symlink in checkpoint bundle')
    out.mkdir(parents=True,exist_ok=True)
    target=out/f'{run.name}_checkpoint_{datetime.now():%Y%m%d_%H%M%S_%f}.zip'
    partial=target.with_suffix('.zip.part')
    selection=run/'validation_selection.json'
    decision=json.loads(selection.read_text()) if selection.is_file() else {}
    manifest=dict(run=run.name,weights_sha256=file_sha256(weights),
                  dataset_fingerprint=contract.get('dataset_fingerprint'),
                  model_selection=decision.get('decision','not_reviewed'),
                  promoted=decision.get('promote_candidate') is True,
                  purpose='checkpoint backup; does not select or promote a model',files=[])
    try:
        with zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_STORED) as z:
            for i,p in enumerate(files,1):
                relative=p.relative_to(run).as_posix()
                print(f'[ZIP {i}/{len(files)}] {relative} ({p.stat().st_size/1024**2:.2f} MB)',flush=True)
                z.write(p,run.name+'/'+relative)
                manifest['files'].append(dict(path=relative,sha256=file_sha256(p),bytes=p.stat().st_size))
            z.writestr('bundle_manifest.json',json.dumps(manifest,indent=2))
        partial.rename(target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    print(f'ZIP local hoàn tất: {target} ({target.stat().st_size/1024**2:.2f} MB). Chưa chép Drive.',flush=True)
    return target


def backup_bundle_to_drive(bundle, directory):
    source=Path(bundle);folder=Path(directory)
    if not source.is_file():raise FileNotFoundError(source)
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/source.name;partial=target.with_suffix('.zip.part')
    if target.exists():
        if file_sha256(source)==file_sha256(target):return target
        raise FileExistsError(target)
    total=source.stat().st_size;written=0
    with source.open('rb') as src,partial.open('wb') as dst:
        for chunk in iter(lambda:src.read(4*1024*1024),b''):
            dst.write(chunk);dst.flush();written+=len(chunk)
            print(f'[Drive] {written/1024**2:.1f}/{total/1024**2:.1f} MB',flush=True)
    print('[Drive] Đối chiếu SHA256...',flush=True)
    if file_sha256(source)!=file_sha256(partial):raise ValueError('Drive backup checksum mismatch; local ZIP retained')
    partial.rename(target)
    print('Drive backup verified:',target,flush=True)
    return target
