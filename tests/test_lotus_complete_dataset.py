"""Complete export must group real pairs and isolate augmentation provenance."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.lotus_dataset import NAMES, digest, prepare_dataset, signature
from scripts.lotus_complete_dataset import prepare_complete_dataset, audit_complete_dataset, load_standard_dataset


class CompleteDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        source = self.root / 'source'
        for cid, name in enumerate(NAMES):
            for i in range(4):
                self.image(source/name/f'{i}.png', (cid*70+i*13, 30+i*19, 90+cid*8), [[cid,2,2,12,12]])
        self.image(source/'test/multi.png', (250,190,25), [[0,1,1,6,6],[1,8,8,14,14]])
        self.base = self.root / 'base'
        self.manifest = prepare_dataset(self.base, source)
        self.output = self.root / 'complete'

    def image(self,path,color,boxes):
        path.parent.mkdir(parents=True,exist_ok=True)
        Image.new('RGB',(16,16),color).save(path)
        path.with_suffix('.json').write_text(json.dumps(dict(sha256=digest(path),width=16,height=16,boxes=boxes)))

    def pool(self,base,split,**kwargs):
        self.assertIn(split, ('train','val'))
        sid=self.manifest['splits'][split][0]['id']
        return [dict(class_id=0,source_id=sid)], []

    def scene(self,by_class,backgrounds,size,rng,regime,scale_range,**kwargs):
        sid=by_class[0][0]['source_id']
        return np.random.default_rng(rng.getrandbits(64)).integers(0,255,(size,size,3),dtype=np.uint8), [[0,1,1,6,6],[0,8,8,14,14]], {}, dict(
            instances=[dict(source_id=sid),dict(source_id=sid)],background_source_id='fallback_gray',lighting_regime='source_color',photometry_policy='source_color_identity_v1',wb_bgr=[1.0,1.0,1.0],sensor_downscale=1.0)

    def build(self):
        with patch('scripts.lotus_complete_dataset.synthesis.prepare_synthesis_pool',side_effect=self.pool) as pools, patch('scripts.lotus_complete_dataset.synthesis._synthesize_scene',side_effect=self.scene):
            result=prepare_complete_dataset(self.base,self.output,1,1,size=16,workers=1)
            self.assertEqual([c.args[1] for c in pools.call_args_list], ['train','val'])
            return result

    def test_groups_real_pairs_and_audits_split_isolation(self):
        data=self.build()
        self.assertTrue((self.output/'images/test/real_multi').is_dir())
        self.assertEqual(sum(r['kind']=='synthetic_multi' for rows in data['splits'].values() for r in rows),2)
        self.assertEqual(data['splits']['test'][0]['boxes'],self.manifest['splits']['test'][0]['boxes'])
        self.assertTrue((self.base/'images/test'/f"{self.manifest['splits']['test'][0]['id']}.jpg").is_file())
        self.assertEqual(audit_complete_dataset(self.output,self.base)[1],data['synthesis_fingerprint'])

    def test_changed_label_is_rejected(self):
        data=self.build()
        (self.output/data['splits']['train'][0]['label']).write_text('0 0.5 0.5 0.2 0.2\n')
        with self.assertRaisesRegex(ValueError,'hash changed'):
            audit_complete_dataset(self.output,self.base)

    def test_frozen_reader_needs_no_source_or_intermediate_dataset(self):
        import shutil
        data=self.build()
        shutil.rmtree(self.base)
        shutil.rmtree(self.root/'source')
        before={p.relative_to(self.output):p.stat().st_size for p in self.output.rglob('*') if p.is_file()}
        loaded, fingerprint, real=load_standard_dataset(self.output)
        self.assertEqual(fingerprint,data['synthesis_fingerprint'])
        self.assertEqual(sum(len(rs) for rs in real['splits'].values()),13)
        self.assertTrue(all((self.output/r['image']).is_file() for rows in real['splits'].values() for r in rows))
        self.assertEqual(before,{p.relative_to(self.output):p.stat().st_size for p in self.output.rglob('*') if p.is_file()})

    def test_frozen_stamp_mismatch_blocks_reader(self):
        self.build()
        (self.output/'STANDARD.json').write_text(json.dumps({'fingerprint':'wrong'}))
        with self.assertRaisesRegex(ValueError,'Frozen standard fingerprint'):
            load_standard_dataset(self.output)

    def test_drive_empty_downloads_once_then_cache_restores_without_network(self):
        import shutil
        from scripts.lotus_complete_dataset import ensure_standard_dataset
        data=self.build()
        known=self.root/'known'
        self.output.rename(known)
        cache=self.root/'drive-cache'
        def download(output,expected):
            self.assertEqual(expected,data['synthesis_fingerprint'])
            shutil.copytree(known,output)
            return data
        with patch('scripts.lotus_complete_dataset._download_standard_dataset',side_effect=download) as fetch:
            ensure_standard_dataset(self.output,cache,data['synthesis_fingerprint'])
            self.assertEqual(fetch.call_count,1)
        self.assertEqual(len(list(cache.glob('*.tar'))),1)
        shutil.rmtree(self.output)
        with patch('scripts.lotus_complete_dataset._download_standard_dataset',side_effect=AssertionError('Network must not be called')):
            restored=ensure_standard_dataset(self.output,cache,data['synthesis_fingerprint'])
        self.assertEqual(restored['synthesis_fingerprint'],data['synthesis_fingerprint'])
        self.assertEqual(audit_complete_dataset(self.output)[1],data['synthesis_fingerprint'])

    def test_drive_cache_path_traversal_rejected(self):
        import io,tarfile
        from scripts.lotus_complete_dataset import _restore_standard_cache
        archive=self.root/'unsafe.tar'
        with tarfile.open(archive,'w:') as handle:
            member=tarfile.TarInfo('../escape');member.size=3
            handle.addfile(member,io.BytesIO(b'bad'))
        with self.assertRaisesRegex(ValueError,'Unsafe'):
            _restore_standard_cache(archive,self.output,'irrelevant')
        self.assertFalse((self.root/'escape').exists())
        self.assertFalse(self.output.exists())

    def test_wrong_drive_fingerprint_rejected_without_installing_dataset(self):
        import shutil
        from scripts.lotus_complete_dataset import _save_standard_cache,_restore_standard_cache
        self.build()
        archive=self.root/'wrong.tar'
        _save_standard_cache(self.output,archive)
        shutil.rmtree(self.output)
        with self.assertRaisesRegex(ValueError,'fingerprint mismatch'):
            _restore_standard_cache(archive,self.output,'wrong')
        self.assertFalse(self.output.exists())

    def test_drive_write_failure_keeps_verified_runtime_dataset(self):
        from scripts.lotus_complete_dataset import ensure_standard_dataset
        data=self.build()
        with patch('scripts.lotus_complete_dataset._save_standard_cache',side_effect=OSError('Drive disconnected')):
            result=ensure_standard_dataset(self.output,self.root/'drive',data['synthesis_fingerprint'])
        self.assertEqual(result['synthesis_fingerprint'],data['synthesis_fingerprint'])
        audit_complete_dataset(self.output)

    def test_partial_directory_without_manifest_restores_from_drive(self):
        import shutil
        from scripts.lotus_complete_dataset import ensure_standard_dataset
        data=self.build();cache=self.root/'drive-cache'
        ensure_standard_dataset(self.output,cache,data['synthesis_fingerprint'])
        (self.output/'complete_manifest.json').unlink()
        (self.output/data['splits']['train'][0]['image']).unlink()
        with patch('scripts.lotus_complete_dataset._download_standard_dataset',side_effect=AssertionError('Drive cache should repair local data')):
            restored=ensure_standard_dataset(self.output,cache,data['synthesis_fingerprint'])
        self.assertEqual(restored['synthesis_fingerprint'],data['synthesis_fingerprint'])
        audit_complete_dataset(self.output)
        self.assertFalse(list(self.root.glob('.*-repair-*')))

    def test_partial_download_reuses_verified_images_and_installs_atomically(self):
        from types import SimpleNamespace
        import shutil
        from scripts.lotus_complete_dataset import ensure_standard_dataset
        data=self.build();known=self.root/'remote';shutil.copytree(self.output,known)
        missing=data['splits']['train'][0]['image']
        (self.output/'complete_manifest.json').unlink();(self.output/missing).unlink()
        (self.output/'my-note.txt').write_text('Keep this unrelated file')
        requested=[]
        class Client:
            def request(client,method,url,**kwargs):
                rel=url.split('/fakecommit/complete/',1)[1];requested.append(rel)
                return SimpleNamespace(status=200,data=(known/rel).read_bytes())
        with patch('subprocess.check_output',return_value='fakecommit'),patch('urllib3.PoolManager',return_value=Client()):
            ensure_standard_dataset(self.output,expected_fingerprint=data['synthesis_fingerprint'])
        self.assertEqual(set(requested),{'complete_manifest.json',missing})
        self.assertEqual(audit_complete_dataset(self.output)[1],data['synthesis_fingerprint'])
        self.assertTrue((self.output/'README.md').is_file())
        extras=list(self.root.glob('.*-extra-files-*'))
        self.assertEqual(len(extras),1)
        self.assertEqual((extras[0]/'my-note.txt').read_text(),'Keep this unrelated file')

    def test_failed_repair_keeps_original_partial_directory(self):
        from scripts.lotus_complete_dataset import ensure_standard_dataset
        self.output.mkdir();(self.output/'note.txt').write_text('original')
        with patch('scripts.lotus_complete_dataset._download_standard_dataset',side_effect=OSError('network interrupted')):
            with self.assertRaises(OSError):ensure_standard_dataset(self.output)
        self.assertEqual((self.output/'note.txt').read_text(),'original')

    def test_existing_other_fingerprint_is_not_repaired_silently(self):
        from scripts.lotus_complete_dataset import ensure_standard_dataset
        data=self.build()
        with patch('scripts.lotus_complete_dataset._download_standard_dataset',side_effect=AssertionError('Must not download another standard')):
            with self.assertRaisesRegex(ValueError,'refusing replacement'):
                ensure_standard_dataset(self.output,expected_fingerprint='other')
        self.assertEqual(audit_complete_dataset(self.output)[1],data['synthesis_fingerprint'])

    def test_grouped_export_can_stage_test_without_base_manifest(self):
        from scripts.lotus_test_subsets import stage_yolo_test_subsets
        self.build()
        configs = stage_yolo_test_subsets(self.output, self.root/'evaluation', subsets=('clean_multi',))
        images = list((configs['clean_multi'].parent/'images/test').glob('*.jpg'))
        self.assertEqual(len(images),1)
        self.assertEqual(digest(images[0]),self.manifest['splits']['test'][0]['export_sha256'])

    def test_cross_split_sources_are_rejected(self):
        data=self.build()
        row=next(r for r in data['splits']['train'] if r['kind']=='synthetic_multi')
        row['source_ids']=[data['base_records']['test'][0]['id']]
        data['synthesis_fingerprint']=signature({k:v for k,v in data.items() if k!='synthesis_fingerprint'})
        (self.output/'complete_manifest.json').write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'Cross-split'):
            audit_complete_dataset(self.output,self.base)

    def test_single_seed_generated_scene_is_retried(self):
        calls=[]
        def scene(*args,**kwargs):
            img,boxes,distractors,details=self.scene(*args,**kwargs)
            calls.append(1)
            if len(calls)==1:
                boxes=boxes[:1];details['instances']=details['instances'][:1]
            return img,boxes,distractors,details
        with patch('scripts.lotus_complete_dataset.synthesis.prepare_synthesis_pool',side_effect=self.pool),patch('scripts.lotus_complete_dataset.synthesis._synthesize_scene',side_effect=scene):
            data=prepare_complete_dataset(self.base,self.output,1,0,size=16,workers=1)
        row=next(r for r in data['splits']['train'] if r['kind']=='synthetic_multi')
        self.assertEqual(row['attempts'],2)
        self.assertEqual(len(row['boxes']),2)


if __name__=='__main__':
    unittest.main()
