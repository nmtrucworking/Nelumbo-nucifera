"""Behavioral checks for split isolation and stale annotation protection."""
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.lotus_dataset import NAMES, audit_dataset, digest, make_manifest, prepare_dataset


class DatasetContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'dataset'
        for cid, name in enumerate(NAMES):
            for i in range(5):
                self.add_image(name, str(i), (cid*60+i+1, 60, 80), cid)
        self.add_image('test', 'mixed', (250, 60, 80), 0)

    def add_image(self, folder, name, color, cid):
        path = self.source / folder / (name + '.png')
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (16, 12), color).save(path)
        path.with_suffix('.json').write_text(json.dumps(dict(sha256=digest(path), width=16, height=12,
                                                            boxes=[[cid, 1, 1, 12, 10]])))
        return path

    def test_external_test_and_stale_export(self):
        output = self.root / 'export'
        first = prepare_dataset(output, self.source)
        self.assertEqual([r['source'] for r in first['splits']['test']], ['test/mixed.png'])
        self.assertFalse(any(r['source'].startswith('test/') for s in ('train', 'val') for r in first['splits'][s]))
        self.assertEqual(first, prepare_dataset(output, self.source))
        annotation = self.source / 'immature/0.json'
        record = json.loads(annotation.read_text())
        record['boxes'][0][1] = 2
        annotation.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'Source/annotations/split changed'):
            prepare_dataset(output, self.source)

    def test_reject_pixel_leakage_and_conflicting_duplicates(self):
        self.add_image('test', 'leak', (1, 60, 80), 0)
        with self.assertRaisesRegex(ValueError, 'Test overlaps'):
            make_manifest(self.source)

    def test_reject_extra_export_files(self):
        output = self.root / 'export'
        prepare_dataset(output, self.source)
        (output / 'labels/train/extra.txt').write_text('')
        with self.assertRaisesRegex(ValueError, 'Unexpected or missing'):
            audit_dataset(output)

    def test_groups_cannot_cross_test(self):
        files = sorted(self.source.rglob('*.png'))
        groups = self.root / 'groups.csv'
        groups.write_text('path,group\n' + ''.join(f'{p.relative_to(self.source).as_posix()},same\n' for p in files))
        with self.assertRaisesRegex(ValueError, 'Test overlaps'):
            make_manifest(self.source, groups=groups)

    def test_verified_negative_and_duplicate_test(self):
        path = self.add_image('test', 'copy', (250, 60, 80), 0)
        manifest = make_manifest(self.source)
        self.assertEqual(len(manifest['splits']['test']), 1)
        self.assertEqual(len(manifest['skipped']), 1)
        record = json.loads(path.with_suffix('.json').read_text())
        record['boxes'] = []
        path.with_suffix('.json').write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'negative_verified'):
            make_manifest(self.source)

    def test_conflicting_duplicate_annotations_rejected(self):
        self.add_image('test', 'copy', (250, 60, 80), 1)
        with self.assertRaisesRegex(ValueError, 'Conflicting duplicate annotations'):
            make_manifest(self.source)

    def test_verified_negative_exports_empty_label(self):
        path = self.add_image('test', 'negative', (220, 60, 80), 0)
        annotation = path.with_suffix('.json')
        record = json.loads(annotation.read_text())
        record.update(boxes=[], negative_verified=True)
        annotation.write_text(json.dumps(record))
        output = self.root / 'export'
        manifest = prepare_dataset(output, self.source)
        negative = next(r for r in manifest['splits']['test'] if not r['boxes'])
        self.assertEqual((output/'labels/test'/(negative['id']+'.txt')).read_text(), '')

    def test_declared_training_group_stays_together(self):
        files = sorted(self.source.rglob('*.png'))
        groups = self.root / 'groups.csv'
        paired = {'immature/0.png', 'immature/1.png'}
        groups.write_text('path,group\n' + ''.join(
            f'{p.relative_to(self.source).as_posix()},{"paired" if p.relative_to(self.source).as_posix() in paired else p.stem+str(i)}\n'
            for i,p in enumerate(files)))
        manifest = make_manifest(self.source, groups=groups)
        owners = {r['source']: split for split, rows in manifest['splits'].items() for r in rows}
        self.assertEqual(owners['immature/0.png'], owners['immature/1.png'])


if __name__ == '__main__':
    unittest.main()
