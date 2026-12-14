"""Deletion guards: changed or unique data must survive cleanup preflight."""
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.lotus_dataset_cleanup import build_plan, exact_copy


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        subprocess.run(['git', 'init', '-q', str(self.root)], check=True)
        self.old = self.root / 'old'
        self.old.mkdir()
        (self.old / 'label.txt').write_text('reviewed annotation\n')
        self.git('add', '.')
        self.git('-c', 'user.name=Test', '-c', 'user.email=test@example.com', 'commit', '-qm', 'snapshot')
        self.registry = {'datasets': [{'path': 'old', 'role': 'retired'}]}

    def git(self, *args):
        subprocess.run(['git', '-C', str(self.root), *args], check=True, capture_output=True)

    def test_committed_snapshot_can_be_removed_and_missing_is_idempotent(self):
        plan = build_plan(self.root, self.registry)
        self.assertEqual(plan['removals'][0]['verified_files'], 1)
        (self.old / 'label.txt').unlink()
        self.old.rmdir()
        self.assertEqual(build_plan(self.root, self.registry)['removals'], [])

    def test_changed_annotation_blocks_plan_without_deletion(self):
        (self.old / 'label.txt').write_text('new annotation')
        with self.assertRaisesRegex(ValueError, 'Not preserved identically'):
            build_plan(self.root, self.registry)
        self.assertTrue((self.old / 'label.txt').exists())

    def test_untracked_image_blocks_plan(self):
        (self.old / 'unique.jpg').write_bytes(b'unique image')
        with self.assertRaisesRegex(ValueError, 'Not preserved identically'):
            build_plan(self.root, self.registry)

    def test_duplicate_requires_same_labels_and_complete_inventory(self):
        other = self.root / 'copy'
        other.mkdir()
        (other / 'label.txt').write_text('reviewed annotation\n')
        self.assertEqual(exact_copy(other, self.old), 1)
        (other / 'label.txt').write_text('conflicting annotation')
        with self.assertRaisesRegex(ValueError, 'content differs'):
            exact_copy(other, self.old)
        (other / 'label.txt').unlink()
        with self.assertRaisesRegex(ValueError, 'inventory differs'):
            exact_copy(other, self.old)

    def test_symlink_and_parent_traversal_rejected(self):
        link = self.root / 'link'
        link.symlink_to(self.old, target_is_directory=True)
        for path in ('link', '../outside'):
            with self.assertRaises(ValueError):
                build_plan(self.root, {'datasets': [{'path': path, 'role': 'retired'}]})


if __name__ == '__main__':
    unittest.main()
