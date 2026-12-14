"""Real multi-seed redistribution must be explicit, complete and isolated."""
import copy
import json
from pathlib import Path
import unittest
from scripts.lotus_rebalance_dataset import choose_splits


class RebalanceTests(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parents[1]
        self.manifest=json.loads((root/'yolo_dataset_rebalanced2048_colorpreserve/provenance/yolo_dataset_v3_crop2048/manifest.json').read_text())

    def test_all_multi_images_reallocated_and_single_membership_retained(self):
        splits,changes=choose_splits(copy.deepcopy(self.manifest))
        self.assertEqual([sum(len(r['boxes'])>=2 for r in splits[s]) for s in ('train','val','test')],[54,12,11])
        self.assertEqual([len(splits[s]) for s in ('train','val','test')],[467,115,39])
        self.assertEqual(len({r['id'] for rows in splits.values() for r in rows}),621)
        for row in changes:
            if row['boxes']==1:self.assertEqual(row['legacy_split'],row['new_split'])
            elif row['legacy_split']!='test':self.assertEqual(row['new_split'],'train')
        old_owners={r['id']:s for s,rows in self.manifest['splits'].items() for r in rows}
        self.assertEqual(sum(r['legacy_split']=='test' and r['new_split']=='train' for r in changes),51)
        sources=[{r['group'] for r in splits[s]} for s in ('train','val','test')]
        self.assertTrue(all(not sources[i]&sources[j] for i in range(3) for j in range(i)))

    def test_wrong_count_and_non_singleton_groups_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'quotas'):
            choose_splits(copy.deepcopy(self.manifest),(53,12,11))
        data=copy.deepcopy(self.manifest)
        data['splits']['train'][1]['group']=data['splits']['train'][0]['group']
        with self.assertRaisesRegex(ValueError,'group'):
            choose_splits(data)


if __name__=='__main__':unittest.main()
