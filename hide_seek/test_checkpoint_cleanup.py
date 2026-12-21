import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import prune_checkpoints as cleanup


class CleanupTests(unittest.TestCase):
    def test_completed_pairs_only_and_exports_stay(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            folder = root/'warpRooms17balanceLong99'
            for arm in ('local','god'):
                child = folder/arm
                child.mkdir(parents=True)
                (child/'config.json').write_text(json.dumps(
                    {'format':3,'episodes':3,'horizon':1}), encoding='utf-8')
                for i in (1,2,3):
                    suffix = f'{i:09}'
                    (child/f'checkpoint_{suffix}.pt').write_bytes(b'checkpoint')
                    (child/f'policy_{suffix}.npz').write_bytes(b'policy')
                    (child/f'eval_{suffix}.json.gz').write_bytes(b'replay')
            report = folder/'fixed-seekers.json'
            with patch.object(cleanup,'RUNS',root), patch.object(cleanup,'LOG',root/'log.jsonl'), \
                 patch.object(cleanup,'referenced',return_value=set()):
                self.assertEqual(cleanup.candidates(folder), [])
                report.write_text(json.dumps([{'steps':3,'vision':v}
                                              for v in ('local','god')]), encoding='utf-8')
                self.assertEqual(len(cleanup.candidates(folder)), 2)
                count, size = cleanup.prune(folder)
                self.assertEqual((count,size), (2,20))
                for arm in ('local','god'):
                    child = folder/arm
                    self.assertTrue((child/'checkpoint_000000001.pt').exists())
                    self.assertFalse((child/'checkpoint_000000002.pt').exists())
                    self.assertTrue((child/'checkpoint_000000003.pt').exists())
                    self.assertTrue((child/'policy_000000002.npz').exists())
                    self.assertTrue((child/'eval_000000002.json.gz').exists())

    def test_unpaired_and_unarchived_checkpoints_are_retained(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            folder = root/'warpRooms43balanceLong99'
            for arm in ('local','god'):
                child = folder/arm
                child.mkdir(parents=True)
                (child/'config.json').write_text(json.dumps(
                    {'format':3,'episodes':3,'horizon':1}), encoding='utf-8')
                for i in (1,2,3):
                    (child/f'checkpoint_{i:09}.pt').write_bytes(b'c')
            (folder/'fixed-seekers.json').write_text(json.dumps(
                [{'steps':3,'vision':v} for v in ('local','god')]), encoding='utf-8')
            with patch.object(cleanup,'RUNS',root):
                self.assertEqual(cleanup.candidates(folder), [])
                (folder/'god'/'checkpoint_000000002.pt').unlink()
                self.assertEqual(cleanup.candidates(folder), [])
