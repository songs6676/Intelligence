from pathlib import Path
import tempfile
import unittest


class TrainingPlanTest(unittest.TestCase):
    def test_latest_pair_and_fresh_destination(self):
        from continue_warp import plan
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recent = root/'warp17balanceLong02'
            for arm in ('local','god'):
                folder = recent/arm
                folder.mkdir(parents=True)
                (folder/'checkpoint_002621440.pt').write_bytes(b'pair')
            (recent/'local'/'checkpoint_002949120.pt').write_bytes(b'one side')
            (root/'warp17balanceLong03').mkdir()
            src, n, target, dest = plan(root,17,65536)
            self.assertEqual((src,n,target,dest.name),(recent,32768,65536,'warp17balanceLong04'))
            with self.assertRaises(ValueError):
                plan(root,17,32768)
            with self.assertRaises(ValueError):
                plan(root,17,32769)
            with self.assertRaises(ValueError):
                plan(root,43,65536)
