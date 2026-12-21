"""Use private control files and a stand-in for the supervisor. No live training changes."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import room_control


class RoomControlTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    @unittest.skipUnless(os.name=='nt','Windows supervisor lock')
    def test_checkpoint_pause_and_resume(self):
        import msvcrt
        root = self.root
        self.assertFalse(room_control.running(root))
        with (root/'supervisor.lock').open('a+b') as lock, ThreadPoolExecutor(2) as pool:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            self.assertTrue(room_control.running(root))
            request = root/'pause.request'
            with patch.object(room_control.subprocess,'Popen') as launch:
                try:
                    command = pool.submit(room_control.control,'pause',root)
                    for _ in range(100):
                        if request.exists():
                            break
                        time.sleep(.01)
                    self.assertTrue(request.exists())
                    trainer = pool.submit(room_control.wait_if_paused,root,'Seed 43 / 4096')
                    command.result(timeout=5)
                    self.assertFalse(trainer.done())
                    self.assertEqual((root/'paused.txt').read_text(),'Seed 43 / 4096')
                    room_control.control('resume',root)
                    trainer.result(timeout=5)
                    self.assertFalse((root/'paused.txt').exists())
                    self.assertFalse(request.exists())
                    launch.assert_not_called()
                finally:
                    request.unlink(missing_ok=True)
        self.assertFalse(room_control.running(root))

    def test_no_resume_launch_if_active(self):
        with patch.object(room_control,'running',return_value=True), \
                patch.object(room_control.subprocess,'Popen') as launch:
            room_control.control('resume',self.root)
            launch.assert_not_called()

    def test_launcher_propagates_pause_option(self):
        import continue_warp
        with patch.object(room_control,'LOGS',self.root), \
                patch.object(room_control,'running',return_value=True), \
                patch.object(continue_warp,'RUNS',self.root), \
                patch.object(continue_warp.subprocess,'run') as run, \
                patch('prune_checkpoints.prune',return_value=(0,0)), \
                patch('sys.argv',['continue_warp.py','--map-kind','rooms','--seed','17','--total','4096']):
            continue_warp.main()
            cmd=run.call_args_list[0].args[0]
            self.assertIn('--random-teams',cmd)
            self.assertIn('--room-supervision',cmd)

    def test_immutable_history_sharing(self):
        from history import earlier_stages
        src,dest=self.root/'src',self.root/'dst'
        src.mkdir()
        dest.mkdir()
        (dest/'config.json').write_text(json.dumps(dict(horizon=80,random_teams=True)))
        key='policy_000000080.npz'
        (src/key).write_bytes(b'policy')
        (src/'checkpoint_000000080.pt').write_bytes(b'optimizer')
        earlier_stages(src,dest,2)
        self.assertTrue((src/key).samefile(dest/key))
        self.assertFalse((dest/'checkpoint_000000080.pt').exists())
        (dest/key).unlink()
        self.assertEqual((src/key).read_bytes(),b'policy')
        with patch.object(Path,'hardlink_to',side_effect=OSError('unsupported')):
            earlier_stages(src,dest,2)
        self.assertEqual((dest/key).read_bytes(),b'policy')
        self.assertFalse((src/key).samefile(dest/key))
