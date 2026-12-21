"""Checks for random walls, interactive play and GPU simulation."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.ndimage import label
from room_maps import catalogue, geometry, layout, walkable, HELD_OUT
from arena import Arena, neutral
from quadrant import pack
from recurrent import torch
from server import Match


class RoomTests(unittest.TestCase):
    def test_map_split_and_clearance(self):
        walls, grids, mass = catalogue()
        held = {layout(s)[1].tobytes() for s in HELD_OUT}
        self.assertEqual(walls.shape, (768, 6, 6))
        self.assertEqual(len({w.tobytes() for w in walls}), 768)
        keys = {g.tobytes() for g in grids}
        self.assertEqual(len(keys), 768)
        self.assertTrue(held.isdisjoint(keys))
        self.assertTrue(all(label(walkable(g))[1] == 1 for g in grids))
        np.testing.assert_allclose(mass.reshape(3, 256).sum(1), 1/3, atol=1e-6)
        for rooms in (2, 3, 4):
            start = 30000 + (rooms - 3) % 3
            self.assertEqual(layout(start)[2], rooms)
            self.assertIn(layout(start)[1].tobytes(), {g.tobytes() for g in
                          grids[(rooms-2)*256:(rooms-1)*256]} | held)

    def test_play_and_reset(self):
        m = Match()
        self.addCleanup(lambda: m.arena.env.close())
        m.command(dict(op='map', value='rooms'))
        f = m.frame()
        self.assertEqual((f['rooms'], f['active'], f['prep'], f['end']), (4, [0, 2], 400, 1200))
        m.command(dict(op='play'))
        for _ in range(15):
            m.advance()
        self.assertNotEqual(m.frame()['poses'][0], f['poses'][0])
        m.command(dict(op='reset'))
        self.assertEqual(m.frame(), f)
        m.command(dict(op='map', value='quadrant'))
        self.assertNotIn('rooms', m.frame())
        self.assertFalse(m.running)

    def test_independent_saves_and_evaluation(self):
        from continue_warp import plan
        from exam import map_for
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            old = root/'warp17balanceLong03'
            for side in ('local', 'god'):
                (old/side).mkdir(parents=True)
                (old/side/'checkpoint_005242880.pt').write_bytes(b'pair')
            src, n, _, dest = plan(root, 17, 4096, 'rooms')
            self.assertEqual((src, n, dest.name), (None, 0, 'warpRooms17balanceLong01'))
            self.assertEqual(map_for(old/'local'), 'quadrant')
            for side in ('local', 'god'):
                (dest/side).mkdir(parents=True)
                (dest/side/'checkpoint_000327680.pt').write_bytes(b'pair')
                (dest/side/'config.json').write_text(json.dumps(dict(map_kind='rooms')))
                self.assertEqual(map_for(dest/side), 'rooms')
            self.assertEqual(plan(root, 17, 8192, 'rooms')[:2], (dest, 4096))
            self.assertEqual(plan(root, 17, 73728)[:2], (old, 65536))

    def test_live_and_training_geometry(self):
        for live in (False, True):
            a = Arena(quadrant=not live, extended=live, map_kind='rooms')
            self.addCleanup(a.env.close)
            for seed in (1, 2, 3, 7, 9, 28, 9001, 9032):
                a.reset(seed)
                walls, _, rooms = layout(seed)
                g = geometry(walls)
                self.assertEqual(a.state()['rooms'], rooms)
                np.testing.assert_allclose(a.walls, g[g[:, 2] > 0][:, [0, 1, 3, 4]], atol=1e-6)

    @staticmethod
    def across_wall(a, y):
        # Seed 1 puts a wall at x=2.5 with an opening centred at y=4.2.
        a.reset(1)
        pos = [(2., y), (.7, 1.), (3., y), (5.3, .7), (.7, 5.3), (4.1, 5.1), (5.3, 5.)]
        q = a.d.qpos.reshape(7, 4)
        q[:, :2] = pos - a.m.body_pos[a.ids, :2]
        q[:, 3] = 0
        q[2, 3] = -np.pi/2
        a.env.unwrapped.sim.forward()
        return a.d.qpos.copy()

    def test_cpu_occlusion_and_collision(self):
        a = Arena(quadrant=True, map_kind='rooms')
        self.addCleanup(a.env.close)
        for y, door in ((1.4, False), (4.2, True)):
            self.across_wall(a, y)
            a.step(neutral())
            self.assertEqual(bool(a.local[2, 0]), door)
            move = neutral()
            move['action_movement'][0, 0] = 10
            for _ in range(6):
                a.step(move)
            self.assertEqual(a.pos[0, 0] > 2.5, door)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('mujoco_warp'),
                         'optional MuJoCo Warp + CUDA required')
    def test_warp_sensors_and_collision(self):
        from warp_rollout import Rooms, canonical
        a = Arena(quadrant=True, map_kind='rooms')
        self.addCleanup(a.env.close)
        seeds = [1, 1, 2, 3, 7, 9, 28, 9001]
        r = Rooms(len(seeds), map_kind='rooms')
        q, walls = canonical(seeds, 'rooms')
        obs = []
        for i, seed in enumerate(seeds):
            a.reset(seed)
            obs.append(pack(a.raw))
        actual = r.start(0, initial=(q, walls)).cpu().numpy()
        np.testing.assert_allclose(actual, np.stack(obs), rtol=0., atol=1e-4)
        for i, y in enumerate((1.4, 4.2)):
            q[i] = torch.as_tensor(self.across_wall(a, y))
        r.start(0, initial=(q, walls))
        # The second of the three other players observed by player 2 is player 0.
        self.assertEqual(r.fov[:2, 2, 1].tolist(), [False, True])
        actions = torch.zeros_like(r.actions)
        actions[:, :, :3] = 5
        actions[:, 0, 0] = 10
        tie = torch.full_like(r.tie, .5)
        for _ in range(6):
            r.step(actions, tie)
        self.assertEqual((r.poses[:2, 0, 0] > 2.5).tolist(), [False, True])
        self.assertFalse(r.error.any())
