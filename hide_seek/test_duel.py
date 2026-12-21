import unittest
import numpy as np
from arena import Arena, neutral
from server import Match


class DuelTests(unittest.TestCase):
    def room(self, **kwargs):
        a = Arena(extended=True, **kwargs)
        self.addCleanup(a.env.close)
        return a

    def test_only_one_body_per_side(self):
        for quadrant in (False, True):
            a = self.room(quadrant=quadrant)
            self.assertEqual(a.env.unwrapped.n_agents, 2)
            self.assertEqual(a.m.nq, 20)
            a.god = True
            a.update()
            self.assertEqual(a.state()['active'], [0, 2])
            self.assertTrue(a.seen[0, [2,4,5,6]].all())
            self.assertFalse(a.seen[:, [1,3]].any())
            self.assertEqual(a.state()['found'], a.local[2,0])
            self.assertEqual(a.d.eq_active.shape, (2,))

    def test_no_missing_teammate_to_take_over(self):
        m = Match()
        self.addCleanup(m.arena.env.close)
        for team in (0, 1):
            m.command(dict(op='switch', team=team))
        self.assertEqual(m.slots, [0, 2])

    def test_policy_and_human_have_same_speed_limit(self):
        for human in (False,True):
            a = self.room()
            a.d.qpos[:4] = [1.4, 2., 0., 0.]
            a.env.unwrapped.sim.forward()
            a.update()
            steps = []
            for i in range(22):
                net = neutral()
                net['action_movement'][0] = [10,0,5]
                old = a.pos[0,:2].copy()
                a.drive({0:[-1,1,False,False,0]} if human else {}, net)
                steps.append(np.linalg.norm(a.pos[0,:2]-old)*a.hz)
            self.assertLess(max(steps),1.55)
            self.assertGreater(min(steps[-7:]),1.32)
            self.assertLess(np.ptp(steps[-7:]),.035)

    def test_forward_walk_climbs_without_launching(self):
        a = self.room()
        for offset in (0., .16, -.16):
            a.reset(1)
            a.d.qpos[:4] = [1.35+offset, 2.25, 0., 0.]
            a.d.qpos[-4:] = [1.25,1.35,0.,0.]
            a.env.unwrapped.sim.forward()
            a.update()
            heights = []
            for _ in range(50):
                a.drive({0:[0,1,False,False,0]})
                heights.append(a.pos[0,2])
            self.assertGreater(max(heights),.61)
            self.assertLess(max(heights),.72)
            self.assertLess(abs(a.pos[6,1]-1.6),.07)
            self.assertLess(a.pos[0,1],1.14)

    def test_default_ramp_reaches_other_side_of_wall(self):
        a = self.room()
        a.d.qpos[:4] = [4.2-.15,1.62-.15,0.,np.pi]
        a.env.unwrapped.sim.forward()
        a.update()
        for _ in range(73):
            a.drive({0:[0,1,False,False,0]})
        self.assertGreater(a.pos[0,1],3.55)

    def test_carry_and_release_ramp(self):
        a = self.room()
        start = a.pos[6,1]
        for i in range(104):
            a.drive({0:[-int(i<35),int(35<=i<72)-int(i>=72),i>=50,False,0]})
        self.assertEqual(a.state(False)['grip'][0],6)
        self.assertLess(a.pos[6,1], start-.4)
        a.drive({0:[0,0,False,False,0]})
        self.assertEqual(a.state(False)['grip'][0],-1)

    def test_pause_cancels_fast_forward(self):
        m = Match()
        self.addCleanup(m.arena.env.close)
        for op in ('skip','pause','play'):
            m.command(dict(op=op))
        self.assertFalse(m.fast)

    def test_legacy_vision_padding(self):
        from arena import observations
        a = self.room()
        obs = observations(a.raw,True)
        self.assertEqual(obs['mask_aa_obs'][0].tolist(),[False,True,False])
        self.assertEqual(obs['agent_qpos_qvel'][0,1,8],0)
        self.assertFalse(obs['mask_aa_obs'][1].any())
        self.assertFalse(obs['mask_aa_obs'][3].any())
        self.assertEqual(obs['mask_aa_obs'][2,1],a.local[2,0])


if __name__=='__main__':
    unittest.main()
