"""Variable rosters must agree in the physics, policy, metrics and player UI."""
import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np
from arena import Arena, neutral
from quadrant import pack, reset, T, PREP
from recurrent import torch, Model
from ppo import summarize
from roster import slots, lineup
from server import Match


MATCHUPS = [(1,1),(1,2),(2,1),(2,2)]


class TeamTests(unittest.TestCase):
    def test_balanced_eval_and_labels(self):
        self.assertEqual(Counter(map(lineup,range(9001,9033))),dict.fromkeys(MATCHUPS,8))
        seeds = [1,7,9,28]
        self.assertEqual(set(map(lineup,seeds)),set(MATCHUPS))
        present = np.array([[i in slots(*lineup(s)) for i in range(4)] for s in seeds])
        stats = summarize(seeds,np.zeros((T,4,8)),np.zeros((T,4,4)),present)
        for row in stats:
            self.assertEqual(np.sum(row['matrix']),lineup(row['seed'])[0]*(T-PREP))

    def test_live_switches(self):
        m=Match(random_start=True)
        self.addCleanup(lambda: m.arena.env.close())
        m.command(dict(op='mode',value='dual'))
        self.assertEqual(m.frame()['active'],[0,2])
        m.command(dict(op='map',value='mixed'))
        for teams in MATCHUPS:
            with patch('server.random_lineup',return_value=teams):
                m.command(dict(op='shuffle'))
            f=m.frame()
            self.assertEqual(f['active'],slots(*teams))
            for team,n in enumerate(teams):
                m.command(dict(op='switch',team=team))
                self.assertEqual(m.slots[team],team*2+n-1)
            m.command(dict(op='play'))
            m.advance()
            m.command(dict(op='reset'))
            self.assertEqual(m.frame(),f)

    def test_absent_slots_are_never_seen(self):
        model=Model().eval()
        for teams in MATCHUPS[:-1]:
            a=Arena(7,quadrant=True,map_kind='rooms',teams=teams)
            self.addCleanup(a.env.close)
            a.god=True
            a.step(neutral())
            self.assertFalse(a.seen[:, :4][:,~a.raw['present']].any())
            x=torch.from_numpy(pack(a.raw)[a.players])
            y=x.clone()
            y[:,41:74].reshape(-1,3,11)[y[:,-6:-3]<0]=103.
            with torch.no_grad():
                for net,god in ((model.actor,False),(model.actor,True),(model.critic,False)):
                    torch.testing.assert_close(net.encode(x,god),net.encode(y,god),atol=0,rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(),'requires CUDA')
    def test_gpu_teams(self):
        from warp_rollout import Rooms, canonical
        seeds=[1,7,9,28]
        r=Rooms(4,map_kind='rooms',random_teams=True)
        initial=canonical(seeds,'rooms',True)
        obs=r.start(0,initial=initial).cpu().numpy()
        for i,seed in enumerate(seeds):
            a=Arena(quadrant=True,map_kind='rooms',teams=lineup(seed))
            self.addCleanup(a.env.close)
            reset(a,seed,False)
            np.testing.assert_allclose(obs[i,a.players],pack(a.raw)[a.players],atol=1e-4,rtol=0)
        r.start(73865)
        first=r.present.clone()
        pos=r.joints.clone()
        self.assertEqual(set(map(tuple,first.reshape(4,2,2).sum(-1).tolist())),set(MATCHUPS))
        for _ in range(PREP+2):
            r.step(torch.full_like(r.actions,1),torch.full_like(r.tie,.5))
        self.assertFalse(r.event[:,:4][~first].any())
        self.assertFalse(r.fov[~first].any())
        self.assertFalse(r.active[~first].any())
        self.assertFalse(r.ctrl[~first].any())
        self.assertFalse(r.error.any())
        r.start(73865)
        self.assertTrue(torch.equal(first,r.present))
        self.assertTrue(torch.equal(pos,r.joints))
