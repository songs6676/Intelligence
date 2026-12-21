import csv
import gzip
import json
import unittest
import numpy as np
from quadrant import Arena, T, PREP, pack, decode, reset, Worlds
from recurrent import torch, Model, Player
from ppo import Sampler, gae, chunks, CHUNK, GAMMA, LAMBDA
from exam import aggregate
from history import RUNS
from mae_envs.wrappers.lidar import Lidar
from mujoco_worldgen.util.geometry import raycast


class TestQuadrant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.a = Arena(quadrant=True)

    @classmethod
    def tearDownClass(cls):
        cls.a.env.close()

    def test_quadrant_and_lidar(self):
        a = self.a
        reset(a,1,False)
        self.assertEqual((a.end,a.prep),(80,32))
        self.assertFalse((a.pos[:2,0]>3.1).all())
        self.assertFalse(((a.pos[2:4,0]>3.1)&(a.pos[2:4,1]<3.1)).any())
        lidar = a.env
        while not isinstance(lidar,Lidar):
            lidar=lidar.env
        rng=np.random.default_rng(43)
        for i in range(T):
            action=rng.integers(0,[11,11,11,2,2],size=(4,5))
            rew,done=a.step(decode(action))
            self.assertEqual(done,i==T-1)
            if i<PREP:
                self.assertTrue((rew==0).all())
            else:
                self.assertEqual(rew[2]>0,a.local[2:,:2].any())
            if i%7==0:
                points = a.pos[:4,None,:]+lidar.lidar_rays
                prev = np.array([[raycast(a.env.unwrapped.sim,geom1_id=geom,pt2=p)[0]
                                for p in pp] for geom,pp in zip(lidar.agent_geom_ids,points)])
                prev[prev<0]=6.
                np.testing.assert_allclose(prev,a.raw['lidar'][...,0],atol=1e-8)
        self.assertEqual(a.hidden+a.exposed,T-PREP)
        self.assertAlmostEqual(a.d.time,6.)

    def test_masks_value_probe_and_history(self):
        torch.manual_seed(17)
        m=Model()
        reset(self.a,1,False)
        x=torch.from_numpy(pack(self.a.raw))[None]
        x[...,-6:]=0.
        y=x.clone()
        y[...,41:107]+=10.
        local=m.actor(x)
        other=m.actor(y)
        torch.testing.assert_close(local[0],other[0])
        god=m.actor(y,god=True)[0]
        torch.testing.assert_close(god[:,2:],local[0][:,2:])
        self.assertFalse(torch.allclose(god[:,:2],local[0][:,:2]))
        torch.testing.assert_close(m.critic(x,god=False)[0],m.critic(x,god=True)[0])
        self.assertFalse(torch.allclose(m.critic(x)[0],m.critic(y)[0]))
        again=m.actor(x,local[1])[0]
        self.assertFalse(torch.allclose(local[0],again))
        m.probe(local[2].detach()).sum().backward()
        self.assertTrue(all(p.grad is None for p in m.actor.parameters()))

    def test_gae_and_segment_order(self):
        r=torch.zeros(T,4)
        r[-1,2]=1
        adv=gae(r,torch.zeros_like(r))
        self.assertAlmostEqual(float(adv[-2,2]),GAMMA*LAMBDA,6)
        self.assertTrue((adv[:,:2]==0).all())
        q=torch.arange(T*4).reshape(T,4)
        ck=chunks(q)
        for i in range(ck.shape[1]):
            j=i//4*CHUNK
            torch.testing.assert_close(ck[:,i],q[j:j+CHUNK,i%4])

    def test_parallel_observations_match_independent_game(self):
        self.check_parallel('cpu')

    def test_external_results_and_recorded_labels(self):
        runs = [RUNS/name for name in ('quadrant17','quadrant43')
                if (RUNS/name/'vision-switch.json').exists()]
        if not runs:
            self.skipTest('Requires completed quadrant evaluations')
        for base in runs:
            for name, groups in (('fixed-seekers',18),('cross-play',8),('initial-red',2),('vision-switch',4)):
                with self.subTest(run=base.name, name=name):
                    with (base/f'{name}.csv').open(newline='') as f:
                        data = list(csv.DictReader(f))
                    reports = json.loads((base/f'{name}.json').read_text(encoding='utf-8'))
                    self.assertEqual(len(reports),groups)
                    self.assertEqual(len(data),sum(r['maps'] for r in reports))
                    layouts = {}
                    for r in reports:
                        rows = [row.copy() for row in data if int(row['steps'])==r['steps']
                                and row['vision']==r['vision'] and row['opponent']==r['opponent']
                                and row.get('trained_as')==r.get('trained_as')]
                        self.assertEqual([int(row['map']) for row in rows],
                                         list(range(r['first_map'],r['first_map']+r['maps'])))
                        for row in rows:
                            for key in ('tn','fp','fn','tp','never_seen','escaped'):
                                row[key] = int(row[key])
                            for key in ('hidden','win','grab','lock','wall_s','box_s','prep_box_m','longest_pair_s'):
                                row[key] = float(row[key])
                            if not row['never_seen']:
                                row['first_seen_s'] = float(row['first_seen_s'])
                            self.assertEqual(sum(row[k] for k in ('tn','fp','fn','tp')),2*(T-PREP))
                            self.assertAlmostEqual(row['hidden'],(row['tn']+row['fp'])/(2*(T-PREP)))
                            if name=='vision-switch':
                                path = base/r['trained_as']/'switch'/f"{r['steps']}_{r['vision']}_{row['map']}.json.gz"
                                with gzip.open(path,'rt',encoding='utf-8') as f:
                                    tape = json.load(f)
                                frames = tape['frames']
                                start = frames[0]
                                self.assertEqual(tape['trained_as'],r['trained_as'])
                                self.assertEqual(start['god'],r['vision']=='god')
                                self.assertEqual(start['seed'],int(row['map']))
                                layout = (start['walls'],start['poses'])
                                self.assertEqual(layouts.setdefault(row['map'],layout),layout)
                                self.assertEqual(len(frames),T+1)
                                self.assertEqual(frames[-1]['hidden']/(T-PREP),row['hidden'])
                                self.assertEqual(2*sum(t['found'] for t in frames[PREP+1:]),
                                                 row['tp']+row['fn'])
                        for key,value in aggregate(rows).items():
                            self.assertEqual(r[key],value)
                        if name=='fixed-seekers':
                            file = base/r['vision']/f"fixed_{r['steps']:09}.json.gz"
                            with gzip.open(file,'rt',encoding='utf-8') as f:
                                frames = json.load(f)['frames']
                            self.assertEqual(len(frames),T+1)
                            self.assertEqual(frames[0]['seed'],r['first_map'])
                            self.assertEqual(frames[-1]['hidden']/(T-PREP),rows[0]['hidden'])
                            self.assertEqual(2*sum(t['found'] for t in frames[PREP+1:]),
                                             rows[0]['tp']+rows[0]['fn'])

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_parallel_cuda_inputs_and_rewards(self):
        self.check_parallel('cuda')

    @torch.no_grad()
    def check_parallel(self,device):
        torch.manual_seed(17)
        net=Model()
        player=Player({k:v.numpy() for k,v in net.state_dict().items()})
        net.to(device)
        with Worlds(2) as pool:
            for god in (False,True):
                data,stats,frames=Sampler(net,god,2).collect(pool,[1,7],True)
                x,actions,_,rewards,seen,_=[v.cpu() for v in data]
                for batch,seed in enumerate((1,7)):
                    ix=slice(4*batch,4*batch+4)
                    reset(self.a,seed,god)
                    player.reset(seed)
                    for tick in range(T):
                        np.testing.assert_array_equal(x[tick,ix].numpy(),pack(self.a.raw))
                        move=player.act(self.a)
                        np.testing.assert_array_equal(actions[tick,ix].numpy(),player.choices)
                        rew,_=self.a.step(move)
                        np.testing.assert_array_equal(rewards[tick,ix].numpy(),rew)
                        self.assertEqual(seen[tick,4*batch].item(),self.a.local[2:,:2].any())
                    self.assertAlmostEqual(stats[batch]['hidden'],self.a.hidden/(T-PREP))
                    if batch==0:
                        self.assertEqual(self.a.state(),frames[-1])

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    @torch.no_grad()
    def test_cuda_graph_outputs_after_update(self):
        torch.manual_seed(17)
        m=Model().cuda()
        s=Sampler(m,False,4)
        for i in range(3):
            if i==1:
                m.actor.output.bias.add_(.3*torch.randn_like(m.actor.output.bias))
            reset(self.a,i+1,False)
            s.obs[0].copy_(torch.from_numpy(pack(self.a.raw)).repeat(4,1))
            s.draws.uniform_()
            old=s.state.clone()
            expected=s._forward()
            carry=s.state.clone()
            s.state.copy_(old)
            s.graph.replay()
            torch.testing.assert_close(carry,s.state)
            for u,v in zip(expected,s.outputs):
                torch.testing.assert_close(u,v)
