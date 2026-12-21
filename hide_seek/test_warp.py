"""GPU acceptance checks, including CPU oracle comparisons at identical states."""
import unittest
import importlib.util
import numpy as np
from quadrant import Arena, reset, pack, decode, T, PREP
from recurrent import torch


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('mujoco_warp'),
                     'optional MuJoCo Warp + CUDA required')
class WarpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from warp_rollout import Rooms, canonical
        torch.set_num_threads(1)
        cls.a=Arena(quadrant=True)
        cls.seeds=list(range(1,17))
        cls.initial=canonical(cls.seeds)
        cls.r=Rooms(len(cls.seeds))

    @classmethod
    def tearDownClass(cls):
        cls.a.env.close()
        del cls.r,cls.initial

    def test_generated_maps(self):
        from warp_maps import catalogue
        from warp_model import wp
        walls,grids,mass=catalogue()
        self.assertEqual(len(mass),181)
        self.assertAlmostEqual(float(mass.sum()),1.,places=5)
        with wp.ScopedStream(self.r.ws):
            layout,q,ws=self.r.layouts.sample(4096,18112)
            ids,q2,ws2=self.r.layouts.sample(4096,18112)
        self.assertTrue(torch.equal(q,q2) and torch.equal(layout,ids))
        self.assertEqual(len(layout.unique()),181)
        pos=q.view(-1,7,4)[:,:,:2].cpu().numpy()
        self.assertTrue(np.all((pos[:,4:6,0]>3.) & (pos[:,4:6,1]<3.)))
        self.assertFalse(np.any((pos[:,2:4,0]>3.) & (pos[:,2:4,1]<3.)))
        for idx,xy in zip(layout.tolist(),(pos*5).astype(int)):
            grid=grids[idx].copy()
            for j,(x,y) in enumerate(xy):
                s=2 if j<4 else 3
                area=grid[x:x+s,y:y+s]
                self.assertFalse(area.any())
                area[:]=1

    def test_cpu_reference(self):
        from warp_model import wp
        r=self.r
        # Replay diverse CPU states directly into MJWarp. Compare the sensors
        # separately from drift between the two contact solvers.
        for k in [0,1,10,36]:
            refs,qs,vs,locks,owners,ctrl,grabs=[],[],[],[],[],[],[]
            for seed in self.seeds:
                a=self.a
                reset(a,seed,False)
                rng=np.random.default_rng(seed)
                for t in range(k):
                    a.step(decode(rng.integers([11,11,11,2,2],size=(4,5))))
                refs.append(pack(a.raw))
                qs.append(a.d.qpos.copy())
                vs.append(a.d.qvel.copy())
                locks.append(a.locks.obj_locked.copy())
                owners.append(a.locks.which_locked.copy())
                a.step(decode(np.tile([10,1,6,1,0],(4,1))))
                ctrl.append(a.d.ctrl.copy())
                grabs.append(np.where(a.d.eq_active,a.m.eq_obj2id-a.ids[4],-1))
            r.start(0,initial=(torch.tensor(np.array(qs),device='cuda'),self.initial[1]))
            r.vel.copy_(torch.tensor(np.array(vs),device='cuda').view_as(r.vel))
            r.owners.copy_(torch.tensor(np.array(owners),device='cuda'))
            r.locked.copy_(torch.tensor(np.array(locks),device='cuda'))
            r.tick.fill_(k)
            with wp.ScopedStream(r.ws):
                r._observe()
            actual=r.observation.cpu().numpy()
            expected=np.array(refs)
            np.testing.assert_array_equal(actual[:,:,-6:],expected[:,:,-6:])
            np.testing.assert_allclose(actual[:,:,:107],expected[:,:,:107],atol=1e-4,rtol=0.)
            r.actions.copy_(torch.tensor([10,1,6,1,0],device='cuda'))
            r._act()
            np.testing.assert_allclose(r.ctrl.cpu().numpy().reshape(-1,12),ctrl,atol=2e-7)
            hold=np.where(r.active.cpu().numpy(),np.arange(3),-1).max(-1)
            np.testing.assert_array_equal(hold,grabs)

    def test_independent_grab_lock_and_reward(self):
        r=self.r
        q,wall=self.initial
        q=q.clone().view(16,7,4)
        # Place agent 0 facing a different nearby object in each world.
        for i in range(16):
            q[i,0,:2]=q[i,4+i%3,:2]+torch.tensor([.1,.55],device='cuda')
        r.start(0,initial=(q.view(16,-1),wall))
        # Test tied ownership independently of line of sight.
        r.fov.fill_(True)
        r.actions[:,:,0:3]=10
        r.actions[:,:,3:]=0
        r.actions[:,0,3]=1
        r.actions[::3,0,4]=1
        r.tie.fill_(.5)
        r._act()
        self.assertTrue(r.active[0,0,0])
        self.assertTrue(r.active[1,0,1])
        self.assertTrue(r.active[2,0,2])
        self.assertTrue(r.locked[0,0])
        self.assertFalse(r.locked[1:].all())
        self.assertFalse(r.ctrl[:,2:].any())
        self.assertFalse(r.active[:,2:].any())
        self.assertTrue(torch.equal(r.limits[0,0,:,0],q[0,4]))
        self.assertTrue((r.limits[1,0,:,0]<-100).all())
        r.actions.zero_()
        r._act()
        self.assertFalse(r.active.any() or r.locked[0,0])
        r.start(21)
        g=torch.Generator(device='cuda').manual_seed(18)
        for t in range(T):
            a=torch.randint(0,11,(16,4,5),device='cuda',generator=g)
            a[:,:,3:]%=2
            event=r.step(a,torch.rand(16,4,2,device='cuda',generator=g))
            self.assertFalse(r.error.any())
            expected=r.fov[:,2,0:2].any(-1)|r.fov[:,3,1:3].any(-1)
            self.assertTrue(torch.equal(expected,event[:,4].bool()))
            if t<PREP:
                self.assertFalse(event[:,:4].any())
            else:
                self.assertTrue(torch.equal(expected,event[:,2]>0))
        np.testing.assert_allclose(r.d.time.numpy(),6.,atol=2e-4)

    def test_schedule(self):
        from warp_rollout import Schedule
        base=torch.tensor([.3,.4,.3],device='cuda')
        plan=Schedule(base,'balance')
        plan.observe(torch.arange(3,device='cuda').repeat(8),torch.tensor([0.,.5,1.],device='cuda').repeat(8))
        prob=plan.weights()
        self.assertTrue((prob>=.5*base).all())
        self.assertGreater(float(prob[1]),.4)
        self.assertAlmostEqual(float(prob.sum()),1.,places=6)
        old=Schedule(base,'random')
        old.restore(plan.state())
        torch.testing.assert_close(old.weights(),base)
        restored=Schedule(base,'balance')
        restored.restore(plan.state())
        torch.testing.assert_close(restored.weights(),prob,atol=0,rtol=0)
        torch.testing.assert_close(restored.count,plan.count,atol=0,rtol=0)

    def test_audit_evaluation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from recurrent import Model
        from warp_rollout import WarpWorlds, WarpSampler
        seeds=self.seeds[:4]
        torch.manual_seed(44)
        model=Model().cuda()
        with WarpWorlds(4,'random',seeds,True) as w, TemporaryDirectory() as temp:
            sampler=WarpSampler(model,False,4)
            path=Path(temp)/'inputs.npz'
            _,stats,tape=sampler.collect(w,seeds,True,path)
            w.evaluation.start(171)
            self.assertEqual(sampler.audit(path,seeds,tape,stats),T*16)
            self.assertEqual(len(tape),T+1)
            tape[-1]['found']=not tape[-1]['found']
            with self.assertRaises(AssertionError):
                sampler.audit(path,seeds,tape,stats)

    def test_real_ppo_step(self):
        from ppo import optimizer,update
        from recurrent import Model
        from warp_rollout import WarpSampler
        from types import SimpleNamespace
        n=len(self.seeds)
        torch.manual_seed(81)
        model=Model().cuda()
        before=model.actor.output.weight.detach().clone()
        opt=optimizer(model)
        worlds=SimpleNamespace(training=self.r,weights=self.r.layouts.mass,eval_maps=[],outcomes=[])
        draws=torch.Generator(device='cuda').manual_seed(81)
        s=WarpSampler(model,True,n)
        data,stats,_=s.collect(worlds,range(1000,1000+n))
        self.assertTrue(all(x.is_cuda and x.isfinite().all() for x in data))
        self.assertTrue((data[3][:PREP]==0).all())
        self.assertEqual(len(stats),n)
        results=update(model,opt,data,True,draws,256)
        self.assertTrue(np.isfinite(list(results.values())).all())
        self.assertFalse(torch.equal(before,model.actor.output.weight))

    def test_gripped_object_moves(self):
        r=self.r
        q,wall=self.initial
        q=q[:1].repeat(16,1).view(16,7,4)
        q[:,0,:2]=torch.tensor([4.15,2.35],device='cuda')
        q[:,4,:2]=torch.tensor([4.05,1.8],device='cuda')
        r.start(3,initial=(q.view(16,28),wall[:1].repeat(16,1,1)))
        actions=torch.zeros_like(r.actions)
        actions[:,:,:3]=5
        actions[:,0,1]=8
        actions[::2,0,3]=1
        for _ in range(2):
            r.step(actions,torch.zeros_like(r.tie))
        self.assertTrue(r.active[::2,0,0].all())
        self.assertFalse(r.active[1::2].any())
        moved=r.q[:,4,1]-q[:,4,1]
        self.assertGreater(moved[::2].min().item(),.02)
        self.assertLess(moved[1::2].abs().max().item(),1.e-3)
