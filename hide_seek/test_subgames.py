"""Isolation of rewards, curriculum priorities and memory reconstruction."""
import importlib.util
import unittest
from recurrent import torch,Model
from ppo import gae,split_gae,update,optimizer
from subgames import priority,probabilities,Bank


class PriorityTest(unittest.TestCase):
    def test_teams_and_probabilities(self):
        old=torch.zeros(12)
        new=torch.tensor([[0.,0.,0.,0.],[2.,2.,-2.,-2.],[3.,3.,3.,3.]])
        s=priority(old,new)
        torch.testing.assert_close(s,torch.tensor([0.,4.,9.]))
        torch.testing.assert_close(priority(new,new),torch.tensor([0.,0.,9.]))
        p=probabilities(s,'subgame')
        self.assertGreater(p[2],p[1])
        self.assertGreater(p.min(),0)
        self.assertAlmostEqual(float(p.sum()),1.,places=6)
        torch.testing.assert_close(probabilities(s,'uniform'),probabilities(old[:3],'subgame'))

    def test_no_bootstrap_across_branches(self):
        r=torch.zeros(80,2)
        r[60]=10.
        values=torch.randn(80,2)
        z=split_gae(r,values,[60,20])
        torch.testing.assert_close(z[:60],gae(r[:60],values[:60]))
        torch.testing.assert_close(z[60:],gae(r[60:],values[60:]))
        self.assertFalse(torch.equal(z[:60],gae(r,values)[:60]))


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('mujoco_warp'),
                     'optional MuJoCo Warp + CUDA required')
class RestoreTest(unittest.TestCase):
    def test_branch_and_ppo(self):
        from warp_rollout import WarpWorlds,WarpSampler
        torch.manual_seed(168)
        torch.set_num_threads(1)
        n=16
        with WarpWorlds(n,'subgame',[],True) as w:
            r=w.training
            model=Model().cuda()
            opt=optimizer(model)
            rng=torch.Generator(device='cuda').manual_seed(88)
            s=WarpSampler(model,False,n)
            w.begin_batch()
            bank=Bank('subgame')
            data,_,_=s.collect(w,range(300,300+n),bank=bank)
            update(model,opt,data,False,rng,256,bank=bank)
            w.finish_batch()
            source=data[0].clone()
            w.begin_batch()
            new,starts,report=bank.collect(s,r,951)
            self.assertEqual([a for a,_ in starts],[20,60])
            self.assertEqual([a['steps'] for a in report],[60,20])
            for j,k in [(0,20),(60,60)]:
                ids,ha,hv,_,_=bank.draws[k]
                players=(4*ids[:,None]+torch.arange(4,device='cuda')).flatten()
                prefix=source[:k,players]
                with torch.no_grad():
                    for net,memory in [(model.actor,ha),(model.critic,hv)]:
                        # cuDNN chooses different float32 kernels at lengths
                        # 10 and 60. Check the actual chunking independently.
                        state=None
                        for seg in prefix.split(10):
                            _,state,_=net(seg,state)
                        torch.testing.assert_close(memory,torch.stack(state),atol=1e-5,rtol=1e-4)
                        _,whole,_=net(prefix)
                        torch.testing.assert_close(memory,torch.stack(whole),atol=1e-4,rtol=1e-4)
                torch.testing.assert_close(new[0][j],source[k,players],atol=1e-5,rtol=0)
                self.assertTrue(torch.equal(new[5][:,:,j//10*n*4:(j//10+1)*n*4],ha))
                r.restore(bank.scenes[k],ids)
                for name in r._resume_fields:
                    self.assertTrue(torch.equal(getattr(r,name),bank.scenes[k][name][ids]),name)
                self.assertEqual(int(r.tick),k)
            self.assertFalse(new[3][:12].any())
            self.assertTrue((new[3][12:]!=0).all())
            self.assertTrue(torch.equal(source,data[0]))
            before=model.actor.output.weight.detach().clone()
            update(model,opt,new,False,rng,256,starts=starts)
            self.assertFalse(torch.equal(before,model.actor.output.weight))
            w.finish_batch()

    def test_active_weld_and_owned_lock(self):
        from warp_rollout import Rooms
        r=Rooms(4)
        r.start(221)
        r.tick.fill_(20)
        r.locked[1,0]=True
        r.owners[1,0]=1
        r.limits[1,0]=r.q[1,4,:,None]
        r.active[1,0,1]=True
        r.weld[1,0,1,3:6]=r.poses[1,5]-r.poses[1,0]
        r.weld[1,0,1,6:10]=torch.tensor([1.,0.,0.,0.],device='cuda')
        saved=r.checkpoint()
        r.start(911)
        ids=torch.tensor([1,1,2,0],device='cuda')
        r.restore(saved,ids)
        self.assertTrue(r.active[:2,0,1].all() and r.locked[:2,0].all())
        self.assertFalse(r.active[2:].any() or r.locked[2:].any())
        self.assertTrue((r.owners[:2,0]==1).all())
        self.assertTrue(torch.equal(r.limits[:2,0,:4,0],r.q[:2,4]))
        self.assertTrue(torch.equal(r.weld[0],saved['weld'][1]))
        r.q[0,0,0]+=1
        self.assertTrue(torch.equal(r.q[1].flatten(),saved['joints'][1]))
