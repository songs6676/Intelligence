"""CUDA-only play loop. Host access is confined to setup, diagnostics and saved tapes."""
from functools import lru_cache

import numpy as np
import mujoco
from quadrant import Arena, reset, T, PREP, WIDTH
from ppo import Sampler, CHUNK, initial_states, summarize
from warp_rooms import Rooms, torch, cuda_array
from warp_model import template, wall_slots
import roster


def canonical(seeds, map_kind='quadrant',random_teams=False):
    """Import the old evaluation starts once. Training does not call Arena.reset."""
    arenas = {}
    qs, walls, present = [], [], []
    try:
        for seed in seeds:
            teams = roster.lineup(seed) if random_teams else (2,2)
            if teams not in arenas:
                arenas[teams] = Arena(quadrant=True,map_kind=map_kind,teams=teams)
            a = arenas[teams]
            reset(a,int(seed),False)
            q = np.zeros((7,4))
            q[a.entities] = a.d.qpos.reshape(-1,4)
            qs.append(q.ravel())
            present.append([i in a.players for i in range(4)])
            row = np.tile([-40.,-40.,-40.,.05,.05,.25],(wall_slots(map_kind),1))
            row[:len(a.walls),:2] = a.walls[:,:2]
            row[:len(a.walls),2] = .25
            row[:len(a.walls),3:5] = a.walls[:,2:]
            walls.append(row)
    finally:
        for a in arenas.values():
            a.env.close()
    start = cuda_array(np.array(qs),torch.float32),cuda_array(np.array(walls),torch.float32)
    return (*start,cuda_array(present,torch.bool)) if random_teams else start


class Schedule:
    """Optional balanced-layout curriculum, shared by both visibility arms."""
    def __init__(self,base,mode):
        self.base = base
        self.mode = mode
        self.estimate = torch.full_like(base,.5)
        self.count = torch.zeros_like(base)

    def weights(self):
        if self.mode!='balance':
            return self.base
        # Keep at least half of the original mass. Close games have high
        # priority, even if the original layout distribution is nonuniform.
        weight = self.base*(4.*self.estimate*(1.-self.estimate)+1.e-5)
        return .5*self.base + .5*weight/weight.sum()

    @torch.no_grad()
    def observe(self,layout,hidden):
        idx = layout.long()
        n = torch.zeros_like(self.count,dtype=torch.long)
        n.scatter_add_(0,idx,torch.ones_like(idx))
        # Hidden is a fraction of 48 steps. Sum integer counts independently
        # of reduction order for an exactly resumable schedule.
        ticks = torch.zeros_like(n)
        ticks.scatter_add_(0,idx,torch.round(hidden*(T-PREP)).long())
        p = ticks.float()/(n.clamp_min(1)*(T-PREP))
        self.estimate.lerp_(p,1.-.8**n.float())
        self.count.add_(n)

    def state(self):
        return dict(count=self.count,estimate=self.estimate)

    def restore(self,state):
        self.count.copy_(state['count'])
        self.estimate.copy_(state['estimate'])


class WarpWorlds:
    def __init__(self,n,mode,eval_maps,graph,deterministic=False,stable_eval=False,map_kind='quadrant',random_teams=False):
        self.training = Rooms(n,graph,deterministic,map_kind,random_teams)
        self.eval_maps = eval_maps
        self.initial = canonical(eval_maps,map_kind,random_teams) if eval_maps else None
        self.evaluation = Rooms(len(eval_maps),graph,stable_eval,map_kind,random_teams) if eval_maps else None
        self.schedule = Schedule(self.training.layouts.mass,mode)
        self.weights = self.schedule.weights()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        torch.cuda.synchronize()

    def begin_batch(self):
        self.weights = self.schedule.weights()
        self.outcomes = []

    def finish_batch(self):
        if not self.outcomes:
            return
        # Each arm saw the same cells and draws. Pool before the EMA to
        # prevent whichever arm ran last from influencing the next map more.
        results = torch.stack(self.outcomes)
        self.schedule.observe(self.training.layout.repeat(len(results)),results.flatten())


@lru_cache(maxsize=2)
def display_model(slots):
    return template({4:'quadrant',6:'rooms'}[slots])


def render_tape(states,walls,seed,god,present=None):
    # The browser's decorative 53-ray cones are generated only on export.
    # No CPU simulation, integration or reward calculation is used here.
    first = 6 + len(walls)
    m = display_model(len(walls))
    m.body_pos[6:first] = walls[:,:3]
    m.geom_size[5:first-1] = walls[:,3:]
    m.geom_aabb[5:first-1,3:] = walls[:,3:]
    m.geom_rbound[5:first-1] = np.linalg.norm(walls[:,3:],axis=1)
    d = mujoco.MjData(m)
    segments = walls[walls[:,2]>0][:,[0,1,3,4]].astype(float).round(4).tolist()
    frames = []
    roster_fields = {} if present is None else {'active':np.flatnonzero(present).tolist()}
    hidden = 0
    others = (np.arange(4)[:,None] - np.arange(1,4)) % 4
    for i,row in enumerate(states):
        poses,fov,active,locks,acts,ev = np.split(row,[28,52,64,66,86])
        poses = poses.reshape(7,4).astype(float)
        local = np.zeros((4,7),int)
        local[np.arange(4),np.arange(4)] = 1
        local[np.arange(4)[:,None],others] = fov.reshape(4,6)[:,:3]
        local[:,4:] = fov.reshape(4,6)[:,3:]
        seen = local.copy()
        if god:
            seen[:2] = 1
        if present is not None:
            for mask in (local,seen):
                mask[~present]=0
                mask[:,:4][:,~present]=0
        grip = np.where(active.reshape(4,3)>0,np.arange(4,7),-1).max(axis=1)
        found = bool(local[2:,:2].any())
        if i:
            assert found == bool(ev[4])
        hidden += int(i>PREP and not found)
        d.qpos[:] = poses.ravel()
        d.qpos.reshape(7,4)[:,:3] -= m.body_pos[first:first+7]
        # mj_fwdPosition also updates static geometry after changing walls.
        mujoco.mj_fwdPosition(m,d)
        fans = []
        for j in range(4):
            if present is not None and not present[j]:
                fans.append([])
                poses[j]=0
                continue
            theta = poses[j,3]-np.pi/2+np.linspace(-.375*np.pi,.375*np.pi,53)
            directions = np.column_stack([np.cos(theta),np.sin(theta),theta*0])
            hits = np.empty(53,np.int32)
            lengths = np.empty(53)
            mujoco.mj_multiRay(m,d,poses[j,:3],directions.ravel(),None,True,first+j,
                               hits,lengths,None,53,1.e6)
            fans.append(np.where(lengths<0,1.45,np.minimum(lengths,1.45)).round(3).tolist())
        frames.append(dict(**roster_fields,**({'map_kind':'rooms'} if len(walls)==6 else {}),
                           seed=int(seed),t=i,prep=PREP,end=T,hz=200/15,god=god,walls=segments,
                           poses=poses.round(5).tolist(),fans=fans,vis=seen.tolist(),local=local.tolist(),
                           actions=acts.reshape(4,5).astype(int).tolist() if i else None,
                           locks=locks.astype(int).tolist(),grip=grip.tolist(),found=found,
                           hidden=hidden,exposed=max(0,i-PREP)-hidden))
    return frames


def snapshot(r,all_rooms=False):
    rows=slice(None) if all_rooms else slice(0,1)
    result=torch.cat((torch.cat((r.poses[rows],r.q[rows,:,3:4]),2).flatten(1),r.fov[rows].flatten(1),
                      r.active[rows].flatten(1),(1+r.owners[rows]//2)*r.locked[rows],
                      r.actions[rows].flatten(1),r.event[rows]),dim=1)
    return result if all_rooms else result[0]


class WarpSampler(Sampler):
    @torch.no_grad()
    def audit(self,path,seeds,frames,stats):
        """Redo every policy choice on the recorded observations, without a new physics solve."""
        with np.load(path,allow_pickle=False) as src:
            obs = cuda_array(src['obs'])
            draws = cuda_array(src['draws'])
            events = src['events']
            actions = src['actions']
            presence = src.get('present')
            tape = render_tape(src['tape'],src['walls'],seeds[0],self.god,
                               None if presence is None else presence[0])
        n = len(seeds)
        assert tape==frames
        np.testing.assert_array_equal(actions.reshape(T,n,4,5)[:,0],
                                      [f['actions'] for f in frames[1:]])
        np.testing.assert_array_equal(events[:,0,4],[f['found'] for f in frames[1:]])
        self.state.zero_()
        predicted = torch.empty((T,n,4),device='cuda')
        replay = torch.empty_like(cuda_array(actions))
        for i in range(T):
            self.obs[0].copy_(obs[i])
            self.draws.copy_(draws[i])
            if self.graph:
                self.graph.replay()
                output = self.outputs
            else:
                output = self._forward()
            replay[i].copy_(output[0])
            predicted[i].copy_(output[2].reshape(n,4))
        np.testing.assert_array_equal(replay.cpu().numpy(),actions)
        assert summarize(seeds,events,predicted.cpu().numpy(),presence)==stats
        return int(T*(n*4 if presence is None else presence.sum()))

    @torch.no_grad()
    def collect(self,worlds,seeds,capture=False,archive=None,bank=None):
        evaluating = isinstance(seeds,list) and seeds==worlds.eval_maps
        r = worlds.evaluation if evaluating else worlds.training
        n = r.n
        assert len(seeds)==n and 4*n==self.obs.shape[1]
        seed = int(seeds[0])
        # Map generation uses the batch seed directly. Keep the policy draws
        # on a separate stream so early actions cannot reveal layout draws.
        generator = torch.Generator(device='cuda').manual_seed(seed if evaluating else seed ^ 0xA52901B3)
        r.start(seed,worlds.weights,worlds.initial if evaluating else None)
        self.state.zero_()
        x = self.obs.new_empty(T,4*n,WIDTH)
        moves = torch.empty((T,4*n,5),dtype=torch.uint8,device=x.device)
        logp = x.new_empty(T,4*n)
        pred = x.new_empty(T,4*n)
        events = x.new_empty(T,n,8)
        draws = torch.rand((T,n*4,5),device=x.device,generator=generator)
        ties = torch.rand((T,n,4,2),device=x.device,generator=generator)
        states = []
        tape = [snapshot(r)] if capture else None
        if bank is not None and capture:
            bank.tape=[snapshot(r,True)]
        for i in range(T):
            if bank is not None and i in bank.cuts:
                bank.save(i,r)
            if i%CHUNK==0:
                states.append(self.state.clone())
            self.obs[0].copy_(r.observation.view(4*n,WIDTH))
            x[i].copy_(self.obs[0])
            self.draws.copy_(draws[i])
            if self.graph:
                self.graph.replay()
                outputs = self.outputs
            else:
                outputs = self._forward()
            moves[i],logp[i],pred[i] = outputs
            events[i].copy_(r.step(moves[i].view(n,4,5),ties[i]))
            if capture:
                tape.append(snapshot(r))
                if bank is not None:
                    bank.tape.append(snapshot(r,True))
        if (r.error.any() | (r.tick!=T) | (x[PREP+1,:,10]<=x[0,:,10]).any()
                | ~x.isfinite().all() | ~logp.isfinite().all()).item():
            raise RuntimeError(f'Invalid CUDA rollout, batch discarded. Bad worlds {r.error.sum().item()}, '
                               f'overflow {r.overflow.unique().tolist()}, tick {r.tick.item()}, '
                               f'nonfinite inputs {(~x.isfinite()).sum().item()}, '
                               f'nonfinite logp {(~logp.isfinite()).sum().item()}')
        if not evaluating:
            worlds.outcomes.append(1.-events[PREP:,:,4].mean(0))
        seen = events[:,:,4].repeat_interleave(4,dim=1)
        data = (x,moves,logp,events[:,:,:4].reshape(T,n*4),seen,initial_states(states))
        event_array = events.cpu().numpy()
        presence = r.present.cpu().numpy() if r.random_teams else None
        stats = summarize(seeds,event_array,pred.view(T,n,4).cpu().numpy(),presence)
        if r.random_teams:
            # Filter trajectories before GAE, value scaling, PPO and the exposure probe.
            keep = r.present.flatten()
            h = data[-1].reshape(2,1,T//CHUNK,n*4,-1)[:,:,:,keep,:].flatten(2,3)
            data = (*(col[:,keep] for col in data[:-1]),h)
        if archive is not None:
            assert evaluating and capture
            tmp = archive.with_suffix('.part')
            with tmp.open('wb') as stream:
                np.savez_compressed(stream,obs=x.cpu().numpy(),actions=moves.cpu().numpy(),
                                    **({} if presence is None else {'present':presence}),
                                    events=event_array,draws=draws.cpu().numpy(),
                                    tape=torch.stack(tape).cpu().numpy(),walls=r.walls[0].cpu().numpy())
            tmp.replace(archive)
        frames = render_tape(torch.stack(tape).cpu().numpy(),r.walls[0].cpu().numpy(),
                             seed,self.god,None if presence is None else presence[0]) if capture else None
        return data,stats,frames
