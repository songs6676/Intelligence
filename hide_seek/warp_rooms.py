"""Device resident MuJoCo Warp hide and seek. One batch is one synchronous match."""
from warp_model import torch, wp, mjw, create, Rays, wall_slots
from warp_maps import Layouts
from quadrant import T, PREP, WIDTH
from arena import SUBSTEPS
from math import pi


def cuda_array(x, dtype=None):
    return torch.as_tensor(x,device='cuda',dtype=dtype)


class Rooms:
    """All state buffers live on one Torch/Warp stream. No per-tick host reads."""
    @torch.no_grad()
    def __init__(self, n, graph=True, deterministic=False, map_kind='quadrant',random_teams=False):
        self.first = first = 6 + wall_slots(map_kind)
        self.wall_bodies = slice(6,first)
        self.wall_geoms = slice(5,first-1)
        self.n = n
        wp.init()
        self.ws = wp.stream_from_torch(torch.cuda.current_stream())
        with wp.ScopedStream(self.ws):
            self.m,self.d = m,d = create(n,map_kind)
            m.opt.deterministic = deterministic
            self.rays = r = Rays(n,first)
            self.layouts = Layouts(map_kind)
            self.q = wp.to_torch(d.qpos).view(n,7,4)
            self.vel = wp.to_torch(d.qvel).view(n,7,4)
            self.ctrl = wp.to_torch(d.ctrl).view(n,4,3)
            self.poses = wp.to_torch(d.xpos)[:,first:first+7]
            self.geom = wp.to_torch(d.geom_xpos)
            self.weld = wp.to_torch(m.eq_data).view(n,4,3,12)
            self.active = wp.to_torch(d.eq_active).view(n,4,3)
            self.limits = wp.to_torch(m.jnt_range)[:,16:24].view(n,2,4,2)
            self.half = wp.to_torch(m.geom_size)[:,first+11:first+14]
            self.origins = wp.to_torch(r.origin).view(n,4,36,3)
            self.vectors = wp.to_torch(r.direction).view(n,4,36,3)
            self.hits = wp.to_torch(r.ids).view(n,4,36)
            self.dist = wp.to_torch(r.dist).view(n,4,36)
            self.overflow = wp.to_torch(d.overflow)
            self.gbody = wp.to_torch(m.geom_bodyid)
            self.joints = wp.to_torch(d.qpos)
            self.warmstart = wp.to_torch(d.qacc_warmstart)
            self.sim_time = wp.to_torch(d.time)
        self.tick = torch.zeros((),device='cuda')
        self.players = torch.arange(4,device='cuda')
        self.random_teams = random_teams
        self.present = torch.ones(n,4,dtype=torch.bool,device='cuda')
        self.blue = self.players < 2
        self.others = (self.players[:,None] - self.players[None,:3] - 1) % 4
        self.entities = torch.cat((self.others,torch.arange(4,7,device='cuda').expand(4,-1)),1)
        self.geom_idx = cuda_array([first+i for i in (-1,2,5,8,11,12,13)])
        self.observation = torch.zeros(n,4,WIDTH,device='cuda')
        self.fov = torch.zeros(n,4,6,dtype=torch.bool,device='cuda')
        self.owners = torch.zeros(n,2,dtype=torch.long,device='cuda')
        self.locked = torch.zeros_like(self.owners,dtype=torch.bool)
        self.event = torch.zeros(n,8,device='cuda')
        self.actions = torch.empty(n,4,5,device='cuda',dtype=torch.uint8)
        self.tie = torch.empty(n,4,2,device='cuda')
        self.unlock = cuda_array([-1.e6,1.e6])
        self.team = cuda_array([1.,1.,-1.,-1.])
        self.first_boxes = torch.empty((n,2,2),device='cuda')
        self.error = torch.zeros(n,device='cuda',dtype=torch.bool)
        angles = torch.arange(30,device='cuda') * (pi/15)
        self.vectors[:,:,:30] = torch.stack((angles.cos(),angles.sin(),angles*0),-1)
        self.g_act = self.g_obs = self.physics = None
        self.start(17)
        self.actions.fill_(5)
        self.actions[...,3:] = 0
        self.tie.fill_(.5)
        self._act()
        with wp.ScopedStream(self.ws):
            mjw.step(m,d)
            self._after()
            with wp.ScopedStream(wp.Stream('cuda:0')):
                with wp.ScopedCapture() as cap:
                    mjw.step(m,d)
            self.physics = cap.graph
        if graph:
            # Torch owns temporary buffers inside each capture. Warp launches
            # kinematics and rays on this exact stream, with no CPU roundtrip.
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side), wp.ScopedStream(wp.stream_from_torch(side)):
                self._act()
                self._after()
                self.g_act,self.g_obs = torch.cuda.CUDAGraph(),torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.g_act,stream=side):
                    self._act()
                with torch.cuda.graph(self.g_obs,stream=side):
                    self._after()
            torch.cuda.current_stream().wait_stream(side)
        self.start(17)

    @torch.no_grad()
    def start(self,seed,weights=None,initial=None):
        with wp.ScopedStream(self.ws):
            if initial is None:
                if self.random_teams:
                    # A separate RNG gives both arms identical teams independent of the map draws.
                    g = torch.Generator(device='cuda').manual_seed(seed ^ 0x5ED32)
                    offset = torch.randint(4,(),generator=g,device='cuda')
                    codes = (torch.randperm(self.n,generator=g,device='cuda')+offset)%4
                    self.present[:,1] = codes>=2
                    self.present[:,3] = codes%2==1
                self.layout,q,walls = self.layouts.sample(self.n,seed,weights,self.present)
            else:
                q,walls = initial[:2]
                if self.random_teams:
                    self.present.copy_(initial[2])
                self.layout = None
            self.walls = walls
            m,d = self.m,self.d
            mjw.reset_data(m,d)
            self.joints.copy_(q)
            if self.random_teams:
                # CUDA graphs use a fixed body count. Keep unused bodies outside the arena.
                for i in (1,3):
                    self.q[:,i,0].masked_fill_(~self.present[:,i],-8.-4.*i)
                    self.q[:,i,1].masked_fill_(~self.present[:,i],-10.)
            # MJWarp caches static world transforms. Update both the model and
            # cached data, as well as broad-phase bounds and narrow-phase sizes.
            wp.to_torch(m.body_pos)[:,self.wall_bodies] = walls[:,:,:3]
            wp.to_torch(d.xpos)[:,self.wall_bodies] = walls[:,:,:3]
            self.geom[:,self.wall_geoms] = walls[:,:,:3]
            wp.to_torch(m.geom_size)[:,self.wall_geoms] = walls[:,:,3:]
            wp.to_torch(m.geom_aabb)[:,self.wall_geoms,1] = walls[:,:,3:]
            wp.to_torch(m.geom_rbound)[:,self.wall_geoms] = walls[:,:,3:].norm(dim=2)
            self.active.zero_()
            self.owners.zero_()
            self.locked.zero_()
            self.limits.copy_(self.unlock)
            self.tick.zero_()
            self.error.zero_()
            self.event.zero_()
            self._observe()
            self.first_boxes.copy_(self.poses[:,4:6,:2])
        return self.observation

    # 28 slide/yaw coordinates, no activation states or external actuators.
    # The lock belongs to a player, the grip is a particular relative weld.
    _resume_fields = ('joints','vel','ctrl','warmstart','sim_time','weld','active',
                      'owners','locked','limits','first_boxes','event','actions')

    def checkpoint(self):
        return {name:getattr(self,name).clone() for name in
                (*self._resume_fields,'walls','layout','tick','present')}

    @torch.no_grad()
    def restore(self,source,indices):
        """Restart the selected worlds, preserving the absolute game clock."""
        with wp.ScopedStream(self.ws):
            q=source['joints'][indices]
            self.start(0,initial=(q,source['walls'][indices],source['present'][indices]))
            self.layout=source['layout'][indices]
            self.tick.copy_(source['tick'])
            for name in self._resume_fields:
                if name!='joints':
                    getattr(self,name).copy_(source[name][indices])
            self._observe()
        return self.observation

    def _observe(self):
        mjw.kinematics(self.m,self.d)
        q,v = self.q,self.vel
        src = self.poses[:,:4,None,:]
        self.origins.copy_(src)
        delta = self.geom[:,self.geom_idx[self.entities]] - src
        self.vectors[:,:,30:] = torch.nn.functional.normalize(delta,dim=-1)
        self.rays.cast(self.m,self.d)
        # As in the original wrappers, the cone uses slide coordinates while
        # physical occlusion uses geom centres and accepts hits on agent arms.
        xy = q[:,self.entities,:2]-q[:,:4,None,:2]
        yaw = q[:,:4,3:4]
        cone = (xy[...,0]*yaw.sin()-xy[...,1]*yaw.cos()) >= .38268343236509 * xy.norm(dim=-1)
        hits = self.hits[:,:,30:]
        self.fov.copy_(cone & (hits>=0) & (self.gbody[hits.long().clamp_min(0)] == self.entities+self.first))
        if self.random_teams:
            missing = ~self.present[:,self.others]
            self.fov.logical_and_(self.present[...,None])
            self.fov[:,:,:3].masked_fill_(missing,False)
        out = self.observation
        k = self.tick.div(PREP+1.e-5).clamp_max(1.)
        feat = torch.cat((q[:,:,:3]/6, q[:,:,3:].cos(), q[:,:,3:].sin(), v/5),-1)
        out[:,:,:9] = feat[:,:4]
        out[:,:,9] = self.blue
        out[:,:,10] = k
        lidar = self.dist[:,:,:30]
        out[:,:,11:41] = torch.where(lidar<0,1.,lidar/6)
        out[:,:,41:74] = out[:,:,:11][:,self.others].flatten(2)
        box = out[:,:,74:98].view(self.n,4,2,12)
        box[:,:,:,:9] = feat[:,None,4:6]
        box[:,:,:,9] = self.locked[:,None] & (self.owners[:,None]==self.players[:,None])
        box[:,:,:,10] = self.locked[:,None] & ((self.owners[:,None]<2)==self.blue[:,None])
        box[:,:,:,11] = self.locked[:,None]
        out[:,:,98:107] = feat[:,6:7]
        out[:,:,-6:] = self.fov
        if self.random_teams:
            out[:,:,-6:-3].masked_fill_(missing,-1.)
            out[:,:,41:74].view(self.n,4,3,11).masked_fill_(missing[...,None],0.)
            out[:,:,9].masked_fill_(~self.present,-1.)

    def _act(self):
        a = self.actions
        play = self.blue | (self.tick>=PREP)
        self.ctrl.copy_((a[:,:,:3].float()-5.)*.18*play[:,None])
        if self.random_teams:
            self.ctrl.mul_(self.present[...,None])
        q = self.q
        delta = self.poses[:,None,4:] - self.poses[:,:4,None]
        def rotate_back(angle):
            x,y,z = delta.unbind(-1)
            c,s = angle.cos(),angle.sin()
            return torch.stack((x*c+y*s, y*c-x*s, z), -1)
        rel = rotate_back(q[:,None,4:,3])
        dist = (rel.abs()-self.half[:,None]).clamp_min_(0.).norm(dim=-1)
        near = (dist<=.25) & self.fov[:,:,3:]
        eligible = near & (a[:,:,3:4]==1) & play[:,None]
        choice = dist.masked_fill(~eligible,float('inf')).argmin(-1,keepdim=True)
        grabbing = eligible & (choice==self.players[:3])
        fresh = grabbing & ~self.active
        self.active.copy_(grabbing)
        # Weld parameters use (x,y,z) in the gripper frame and a wxyz
        # quaternion. All seven rigid bodies are constrained to yaw only.
        yaw = q[:,:4,3:4]
        angle = (q[:,None,4:,3]-yaw)*.5
        c = angle.cos()
        s = angle.sin()
        quat = torch.stack((c.abs(),s*0.,s*0.,torch.where(c<0,-s,s)), -1)
        self.weld[:,:,:,:3] = 0.
        pose = torch.cat((rotate_back(yaw),quat),-1)
        self.weld[:,:,:,3:10] = torch.where(fresh[...,None],pose,self.weld[:,:,:,3:10])
        # Faithful all_lock_team_specific. Original code keeps the last
        # owner after release and initialises that index to agent zero.
        want = (a[:,:,4:5]==1) & play[:,None]
        allowed = (self.owners[:,None]<2)==self.blue[:,None]
        release = (near[:,:,:2] & ~want & allowed).any(1)
        votes = near[:,:,:2] & want
        acquire = votes.any(1) & ~release & ~self.locked
        winner = self.tie.masked_fill(~votes,-1.).argmax(1)
        self.owners.copy_(torch.where(acquire,winner,self.owners))
        self.locked.copy_((self.locked & ~release)|acquire)
        bounds = torch.where(acquire[:,:,None,None],q[:,4:6,:,None],self.limits)
        self.limits.copy_(torch.where(self.locked[:,:,None,None],bounds,self.unlock))

    def _after(self):
        self.tick.add_(1)
        self._observe()
        visible = self.fov[:,2:,:3] & (self.others[2:]<2)
        seen = visible.any((1,2))
        reward = (1.-2.*seen.float())[:,None]*self.team
        outside = (self.poses[:,:,:2]-3.).abs().gt(2.9).any(2)
        reward.masked_fill_(outside[:,:4] | outside[:,4:].any(1,keepdim=True),-10.)
        if self.random_teams:
            reward.masked_fill_(~self.present,0.)
        self.event[:,:4] = reward*(self.tick>PREP)
        self.event[:,4] = seen
        self.event[:,5] = self.active[:,:2].any((1,2))
        self.event[:,6] = (self.locked & (self.owners<2)).any(1)
        moved = (self.poses[:,4:6,:2]-self.first_boxes).norm(dim=-1).amax(1)
        self.event[:,7] = moved*(self.tick==PREP)
        self.error.logical_or_((self.overflow!=0) | ~self.joints.isfinite().all(1))

    @torch.no_grad()
    def step(self,actions,tie):
        self.actions.copy_(actions)
        self.tie.copy_(tie)
        if self.g_act is not None:
            self.g_act.replay()
        else:
            self._act()
        for _ in range(SUBSTEPS):
            wp.capture_launch(self.physics,stream=self.ws)
        if self.g_obs is not None:
            self.g_obs.replay()
        else:
            with wp.ScopedStream(self.ws):
                self._after()
        return self.event
