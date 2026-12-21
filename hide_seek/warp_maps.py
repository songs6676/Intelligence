"""Batched layouts and device-side rejection sampling, in upstream grid units."""
from warp_model import torch, wp
import numpy as np


def catalogue():
    # One vertical wall [0,15] and one horizontal wall [15,29].
    # 0 means closed. A door removes two cells. Omit zero-length segments.
    layouts, grids, mass = [], [], []
    for v in range(14):
        for h in range(13):
            if not (v or h):
                continue
            segments = []
            grid = np.zeros((30,30),np.int32)
            for vertical, start, end, door in ((True,0,15,v),(False,15,29,h)):
                parts = [(start,end)] if not door else [(start,start+door-1),(start+door+2,end)]
                for lo,hi in parts:
                    if hi<=lo:
                        continue
                    mid, half = .1*(lo+hi+1), .1*(hi-lo)-.05
                    if vertical:
                        grid[15,lo:hi+1] = 1
                        segments.append([3.1,mid,.25,.05,half,.25])
                    else:
                        grid[lo:hi+1,15] = 1
                        segments.append([mid,3.1,.25,half,.05,.25])
            # Unused topology slots never participate in gameplay.
            layouts.append(segments + [[-40.,-40.,-40.,.05,.05,.25]]*(4-len(segments)))
            grids.append(grid)
            mass.append(.5/(13*12) if v and h else .25/(13 if v else 12))
    return np.array(layouts,np.float32),np.array(grids),np.array(mass,np.float32)


@wp.kernel
def spawn(seeds: wp.array[int], layout: wp.array[int], grids: wp.array3d[int], quadrant: int,
          present: wp.array2d[int], q: wp.array2d[float], failed: wp.array[int]):
    w = wp.tid()
    rng = wp.rand_init(seeds[w], 79)
    # Four 2-cell agents and three 3-cell objects. Each world owns its row.
    # Re-start the placement if an object cannot be placed in ten draws.
    for trial in range(32):
        success = bool(True)
        for i in range(7):
            if i < 4:
                if present[w,i] == 0:
                    q[w,4*i] = -8.0-4.0*float(i)
                    q[w,4*i+1] = -10.0
                    continue
            size = 2 if i < 4 else 3
            placed = bool(False)
            for attempt in range(10):
                x = int(0)
                y = int(0)
                if quadrant == 1 and (i == 2 or i == 3):
                    area = wp.randi(rng,0,3)
                    x = wp.randi(rng,15,27) if area == 2 else wp.randi(rng,1,12)
                    y = wp.randi(rng,1,12) if area == 0 else wp.randi(rng,15,27)
                elif quadrant == 1 and (i == 4 or i == 5):
                    x = wp.randi(rng,15,26)
                    y = wp.randi(rng,1,11)
                else:
                    x = wp.randi(rng,1,29-size)
                    y = wp.randi(rng,1,29-size)
                free = bool(True)
                for dx in range(size):
                    for dy in range(size):
                        if grids[layout[w],x+dx,y+dy] != 0:
                            free = False
                for j in range(i):
                    other = 2 if j < 4 else 3
                    xx = int(wp.floor(q[w,4*j]*5.0))
                    yy = int(wp.floor(q[w,4*j+1]*5.0))
                    if x < xx+other and xx < x+size and y < yy+other and yy < y+size:
                        free = False
                if free:
                    q[w,4*i] = 0.2*float(x)+0.1*wp.randf(rng)
                    q[w,4*i+1] = 0.2*float(y)+0.1*wp.randf(rng)
                    placed = True
                    break
            if not placed:
                success = False
                break
        if success:
            failed[w] = 0
            return
    failed[w] = 1


class Layouts:
    def __init__(self, map_kind='quadrant'):
        self.quadrant = int(map_kind == 'quadrant')
        if map_kind == 'rooms':
            from room_maps import catalogue as room_catalogue
            walls,grids,mass = room_catalogue()
        else:
            walls,grids,mass = catalogue()
        self.walls = torch.as_tensor(walls,device='cuda')
        self.mass = torch.as_tensor(mass,device='cuda')
        self.grids = wp.array(grids, dtype=int)

    def sample(self,n,seed,weights=None,present=None):
        generator = torch.Generator(device='cuda').manual_seed(seed)
        prob = self.mass if weights is None else weights
        # Inverse CDF with paired draws in the two visibility arms.
        u = torch.rand(n,device='cuda',generator=generator)
        cdf = prob.cumsum(0)
        layout = torch.searchsorted(cdf,u*cdf[-1],out_int32=True).clamp_max_(len(prob)-1)
        seeds = torch.randint(0,2**31-1,(n,),dtype=torch.int32,device='cuda',generator=generator)
        q = torch.zeros((n,28),device='cuda')
        fail = torch.empty_like(seeds)
        players = torch.ones((n,4),device='cuda',dtype=torch.int32) if present is None else present.int()
        wp.launch(spawn,dim=n,inputs=[wp.from_torch(seeds),wp.from_torch(layout),self.grids,self.quadrant,
                                      wp.from_torch(players),wp.from_torch(q),wp.from_torch(fail)])
        if fail.any().item():
            raise RuntimeError('No collision-free spawn found')
        return layout,q,self.walls[layout.long()]
