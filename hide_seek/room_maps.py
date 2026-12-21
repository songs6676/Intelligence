"""Random rooms shared by the interactive arena and batched Warp training."""
from collections import deque
from functools import lru_cache

import numpy as np
from scipy.ndimage import label

import arena  # Register the vendored environment paths even on standalone import.
from mae_envs.modules import EnvModule
from mae_envs.modules.walls import (outside_walls, choose_new_split, split_walls,
                                    add_walls_to_grid, walls_to_mujoco)


SLOTS = 6  # Three cuts, split into at most two pieces each.
HELD_OUT = (1, 7, 9, 28, *range(9001, 9033))


def walkable(grid):
    # A character occupies two cells on each axis. Test the entire footprint.
    return (grid[:-1, :-1] + grid[1:, :-1] + grid[:-1, 1:] + grid[1:, 1:]) == 0


@lru_cache(maxsize=128)
def layout(seed):
    """Use the upstream splitter. A seed fixes walls independently of spawn retries."""
    rng = np.random.RandomState(seed)
    count = 2 + (seed + 1) % 3
    for _ in range(32):
        walls = outside_walls(30)
        for _ in range(count - 1):
            cut = choose_new_split(walls, 6, random_state=rng)
            if cut is None:
                break
            walls.append(cut)
        if len(walls) != count + 3:
            continue
        grid = np.zeros((30, 30), dtype=np.int32)
        add_walls_to_grid(grid, walls)
        if label(walkable(grid))[1] != count:
            continue
        parts, doors = split_walls(walls[4:], 2, random_state=rng)
        if len(doors) != count - 1:
            continue
        walls = walls[:4] + parts
        grid.fill(0)
        add_walls_to_grid(grid, walls)
        if label(walkable(grid))[1] == 1:
            return walls, grid, count
    raise RuntimeError(f'No connected layout for seed {seed}')


def geometry(walls):
    # Same grid-to-MuJoCo conversion as walls_to_mujoco, with unused slots below ground.
    row = np.tile(np.array([-40., -40., -40., .05, .05, .25], np.float32), (SLOTS, 1))
    for i, w in enumerate(walls[4:]):
        lo, hi = np.asarray(w.pt1), np.asarray(w.pt2)
        row[i, :3] = [*(.1 * (lo + hi + 1)), .25]
        row[i, 3 + int(w.is_vertical)] = .1 * abs(hi - lo).sum() - .05
    return row


@lru_cache(maxsize=1)
def catalogue():
    """Equal prior mass for two, three and four rooms. No repeated wall sets."""
    used = {layout(s)[1].tobytes() for s in HELD_OUT}
    plans, grids = [], []
    for rooms in (2, 3, 4):
        seed = 30000 + (rooms - 3) % 3
        for _ in range(256):
            while True:
                walls, grid, count = layout(seed)
                seed += 3
                assert rooms == count
                key = grid.tobytes()
                if key not in used:
                    used.add(key)
                    break
            plans.append(geometry(walls))
            grids.append(grid)
    return np.stack(plans), np.stack(grids), np.full(len(plans), 1/len(plans), np.float32)


class RoomWalls(EnvModule):
    def build_world_step(self, env, floor, floor_size):
        walls, grid, self.count = layout(self.seed)
        walls_to_mujoco(floor, floor_size, env.grid_size, walls, friction=.01)
        env.placement_grid[:] = grid
        self.grid = grid
        return True


class Patrol:
    """Only for scripted players. Route around static walls, never query hidden targets."""
    def __init__(self, grid):
        self.free = walkable(grid)
        self.cells = np.argwhere(self.free)
        self.targets = [self.nearest(np.array(p)) for p in
                        ((.5, .5), (5.5, 5.5), (.5, 5.5), (5.5, .5))]
        self.paths = {}
        self.index = [0, 2, 1, 3]

    def nearest(self, pos):
        i = np.square(self.cells - (pos * 5 - 1)).sum(1).argmin()
        return tuple(self.cells[i])

    @staticmethod
    def centre(cell):
        return (np.asarray(cell) + 1) * .2

    def route(self, goal):
        if goal not in self.paths:
            parent = {goal: goal}
            queue = deque([goal])
            while queue:
                x, y = cur = queue.popleft()
                for cell in ((x-1,y), (x+1,y), (x,y-1), (x,y+1)):
                    if self.free[cell] and cell not in parent:
                        parent[cell] = cur
                        queue.append(cell)
            self.paths[goal] = parent
        return self.paths[goal]

    def direction(self, i, pos):
        target = self.targets[self.index[i]]
        if np.linalg.norm(self.centre(target) - pos) < .35:
            self.index[i] = (self.index[i] + 1) % len(self.targets)
            target = self.targets[self.index[i]]
        parent = self.route(target)
        cur = self.nearest(pos)
        nxt = parent[cur]
        # A small lookahead avoids stopping at each grid centre.
        if np.linalg.norm(self.centre(nxt) - pos) < .18:
            nxt = parent[nxt]
        return self.centre(nxt) - pos
