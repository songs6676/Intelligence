"""Reference 2v2 quadrant. Only the parent process imports torch."""
import multiprocessing as mp
import random
import traceback
import numpy as np
from arena import Arena, ENTITIES, QUADRANT_STEPS as T, QUADRANT_PREP as PREP

BINS = (11, 11, 11, 2, 2)
WIDTH = 11 + 30 + 3*11 + 2*12 + 9 + 6


def pack(raw):
    """One unmasked observation per player, followed by the six physical masks."""
    x = np.empty((4, WIDTH), dtype=np.float32)
    def agents(out, a):
        out[..., :3] = a[..., :3] / 6
        out[..., 3] = np.cos(a[..., 3])
        out[..., 4] = np.sin(a[..., 3])
        out[..., 5:9] = a[..., 4:8] / 5
        out[..., 9:] = a[..., 8:]
    agents(x[:, :11], raw['observation_self'])
    x[:, 11:41] = raw['lidar'][..., 0] / 6
    agents(x[:, 41:74].reshape(4, 3, 11), raw['agent_qpos_qvel'])
    for name, dest in [('box_obs', x[:, 74:98].reshape(4, 2, 12)),
                       ('ramp_obs', x[:, 98:107].reshape(4, 1, 9))]:
        dest[:] = raw[name]
        dest[..., :3] /= 6
        dest[..., 5:9] /= 5
    x[:, -6:] = np.concatenate([raw[key] for _, key in ENTITIES], axis=1)
    if 'present' in raw:
        from arena import OTHERS
        missing = ~raw['present'][OTHERS]
        x[:, -6:-3][missing] = -1
        x[:, 41:74].reshape(4,3,11)[missing] = 0
        x[~raw['present'],9] = -1
    return x


def decode(c):
    return dict(action_movement=c[:, :3].copy(), action_pull=c[:, 3].copy(),
                action_glueall=c[:, 4].copy())


def reset(a, seed, god):
    random.seed(seed)
    np.random.seed(seed)
    a.god = god
    a.reset(seed)


def worker(pipe, shared, index):
    # One arena per process. In particular, the lock tie breaker uses process-local RNG.
    data = np.frombuffer(shared, dtype=np.float32).reshape(-1, 4*WIDTH+8)[index]
    try:
        a = Arena(quadrant=True)
        while True:
            msg = pipe.recv()
            if msg is None:
                break
            seed, god, capture = msg
            reset(a, seed, god)
            box_start = a.pos[4:6,:2].copy()
            frames = [a.state()] if capture else None
            data[:-8] = pack(a.raw).ravel()
            pipe.send_bytes(b'')
            for t in range(T):
                actions = np.frombuffer(pipe.recv_bytes(), dtype=np.uint8).reshape(4,5)
                rewards, done = a.step(decode(actions))
                if done != (t == T-1):
                    raise RuntimeError('Unexpected episode termination')
                if not done:
                    data[:-8] = pack(a.raw).ravel()
                data[-8:-4] = rewards
                data[-4:] = (a.local[2:,:2].any(), a.d.eq_active[:2].any(),
                             (a.locks.obj_locked & (a.locks.which_locked < 2)).any(),
                             np.linalg.norm(a.pos[4:6,:2]-box_start, axis=-1).max() if t==PREP-1 else 0.)
                if capture:
                    frames.append(a.state())
                pipe.send_bytes(b'')
            if capture:
                pipe.send(frames)
        a.env.close()
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass
    except Exception:
        pipe.send_bytes(traceback.format_exc().encode())
    finally:
        pipe.close()


class Worlds:
    """Synchronous on-policy sampling. Pipes fence access to per-worker shared rows."""
    def __init__(self, count):
        ctx = mp.get_context('spawn')
        self.shared = ctx.RawArray('f', count*(4*WIDTH+8))
        self.rows = np.frombuffer(self.shared, dtype=np.float32).reshape(count,-1)
        self.pipes, self.processes = [], []
        try:
            for i in range(count):
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=worker, args=(child,self.shared,i), daemon=True)
                proc.start()
                child.close()
                self.pipes.append(parent)
                self.processes.append(proc)
        except BaseException:
            self.close()
            raise

    def _wait(self):
        for pipe in self.active:
            if not pipe.poll(90):
                raise TimeoutError("MuJoCo worker stalled")
            error = pipe.recv_bytes()
            if error:
                raise RuntimeError(error.decode())

    def start(self, seeds, god, capture=False):
        n = len(seeds)
        if not 0 < n <= len(self.pipes):
            raise ValueError('Invalid number of worlds')
        self.active = self.pipes[:n]
        for i, pipe in enumerate(self.active):
            pipe.send((int(seeds[i]),god,capture and i==0))
        self._wait()
        # Keep the worker dimension: reward columns separate neighbouring worlds.
        # Flattening across them would freeze the observation at reset.
        obs = self.rows[:n,:-8].reshape(n,4,WIDTH)
        assert np.shares_memory(obs,self.rows)
        return obs

    def step(self, actions):
        for pipe, row in zip(self.active, actions, strict=True):
            pipe.send_bytes(row.tobytes())
        self._wait()
        return self.rows[:len(self.active),-8:]

    def trace(self):
        return self.pipes[0].recv()

    def close(self):
        for pipe in self.pipes:
            pipe.close()
        for proc in self.processes:
            proc.join(timeout=1)
            if proc.is_alive():
                proc.terminate()
                proc.join()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
