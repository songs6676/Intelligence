"""Map real MuJoCo bodies to stable policy slots and assist live players."""
import math
import numpy as np
import mujoco


PLAYERS = [0, 2]
ENTITIES = [0, 2, 4, 5, 6]
SPEED = 1.45


def expand(raw, players=PLAYERS):
    # Translate circular ordering among actual bodies to the four policy slots.
    ids = np.asarray(players)
    others = ids[(np.arange(len(ids))[:,None]-np.arange(1,len(ids))) % len(ids)]
    columns = (ids[:,None] - others - 1) % 4
    out = {}
    for name, x in raw.items():
        if name in ('mask_aa_obs', 'agent_qpos_qvel'):
            y = np.zeros((4, 3, *x.shape[2:]), dtype=x.dtype)
            y[ids[:,None], columns] = x
        else:
            y = np.zeros((4, *x.shape[1:]), dtype=x.dtype)
            y[ids] = x
        out[name] = y
    out['present'] = np.isin(np.arange(4), ids)
    return out


def install(base, tutorial, count=2):
    # Install only on this match's backend, before the initial lidar/mask pass.
    generate = base.get_sim

    def live_sim(seed):
        sim = generate(seed)
        m, d = sim._m, sim._d
        if tutorial and seed == 1:
            # A crate in front of blue, a ramp to the left against the low wall.
            d.qpos[12:14] = [5.32-.25, 2.31-.25]
            d.qpos[16:20] = [4.20-.25, 2.79-.25, 0., math.pi]

        # The model uses semi-implicit Euler with x/y slide joints. Project
        # both the velocity and its 5 ms displacement before the next contact
        # solve. A velocity-only clamp leaves the impulse in this frame's pose.
        assert m.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER
        def step():
            for _ in range(sim.nsubsteps):
                mujoco.mj_step(m, d)
                for j in range(0, 4*count, 4):
                    v = d.qvel[j:j+2]
                    speed = math.hypot(*v)
                    if speed > 1.6:
                        scale = 1.6/speed
                        d.qpos[j:j+2] -= (1.-scale)*m.opt.timestep*v
                        v *= scale
        sim.step = step
        return sim
    base.get_sim = live_sim


def drive(a, action):
    """Convert intent to velocity targets, also for AI actions at full throttle."""
    d, m = a.d, a.m
    movement = action['action_movement'] = action['action_movement'].astype(float)
    az = a.yaw[6]
    forward = np.array([math.sin(az), -math.cos(az)])
    right = np.array([-forward[1], forward[0]])
    held = bool(np.any(d.eq_active & (m.eq_obj2id == a.ids[6])))
    # Unheld ramps resist sliding and spinning. Restore mobility for carrying.
    m.dof_damping[-4:] = [.1,.1,.1,.1] if held else [450.,450.,.1,65.]
    for j, slot in enumerate(a.players):
        if d.eq_active[j] or action['action_pull'][slot]:
            movement[slot,2] = np.clip(movement[slot,2], 3., 7.)
        direction = movement[slot,:2]-5
        strength = math.hypot(*direction)
        target = direction * (SPEED / max(strength, 1.))
        offset = a.pos[slot] - a.pos[6]
        along = offset[:2] @ forward
        side = offset[:2] @ right
        # Support weight on the 45 degree incline. No help through its sides,
        # the high vertical face or from a carried ramp.
        on_slope = (not held and abs(side) < .265 and -.36 < along < .265
                    and -.12 < offset[2]-along-.21 < .17 and offset[2] < .40)
        up = target @ forward
        assist = (slot<2 or a.tick>=a.prep) and on_slope and up >= -.05 and (up > .05 or along > -.29)
        d.qfrc_applied[4*j+2] = -m.opt.gravity[2]*.93 if assist else 0.
        velocity = d.qvel[4*j:4*j+2]
        # Live actuator limits are ±0.9 with gear 100, i.e. 18 N per bin.
        # Compensate for floor friction only on the ground, never in flight.
        on_floor = a.pos[slot,2] < .165 and not assist
        force = (15 if on_floor else 10)*target + 26*(target-velocity)
        movement[slot,:2] = 5 + np.clip(force/18, -3, 3)
    return {key:value[a.players] for key,value in action.items()}
