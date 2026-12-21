"""Training adapter: convert Dict obs/action to flat tensors for PPO.

Wraps the multi-agent Hide-and-Seek environment so that:
  - Each agent receives a single flat observation vector
  - Actions are emitted as a single flat integer array per agent
  - Masks are preserved for attention-based architectures
  - Automatic data validation (NaN, shape, range)

Usage:
    env = make_env(n_hiders=1, n_seekers=1, ...)
    wrapped = TrainingAdapter(env)
    obs, info = wrapped.reset()       # obs: (n_agents, obs_dim)
    obs, rew, done, info = wrapped.step(actions)  # actions: (n_agents, action_dim)
"""

import numpy as np
from collections import OrderedDict


class TrainingAdapter:
    """Flatten multi-agent Dict env into per-agent tensor interface.

    Observation layout per agent (concatenated):
        [observation_self(10),
         agent_entity_obs(n_agent_entities * 10),
         box_entity_obs(n_box_entities * 12),
         ramp_entity_obs(n_ramp_entities * 12)]

    Masks are stored in info['masks'] for architectures that need them.

    Action layout per agent (concatenated):
        [movement(3 discrete values),
         pull(1 discrete),
         glueall(1 discrete)]
    Total: 5 discrete values per agent
    """

    def __init__(self, env, obs_keys=None):
        self.env = env
        self.n_agents = env.unwrapped.n_agents

        # Discover observation structure from a sample reset
        sample_obs = env.observation_space
        self._obs_keys = obs_keys or self._infer_obs_keys(sample_obs)
        self._entity_dims = self._infer_entity_dims(sample_obs)

        # Compute flat observation dimension
        self.obs_dim = self._compute_obs_dim(sample_obs)

        # Compute action layout
        self._action_layout = self._infer_action_layout(env.action_space)
        # action_dim = total discrete values per agent (sum n_components for agent 0)
        self.action_dim = sum(n for _, aid, n in self._action_layout if aid == 0)

        # Metadata
        self.horizon = getattr(env.unwrapped, 'horizon', 250)
        self.metadata = getattr(env.unwrapped, 'metadata', {})

    def _infer_obs_keys(self, obs_space):
        """Determine which obs keys are self, entity, and mask."""
        self_keys = []
        entity_keys = []
        mask_keys = []
        for k in obs_space.spaces:
            if k.startswith('mask_'):
                mask_keys.append(k)
            elif k == 'observation_self':
                self_keys.append(k)
            else:
                entity_keys.append(k)
        return {'self': sorted(self_keys), 'entity': sorted(entity_keys),
                'mask': sorted(mask_keys)}

    def _infer_entity_dims(self, obs_space):
        """Get per-entity dimension for each entity type."""
        dims = {}
        for k, sp in obs_space.spaces.items():
            if k == 'observation_self' or k.startswith('mask_'):
                continue
            # Entity obs shape: (n_agents, n_entities, entity_dim)
            shape = sp.shape
            if len(shape) >= 3:
                dims[k] = shape[-1]  # last dim is per-entity
            elif len(shape) == 2:
                dims[k] = shape[-1]
        return dims

    def _compute_obs_dim(self, obs_space):
        """Compute total flat observation dimension per agent."""
        dim = 0
        # Self observation
        for k in self._obs_keys['self']:
            sp = obs_space.spaces[k]
            shape = sp.shape
            if len(shape) == 1:
                # 1D like observation_self: (feature_dim,)
                dim += shape[0]
            else:
                # Multi-dim: skip n_agents dim
                dim += int(np.prod(shape[1:]))
        # Entity observations (flatten all entities)
        for k in self._obs_keys['entity']:
            sp = obs_space.spaces[k]
            shape = sp.shape
            if len(shape) >= 3:
                dim += shape[1] * shape[-1]  # n_entities * entity_dim
            elif len(shape) == 2:
                dim += int(np.prod(shape))  # Flatten entire 2D shape
        return dim

    def _infer_action_layout(self, action_space):
        """Build a list of (key, agent_idx, n_components) for each action component."""
        layout = []
        for key, space in action_space.spaces.items():
            if hasattr(space, 'spaces'):
                # Tuple of per-agent spaces
                for agent_idx, agent_space in enumerate(space.spaces):
                    if hasattr(agent_space, 'nvec'):
                        n = len(agent_space.nvec)  # MultiDiscrete: count of discrete values
                    else:
                        n = 1  # Discrete: single value
                    layout.append((key, agent_idx, n))
            else:
                # Single space
                if hasattr(space, 'nvec'):
                    n = len(space.nvec)
                else:
                    n = 1
                for agent_idx in range(self.n_agents):
                    layout.append((key, agent_idx, n))
        return layout

    def _flatten_obs(self, obs_dict):
        """Convert Dict observation to flat per-agent array.

        Returns:
            flat_obs: (n_agents, obs_dim) float32
            masks: dict of mask arrays
        """
        parts = []
        # Self observation
        for k in self._obs_keys['self']:
            v = obs_dict[k]
            if v.ndim == 1:
                # observation_self: (n_agents, dim) or (dim,) shared
                parts.append(v.reshape(self.n_agents, -1) if v.shape[0] == self.n_agents
                             else np.tile(v, (self.n_agents, 1)))
            else:
                parts.append(v.reshape(self.n_agents, -1))

        # Entity observations (flatten entity dims)
        for k in self._obs_keys['entity']:
            v = obs_dict[k]
            if v.ndim >= 3:
                # (n_agents, n_entities, entity_dim) → (n_agents, n_entities * entity_dim)
                parts.append(v.reshape(self.n_agents, -1))
            elif v.ndim == 2:
                parts.append(v.reshape(self.n_agents, -1))
            else:
                parts.append(v.reshape(self.n_agents, -1))

        flat_obs = np.concatenate(parts, axis=-1).astype(np.float32)

        # Collect masks
        masks = {}
        for k in self._obs_keys['mask']:
            masks[k] = obs_dict[k].astype(np.float32)

        return flat_obs, masks

    def _encode_actions(self, action_array):
        """Convert flat action array to env-compatible Dict.

        Args:
            action_array: (n_agents, action_dim) int array

        Returns:
            Dict action compatible with env.step()
        """
        action_dict = {}
        agent_idxs = [0] * self.n_agents

        for key, space in self.env.action_space.spaces.items():
            if hasattr(space, 'spaces'):
                # Tuple of per-agent spaces: build numpy array (n_agents, n_components)
                # or tuple of scalars for Discrete
                agent_values = []
                all_array = True
                for agent_idx, agent_space in enumerate(space.spaces):
                    if hasattr(agent_space, 'nvec'):
                        n = len(agent_space.nvec)
                        vals = action_array[agent_idx, agent_idxs[agent_idx]:agent_idxs[agent_idx] + n]
                        agent_values.append(vals.astype(np.int64))
                        agent_idxs[agent_idx] += n
                    else:
                        val = int(action_array[agent_idx, agent_idxs[agent_idx]])
                        agent_values.append(val)
                        agent_idxs[agent_idx] += 1
                        all_array = False
                if all_array:
                    # Stack into (n_agents, n_components) numpy array
                    action_dict[key] = np.stack(agent_values)
                else:
                    action_dict[key] = tuple(agent_values)
            else:
                vals = []
                for agent_idx in range(self.n_agents):
                    if hasattr(space, 'nvec'):
                        n = len(space.nvec)
                        vals.append(action_array[agent_idx, agent_idxs[agent_idx]:agent_idxs[agent_idx] + n].astype(np.int64))
                        agent_idxs[agent_idx] += n
                    else:
                        vals.append(int(action_array[agent_idx, agent_idxs[agent_idx]]))
                        agent_idxs[agent_idx] += 1
                action_dict[key] = tuple(vals)

        return action_dict

    def reset(self, seed=None):
        """Reset environment, return (obs, info).

        Returns:
            obs: (n_agents, obs_dim) float32
            info: dict with masks and metadata
        """
        if seed is not None:
            np.random.seed(seed)
        raw_obs = self.env.reset()
        flat_obs, masks = self._flatten_obs(raw_obs)

        # Validate
        assert not np.any(np.isnan(flat_obs)), "NaN in observation after reset"

        info = {'masks': masks, 'raw_obs': raw_obs}
        return flat_obs, info

    def step(self, action_array):
        """Take a step, return (obs, reward, done, info).

        Args:
            action_array: (n_agents, action_dim) int array

        Returns:
            obs: (n_agents, obs_dim) float32
            reward: (n_agents,) float32
            done: bool
            info: dict with masks and metadata
        """
        action_array = np.asarray(action_array, dtype=np.int64)
        assert action_array.shape == (self.n_agents, self.action_dim), \
            f"Action shape {action_array.shape} != expected ({self.n_agents}, {self.action_dim})"

        action_dict = self._encode_actions(action_array)
        raw_obs, reward, done, info = self.env.step(action_dict)

        flat_obs, masks = self._flatten_obs(raw_obs)

        # Validate
        assert not np.any(np.isnan(flat_obs)), "NaN in observation"
        assert not np.any(np.isnan(reward)), "NaN in reward"

        reward = np.asarray(reward, dtype=np.float32)
        if isinstance(done, (list, np.ndarray)):
            done = bool(np.any(done))

        info['masks'] = masks
        info['raw_obs'] = raw_obs

        return flat_obs, reward, done, info

    def sample_action(self):
        """Sample a random action in the flat format."""
        actions = []
        for agent_idx in range(self.n_agents):
            agent_action = []
            for key, space in self.env.action_space.spaces.items():
                if hasattr(space, 'spaces'):
                    agent_space = space.spaces[agent_idx]
                    if hasattr(agent_space, 'nvec'):
                        # MultiDiscrete: sample each component
                        agent_action.extend([np.random.randint(0, n) for n in agent_space.nvec])
                    else:
                        # Discrete: single value
                        agent_action.append(np.random.randint(0, agent_space.n))
                else:
                    if hasattr(space, 'nvec'):
                        agent_action.extend([np.random.randint(0, n) for n in space.nvec])
                    else:
                        agent_action.append(np.random.randint(0, space.n))
            actions.append(agent_action)
        return np.array(actions, dtype=np.int64)

    def close(self):
        self.env.close()

    def __repr__(self):
        return (f"TrainingAdapter(n_agents={self.n_agents}, "
                f"obs_dim={self.obs_dim}, action_dim={self.action_dim})")
