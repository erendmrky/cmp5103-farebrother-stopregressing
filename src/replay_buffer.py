"""Replay buffer: stores past transitions and samples random batches from them.
"""
import numpy as np
import torch


class ReplayBuffer:
    """Circular buffer in NumPy arrays: when it is full, the oldest transition is overwritten."""

    def __init__(self, capacity, obs_shape, seed=0):
        self.capacity = capacity
        # MinAtar observations are binary, so storing them as bool saves memory
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.bool_)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.bool_)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity, ), dtype=np.float32)
        self.dones = np.zeros((capacity, ), dtype=np.float32)
        self.ptr = 0   # position of the next write
        self.size = 0  # number of stored transitions
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, done):
        """Store one transition."""
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = done

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        """Return a uniformly random batch (with replacement) as tensors on the device."""
        idx = self.rng.integers(0, self.size, size=batch_size)
        obs = torch.as_tensor(self.obs[idx], dtype=torch.float32, device=device)
        actions = torch.as_tensor(self.actions[idx], dtype=torch.int64, device=device)
        rewards = torch.as_tensor(self.rewards[idx], dtype=torch.float32, device=device)
        next_obs = torch.as_tensor(self.next_obs[idx], dtype=torch.float32, device=device)
        dones = torch.as_tensor(self.dones[idx], dtype=torch.float32, device=device)

        return obs, actions, rewards, next_obs, dones


if __name__ == "__main__":
    # Quick check: 7 transitions in a buffer of size 5, so the first two are overwritten
    from minatar import Environment
    env = Environment("breakout")
    env.reset()
    buf = ReplayBuffer(capacity=5, obs_shape=env.state_shape())

    for i in range(7):
        obs = env.state()
        action = i % 6
        reward, done = env.act(action)
        buf.add(obs, action, reward, env.state(), done)
        print(f"add {i+1}: ptr={buf.ptr}, size={buf.size}")
        if done:
            env.reset()

    print("stored actions:", buf.actions)
    obs, actions, rewards, next_obs, dones = buf.sample(3, "cpu")
    print("obs:", obs.shape, "| next_obs:", next_obs.shape)
    print("actions:", actions, "| rewards:", rewards, "| dones:", dones)
