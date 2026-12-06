import numpy as np
import torch
import torch.nn.functional as F

from src.networks import QNetwork

class DQNAgent:
    def __init__(self, in_channels, num_actions, device, lr, gamma, seed=0):
        self.num_actions = num_actions
        self.device = device
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)

        self.q_net = QNetwork(in_channels, num_actions).to(device)

        self.target_net = QNetwork(in_channels, num_actions).to(device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr = lr)

    def select_action(self, obs, epsilon):
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.num_actions))

        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            q = self.q_net(obs_t)
            return int(q.argmax(dim=1).item())

    def update(self, batch):
        obs, actions, rewards, next_obs, dones = batch
        q_all = self.q_net(obs)
        q_sa = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q = self.target_net(next_obs).max(dim = 1).values
            target = rewards + self.gamma *(1 - dones) * next_q

        loss = F.mse_loss(q_sa, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def update_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())

if __name__ == "__main__":
    from minatar import Environment
    from src.replay_buffer import ReplayBuffer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("cihaz:", device)

    env = Environment("breakout")
    env.seed(0)
    env.reset()
    in_channels = env.state_shape()[2]
    num_actions = env.num_actions()

    agent = DQNAgent(in_channels, num_actions, device, lr=1e-4, gamma=0.99)
    buf = ReplayBuffer(capacity=1000, obs_shape=env.state_shape())

    # 1) select_action: epsilon=1 rastgele, epsilon=0 ağın seçtiği
    obs = env.state()
    print("rastgele aksiyonlar (eps=1):", [agent.select_action(obs, 1.0) for _ in range(5)])
    print("ağın aksiyonu (eps=0):     ", agent.select_action(obs, 0.0))

    # 2) Buffer'ı rastgele oyunla doldur
    for _ in range(500):
        obs = env.state()
        action = agent.select_action(obs, 1.0)
        reward, done = env.act(action)
        buf.add(obs, action, reward, env.state(), done)
        if done:
            env.reset()
    print("buffer'daki geçiş sayısı:", buf.size)

    # 3) Aynı batch üzerinde 200 güncelleme: loss düşmeli
    #    Ödülleri yapay olarak 1 yapıyoruz ki öğrenilecek bir şey olsun
    obs_b, actions_b, rewards_b, next_obs_b, dones_b = buf.sample(32, device)
    rewards_b = torch.ones_like(rewards_b)
    batch = (obs_b, actions_b, rewards_b, next_obs_b, dones_b)
    for step in range(201):
        loss = agent.update(batch)
        if step % 50 == 0:
            print(f"adım {step:3d}: loss = {loss:.5f}")
    agent.update_target()
    print("update_target çalıştı")