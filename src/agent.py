"""DQN agent that can be trained with MSE or HL-Gauss.

The two versions differ only in the size of the output layer and in the loss.

Q-learning:  Q(s,a) <- Q(s,a) + alpha * [sample - Q(s,a)]
                         sample = r + gamma * max_a' Q(s',a')
DQN uses the same idea, but Q is a neural network, so its weights are updated with
the gradient of a loss instead of changing one entry of a table.
"""
import numpy as np
import torch
import torch.nn.functional as F

from src.networks import QNetwork


class DQNAgent:
    """DQN with a target network and epsilon-greedy exploration.

    categorical_loss=None gives the MSE baseline; an HLGaussLoss object gives HL-Gauss.
    """

    def __init__(self, in_channels, num_actions, device, lr, gamma, seed=0, categorical_loss=None):
        self.num_actions = num_actions
        self.device = device
        self.gamma = gamma  # discount factor: how much future rewards count
        self.rng = np.random.default_rng(seed)
        self.categorical_loss = categorical_loss
        # MSE: one value per action. HL-Gauss: num_bins logits per action.
        num_outputs = self.num_actions if self.categorical_loss is None else self.num_actions * categorical_loss.num_bins

        # q_net is Q(s,a). target_net is an older copy of it, used only for max_a' Q(s',a'),
        # so the target does not move after every update.
        self.q_net = QNetwork(in_channels, num_outputs).to(device)
        self.target_net = QNetwork(in_channels, num_outputs).to(device)

        # Both networks start with the same weights
        self.target_net.load_state_dict(self.q_net.state_dict())
        # lr plays the role of the step size alpha
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)

    def q_values(self, net, obs):
        """Q-values of all actions, shape (B, num_actions), for either loss."""
        out = net(obs)
        if self.categorical_loss is None:
            return out
        logits = out.view(-1, self.num_actions, self.categorical_loss.num_bins)
        return self.categorical_loss.to_q(logits)

    def select_action(self, obs, epsilon):
        """Epsilon-greedy action for one observation. Returns (action, largest Q-value).

        Q is computed for random actions too, so that it can be logged at every step.
        """
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            q = self.q_values(self.q_net, obs_t)
            max_q, greedy_action = q.max(dim=1)

        if self.rng.random() < epsilon:
            action = int(self.rng.integers(self.num_actions))  # exploration
        else:
            action = int(greedy_action.item())  # exploitation: argmax_a Q(s,a)

        return action, float(max_q.item())

    def update(self, batch):
        """One gradient step on a batch of transitions. Returns the loss."""
        obs, actions, rewards, next_obs, dones = batch  # s, a, r, s', episode ended

        with torch.no_grad():
            # target = y = the "sample" of Q-learning: r + gamma * max_a' Q_target(s',a')
            # (1 - dones) removes the future term when the episode ended
            next_q = self.q_values(self.target_net, next_obs).max(dim=1).values
            target = rewards + self.gamma * (1 - dones) * next_q

        if self.categorical_loss is None:
            # Regression: loss = (y - Q(s,a))^2, where y - Q(s,a) is the TD error
            # gather picks Q(s,a) of the action that was taken
            q_all = self.q_net(obs)
            q_sa = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)
            loss = F.mse_loss(q_sa, target)
        else:
            # Classification: loss = -sum_i p_i * log(q_i)
            # p = histogram of y, q = softmax of the logits of the action that was taken
            logits = self.q_net(obs).view(-1, self.num_actions, self.categorical_loss.num_bins)
            logits_sa = logits[torch.arange(len(actions), device=actions.device), actions]
            loss = self.categorical_loss.loss(logits_sa, target)

        # Move the weights a small step against the gradient of the loss
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def update_target(self):
        """Copy the weights of the Q-network to the target network."""
        self.target_net.load_state_dict(self.q_net.state_dict())


if __name__ == "__main__":
    # Quick check of both modes: output shapes, and the loss should fall on a fixed batch
    from minatar import Environment
    from src.replay_buffer import ReplayBuffer
    from src.losses import HLGaussLoss

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    for mode in ["mse", "hlgauss"]:
        print(f"\n===== mode: {mode} =====")
        torch.manual_seed(0)
        env = Environment("breakout")
        env.seed(0)
        env.reset()
        in_channels = env.state_shape()[2]
        num_actions = env.num_actions()

        cat_loss = None if mode == "mse" else HLGaussLoss(v_min=-1.0, v_max=10.0, num_bins=51)
        agent = DQNAgent(in_channels, num_actions, device, lr=1e-4, gamma=0.99,
                         categorical_loss=cat_loss)
        buf = ReplayBuffer(capacity=1000, obs_shape=env.state_shape())

        # 1) Network output size and Q-value shape
        obs = env.state()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        print("network output:", agent.q_net(obs_t).shape)
        print("q_values:      ", agent.q_values(agent.q_net, obs_t).shape)
        print("greedy action: ", agent.select_action(obs, 0.0))

        # 2) Fill the buffer with random play
        for _ in range(500):
            obs = env.state()
            action, _ = agent.select_action(obs, 1.0)
            reward, done = env.act(action)
            buf.add(obs, action, reward, env.state(), done)
            if done:
                env.reset()

        # 3) Updates on the same batch with rewards set to 1:
        #    loss should decrease and Q(s,a) should move towards the target
        obs_b, actions_b, rewards_b, next_obs_b, dones_b = buf.sample(32, device)
        rewards_b = torch.ones_like(rewards_b)
        batch = (obs_b, actions_b, rewards_b, next_obs_b, dones_b)
        with torch.no_grad():
            next_q = agent.q_values(agent.target_net, next_obs_b).max(dim=1).values
            target = rewards_b + 0.99 * (1 - dones_b) * next_q
        print(f"mean target: {target.mean():.3f}")
        for step in range(501):
            loss = agent.update(batch)
            if step % 100 == 0:
                with torch.no_grad():
                    q_sa = agent.q_values(agent.q_net, obs_b).gather(1, actions_b.unsqueeze(1)).mean()
                print(f"step {step:3d}: loss = {loss:.4f} | mean Q(s,a) = {q_sa:.3f}")