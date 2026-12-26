"""Q-network for MinAtar: same architecture as in the MinAtar reference DQN.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    """One 3x3 convolution (16 filters) and one hidden layer (128 units).

    num_outputs is num_actions for MSE and num_actions * num_bins for HL-Gauss.
    """

    def __init__(self, in_channels, num_outputs):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 16, kernel_size=3, stride=1)
        # A 3x3 convolution without padding turns the 10x10 grid into 8x8
        self.fc_hidden = nn.Linear(8*8*16, 128)
        self.output = nn.Linear(128, num_outputs)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)  # MinAtar gives (B, H, W, C), PyTorch expects (B, C, H, W)
        x = F.relu(self.conv(x))
        x = x.flatten(start_dim=1)
        x = F.relu(self.fc_hidden(x))

        return self.output(x)


if __name__ == "__main__":
    # Quick check of the input and output shapes
    from minatar import Environment
    env = Environment("breakout")
    env.reset()
    obs = torch.tensor(env.state(), dtype=torch.float32).unsqueeze(0)
    print("input:", obs.shape)
    net = QNetwork(in_channels=4, num_outputs=6)
    print("output:", net(obs).shape)
