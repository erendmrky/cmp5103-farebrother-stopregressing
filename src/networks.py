import torch
import torch.nn as nn
import torch.nn.functional as F

class QNetwork(nn.Module):
    def __init__(self, in_channels, num_outputs):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 16, kernel_size = 3, stride=1)
        self.fc_hidden = nn.Linear(8*8*16, 128)
        self.output = nn.Linear(128, num_outputs)
    
    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        x = F.relu(self.conv(x))
        x = x.flatten(start_dim = 1)
        x = F.relu(self.fc_hidden(x))

        return self.output(x)


if __name__ == "__main__":
    from minatar import Environment
    env = Environment("breakout")
    env.reset()
    obs = torch.tensor(env.state(), dtype=torch.float32).unsqueeze(0)
    print("input:", obs.shape)
    net = QNetwork(in_channels=4, num_outputs=6)
    print("output:", net(obs).shape)