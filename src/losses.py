import math
import torch
import torch.nn.functional as F

class HLGaussLoss:
    def __init__(self, v_min, v_max, num_bins, sigma_ratio=0.75):
        self.v_min = v_min
        self.v_max = v_max
        self.num_bins = num_bins
        self.edges = torch.linspace(v_min, v_max, num_bins + 1)
        self.centers = (self.edges[:-1] + self.edges[1:]) / 2
        self.sigma = sigma_ratio * ((self.v_max - self.v_min) / self.num_bins)
        
    def to_probs(self, target):
        target = torch.clamp(target, self.v_min, self.v_max)
        edges = self.edges.to(target.device)
        cdf = 0.5 * (1 + torch.special.erf((edges - target.unsqueeze(1)) / (self.sigma * math.sqrt(2))))
        probs = cdf[:, 1:] - cdf[:, :-1]
        total = cdf[:, -1] - cdf[:, 0]
        return probs / total.unsqueeze(1)
    
    def to_q(self, logits):
        probs = F.softmax(logits, dim=-1)
        centers = self.centers.to(logits.device)
        return (probs * centers).sum(dim=-1)

    def loss(self, logits, target):
        target_probs = self.to_probs(target)
        return F.cross_entropy(logits, target_probs)


if __name__ == "__main__":
    hl = HLGaussLoss(v_min=-1, v_max=50, num_bins=101)
    print("first/last center:", hl.centers[0].item(), hl.centers[-1].item())
    print("bin width:", (hl.centers[1] - hl.centers[0]).item())
    print("sigma:  ", hl.sigma)

    probs = hl.to_probs(torch.tensor([0.0, 0.1, 25.0, 49.0]))
    torch.set_printoptions(precision=4, sci_mode=False)
    print("sum:  ", probs.sum(dim=1))
    print("mean: ", (probs * hl.centers).sum(dim=1))

    logits = torch.zeros(2, 6, 101)
    print("q (uniform):", hl.to_q(logits))
    print("loss:", hl.loss(torch.zeros(4, 101), torch.tensor([0.0, 0.1, 25.0, 49.0])))