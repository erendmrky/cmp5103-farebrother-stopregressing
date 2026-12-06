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
    hl = HLGaussLoss(v_min=0.0, v_max=10.0, num_bins=5)
    print("edges:  ", hl.edges)
    print("centers:", hl.centers)
    print("sigma:  ", hl.sigma)

    probs = hl.to_probs(torch.tensor([6.2, 1.0, 15.0]))
    torch.set_printoptions(precision=4, sci_mode=False)
    print("probs:\n", probs)
    print("sum:  ", probs.sum(dim=1))
    print("mean: ", (probs * hl.centers).sum(dim=1))

    logits = torch.zeros(2, 6, 5)
    print("q (uniform):", hl.to_q(logits))
    print("loss:", hl.loss(torch.zeros(3, 5), torch.tensor([6.2, 1.0, 15.0])))