"""HL-Gauss: learn a scalar value with a classification loss.

The value range [v_min, v_max] is split into num_bins bins. The network predicts one
logit per bin, and the scalar target is turned into a histogram over the same bins.

Symbols: y = target, z_i = bin centers, p = target histogram, q = predicted histogram.
    Q(s,a) = sum_i q_i * z_i        -> to_q
    loss   = -sum_i p_i * log(q_i)  -> loss
"""
import math
import torch
import torch.nn.functional as F


class HLGaussLoss:
    """Converts between scalars and histograms, and computes the cross-entropy loss.

    sigma_ratio is the width of the Gaussian relative to the bin width (0.75 in the paper).
    """

    def __init__(self, v_min, v_max, num_bins, sigma_ratio=0.75):
        self.v_min = v_min
        self.v_max = v_max
        self.num_bins = num_bins  # m
        # num_bins + 1 edges; every center lies halfway between two edges
        self.edges = torch.linspace(v_min, v_max, num_bins + 1)
        self.centers = (self.edges[:-1] + self.edges[1:]) / 2  # z_i
        # sigma = 0.75 * bin width
        self.sigma = sigma_ratio * ((self.v_max - self.v_min) / self.num_bins)

    def to_probs(self, target):
        """Turn scalar targets y of shape (B,) into histograms p of shape (B, num_bins)."""
        # Targets outside the value range are moved to its edge
        target = torch.clamp(target, self.v_min, self.v_max)
        edges = self.edges.to(target.device)
        # CDF of the Gaussian N(target, sigma^2) at every bin edge, shape (B, num_bins + 1)
        cdf = 0.5 * (1 + torch.special.erf((edges - target.unsqueeze(1)) / (self.sigma * math.sqrt(2))))
        # p_i = area under the Gaussian between the two edges of bin i
        probs = cdf[:, 1:] - cdf[:, :-1]
        # Part of the Gaussian lies outside the range: rescale so the bins sum to 1
        total = cdf[:, -1] - cdf[:, 0]
        return probs / total.unsqueeze(1)

    def to_q(self, logits):
        """Q-value from logits (..., num_bins): the mean of the predicted histogram."""
        probs = F.softmax(logits, dim=-1)  # q_i
        centers = self.centers.to(logits.device)
        return (probs * centers).sum(dim=-1)

    def loss(self, logits, target):
        """Cross-entropy between the target histogram and the predicted one (batch mean)."""
        target_probs = self.to_probs(target)  # p_i
        # F.cross_entropy applies the softmax to the logits itself
        return F.cross_entropy(logits, target_probs)


if __name__ == "__main__":
    # Quick check: scalar -> histogram -> scalar should give (almost) the same value back
    hl = HLGaussLoss(v_min=-1, v_max=50, num_bins=101)
    print("first/last center:", hl.centers[0].item(), hl.centers[-1].item())
    print("bin width:", (hl.centers[1] - hl.centers[0]).item())
    print("sigma:  ", hl.sigma)

    probs = hl.to_probs(torch.tensor([0.0, 0.1, 25.0, 49.0]))
    torch.set_printoptions(precision=4, sci_mode=False)
    print("sum:  ", probs.sum(dim=1))
    print("mean: ", (probs * hl.centers).sum(dim=1))

    # Equal logits: Q is the middle of the range (24.5) and the loss is ln(101) = 4.615
    logits = torch.zeros(2, 6, 101)
    print("q (uniform):", hl.to_q(logits))
    print("loss:", hl.loss(torch.zeros(4, 101), torch.tensor([0.0, 0.1, 25.0, 49.0])))
