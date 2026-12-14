"""Figures for the 'method explained' section. They need no training: they call the
HL-Gauss implementation in src/losses.py directly."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# Allow "python scripts/method_figures.py" from the project root to import src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.losses import HLGaussLoss  # noqa: E402

COLOR_TWO_HOT = "#00b894"
COLOR_HL_GAUSS = "#f47230"
COLOR_OTHER = "#6a4ce2"


def two_hot(y, centers):
    """Two-Hot target: all mass on the two bin centers around y, split by distance
    (the closer center gets the larger share)."""
    probs = np.zeros(len(centers))
    y = np.clip(y, centers[0], centers[-1])
    i = int(np.clip(np.searchsorted(centers, y) - 1, 0, len(centers) - 2))
    left, right = centers[i], centers[i + 1]
    probs[i] = (right - y) / (right - left)
    probs[i + 1] = 1.0 - probs[i]
    return probs


def plot_targets(out_path, y=6.2):
    """The worked example from Section 3 of the paper: y = 6.2 on [0, 10] with 5 bins."""
    hl = HLGaussLoss(v_min=0.0, v_max=10.0, num_bins=5)
    centers = hl.centers.cpu().numpy()
    edges = hl.edges.cpu().numpy()
    width = edges[1] - edges[0]
    hl_probs = hl.to_probs(torch.tensor([y])).cpu().numpy()[0]
    th_probs = two_hot(y, centers)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    panels = [(axes[0], th_probs, "Two-Hot", COLOR_TWO_HOT),
              (axes[1], hl_probs, f"HL-Gauss (σ/ς = 0.75, σ = {hl.sigma:.2f})", COLOR_HL_GAUSS)]
    for ax, probs, name, color in panels:
        ax.bar(centers, probs, width=width * 0.9, color=color)
        for c, p in zip(centers, probs):
            ax.text(c, p + 0.015, f"{p:.3f}", ha="center", fontsize=8)
        ax.axvline(y, color="#0b0b0b", linestyle="--", linewidth=1)
        ax.text(y + 0.1, 0.92, f"target y = {y}", fontsize=8)
        recovered = (probs * centers).sum()
        ax.set_title(f"{name}\nrecovered Σ pᵢ zᵢ = {recovered:.3f}", fontsize=10)
        ax.set_xticks(edges)
        ax.set_xlabel("value (ticks = bin edges, bars = bin centers)")
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    # Gaussian whose mass HL-Gauss integrates over each bin (scaled by bin width to compare with bars)
    x = np.linspace(edges[0], edges[-1], 400)
    pdf = np.exp(-0.5 * ((x - y) / hl.sigma) ** 2) / (hl.sigma * np.sqrt(2 * np.pi))
    axes[1].plot(x, pdf * width, color="#0b0b0b", linewidth=1, label="N(y, σ²) × bin width")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylabel("target probability")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("Saved:", out_path)


def plot_boundary_shift(out_path):
    """Error of the round trip target -> HL-Gauss distribution -> expected value, near the support edge."""
    configs = [((0.0, 10.0, 51), "[0, 10], 51 bins", COLOR_TWO_HOT, ":"),
               ((-1.0, 10.0, 51), "[−1, 10], 51 bins", COLOR_OTHER, "--"),
               ((-1.0, 50.0, 101), "[−1, 50], 101 bins (used in our runs)", COLOR_HL_GAUSS, "-")]
    ys = np.linspace(0.0, 10.0, 501)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for (v_min, v_max, bins), label, color, style in configs:
        hl = HLGaussLoss(v_min=v_min, v_max=v_max, num_bins=bins)
        probs = hl.to_probs(torch.tensor(ys, dtype=torch.float32)).cpu().numpy()
        recovered = (probs * hl.centers.cpu().numpy()).sum(axis=1)
        ax.plot(ys, recovered - ys, color=color, linestyle=style, linewidth=1.5, label=label)
        print(f"{label:40s} y=0 -> {recovered[0]:.4f}   y=10 -> {recovered[-1]:.4f}")
    ax.axhline(0, color="#c2c2c2", linewidth=1)
    ax.set_xlabel("target y")
    ax.set_ylabel("recovered − target")
    ax.set_title("HL-Gauss round trip is biased near the edges of the support", fontsize=10)
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("Saved:", out_path)


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    plot_targets(os.path.join("figures", "hl_gauss_target.png"))
    plot_boundary_shift(os.path.join("figures", "boundary_shift.png"))