"""Result figures and tables of the report, made from the saved runs (no training).
"""
import argparse
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")  # no window needed, just save to file
import matplotlib.pyplot as plt
import numpy as np

GAMES = ["breakout", "asterix", "freeway", "seaquest", "space_invaders"]
SEEDS = [0, 1, 2]
LOSSES = ["mse", "hlgauss"]
NUM_FRAMES = 1_000_000
BIN_SIZE = 20_000          # frames per point on the learning curve
FINAL_WINDOW = 100_000     # "final performance" = episodes ending in the last 100k frames
NUM_BOOTSTRAP = 1000       # resamples for the confidence interval of the aggregate curve

# Mean return of a uniformly random agent (100 episodes, seed 0),
# from results/random_baseline.json (scripts/explore_env.py)
RANDOM_SCORES = {"breakout": 0.50, "asterix": 0.36, "freeway": 0.17,
                 "seaquest": 0.11, "space_invaders": 2.88}

STYLE = {
    "mse":     {"color": "#257de0", "label": "MSE (regression)"},
    "hlgauss": {"color": "#f47230", "label": "HL-Gauss (classification)"},
}
SPIKE_GAMES = ["breakout", "space_invaders"]
SPIKE_SIZES = [0, 10, 100]  # K = 0 is the noise-free main experiment


def load_run(runs_dir, game, loss, seed, key="returns", tag=""):
    """Return (frame_stamps, data[key]) as arrays, or None if the run or the key is missing."""
    path = os.path.join(runs_dir, f"{game}_{loss}{tag}_seed{seed}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    if key not in data:  # e.g. old pilot runs logged before max_qs existed
        return None
    return np.array(data["frame_stamps"]), np.array(data[key])


def binned_curve(frames, values):
    """Mean value of the episodes that end inside each BIN_SIZE window (NaN if none)."""
    edges = np.arange(0, NUM_FRAMES + BIN_SIZE, BIN_SIZE)
    centers = (edges[:-1] + edges[1:]) / 2
    curve = np.full(len(centers), np.nan)
    for i in range(len(centers)):
        in_bin = (frames > edges[i]) & (frames <= edges[i + 1])
        if in_bin.any():
            curve[i] = values[in_bin].mean()
    return centers, curve


def final_score(frames, returns):
    """Mean return of the episodes that end in the last FINAL_WINDOW frames (NaN if none)."""
    last = frames > NUM_FRAMES - FINAL_WINDOW
    if not last.any():
        return np.nan
    return returns[last].mean()


def aggregate_curves(runs_dir, game, loss, key="returns"):
    """Stack the binned curves of all available seeds. Returns (centers, curves) or None."""
    curves = []
    centers = None
    for seed in SEEDS:
        run = load_run(runs_dir, game, loss, seed, key)
        if run is None:
            continue
        centers, curve = binned_curve(*run)
        curves.append(curve)
    if not curves:
        return None
    return centers, np.array(curves)  # shape: (num_seeds, num_bins)


def plot_learning_curves(runs_dir, out_path, key="returns", ylabel="Average return"):
    """One panel per game: mean over seeds (line) and min-max over seeds (shaded).
    Used for the returns and, with key="max_qs", for the largest Q-values."""
    fig, axes = plt.subplots(1, len(GAMES), figsize=(3.2 * len(GAMES), 3.0))
    for ax, game in zip(axes, GAMES):
        for loss in LOSSES:
            result = aggregate_curves(runs_dir, game, loss, key)
            if result is None:
                continue
            centers, curves = result
            n = curves.shape[0]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                mean = np.nanmean(curves, axis=0)
                low = np.nanmin(curves, axis=0)
                high = np.nanmax(curves, axis=0)
            x = centers / 1e6
            style = STYLE[loss]
            ax.plot(x, mean, color=style["color"], linewidth=1.5,
                    label=f"{style['label']} (n={n})" if game == GAMES[0] else None)
            ax.fill_between(x, low, high, color=style["color"], alpha=0.2, linewidth=0)
        ax.set_title(game)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Frames (millions)")
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(ylabel)
    fig.legend(loc="upper center", ncol=len(LOSSES), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("Saved:", out_path)


def final_scores(runs_dir, game, loss, tag=""):
    """Final score of every available seed (runs too short to have one are skipped)."""
    scores = []
    for seed in SEEDS:
        run = load_run(runs_dir, game, loss, seed, tag=tag)
        if run is None:
            continue
        score = final_score(*run)
        if not np.isnan(score):
            scores.append(score)
    return np.array(scores)


def plot_improvement(runs_dir, out_path):
    """Improvement of HL-Gauss over MSE per game; also prints the table of final scores."""
    names, bars, dots = [], [], []
    print(f"\n{'game':15s} {'MSE':>14s} {'HL-Gauss':>14s} {'improvement':>12s}")
    for game in GAMES:
        mse = final_scores(runs_dir, game, "mse")
        hl = final_scores(runs_dir, game, "hlgauss")
        if len(mse) == 0 or len(hl) == 0:
            continue
        base = mse.mean()
        improvement = (hl.mean() - base) / base * 100
        names.append(game)
        bars.append(improvement)
        dots.append((hl - base) / base * 100)
        print(f"{game:15s} {base:7.2f} ± {mse.std(ddof=1):4.2f} {hl.mean():7.2f} ± {hl.std(ddof=1):4.2f} "
              f"{improvement:+10.1f}%")

    if not names:
        print("No game has both methods yet, skipping improvement plot.")
        return

    fig, ax = plt.subplots(figsize=(6, 0.6 * len(names) + 1.2))
    y = np.arange(len(names))
    ax.barh(y, bars, height=0.5, color=STYLE["hlgauss"]["color"])
    for i, d in enumerate(dots):
        ax.scatter(d, np.full(len(d), y[i]), color="#0b0b0b", s=14, zorder=3)
    ax.axvline(0, color="#c2c2c2", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()  # first game on top
    ax.set_xlabel("HL-Gauss improvement over MSE (%)\n(final 100k frames; bar = mean, dots = seeds)")
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("Saved:", out_path)


def iqm(values):
    """Interquartile mean: drop the lowest and highest 25%, average the rest (NaNs ignored)."""
    values = np.sort(values[~np.isnan(values)])
    n = len(values)
    k = int(0.25 * n)
    if n - 2 * k <= 0:
        return np.nan
    return values[k:n - k].mean()


def normalized_curves(runs_dir, loss):
    """All runs of one method, each game normalized so that 0 = random agent, 1 = final MSE score.
    Returns (centers, matrix, groups): matrix rows = runs, columns = bins; groups = game of each row."""
    rows, groups = [], []
    centers = None
    for game in GAMES:
        mse = final_scores(runs_dir, game, "mse")
        if len(mse) == 0:
            continue
        random_score = RANDOM_SCORES[game]
        scale = mse.mean() - random_score
        if scale <= 0:
            print(f"Skipping {game}: MSE did not beat the random agent, cannot normalize.")
            continue
        for seed in SEEDS:
            run = load_run(runs_dir, game, loss, seed)
            if run is None:
                continue
            centers, curve = binned_curve(*run)
            rows.append((curve - random_score) / scale)
            groups.append(game)
    if not rows:
        return None
    return centers, np.array(rows), np.array(groups)


def iqm_with_ci(matrix, groups, rng):
    """IQM per bin, plus a 95% CI from a bootstrap that resamples runs within each game."""
    num_bins = matrix.shape[1]
    point = np.array([iqm(matrix[:, j]) for j in range(num_bins)])
    game_rows = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    boot = np.empty((NUM_BOOTSTRAP, num_bins))
    for b in range(NUM_BOOTSTRAP):
        idx = np.concatenate([rng.choice(rows, size=len(rows)) for rows in game_rows])
        sample = matrix[idx]
        boot[b] = [iqm(sample[:, j]) for j in range(num_bins)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        low, high = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return point, low, high


def plot_aggregate(runs_dir, out_path):
    """IQM of the normalized score over all games, with a 95% confidence interval."""
    rng = np.random.default_rng(0)  # fixed seed so the CI is the same every time
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for loss in LOSSES:
        result = normalized_curves(runs_dir, loss)
        if result is None:
            continue
        centers, matrix, groups = result
        point, low, high = iqm_with_ci(matrix, groups, rng)
        x = centers / 1e6
        style = STYLE[loss]
        ax.plot(x, point, color=style["color"], linewidth=1.5,
                label=f"{style['label']} ({len(matrix)} runs)")
        ax.fill_between(x, low, high, color=style["color"], alpha=0.2, linewidth=0)
    ax.axhline(1.0, color="#c2c2c2", linewidth=1, linestyle="--")
    ax.set_xlabel("Frames (millions)")
    ax.set_ylabel("IQM normalized score\n(0 = random, 1 = final MSE)")
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("Saved:", out_path)


def spike_scores(main_dir, spikes_dir, game, loss, k):
    """Final scores for spike size k (k = 0 comes from the main experiment)."""
    if k == 0:
        return final_scores(main_dir, game, loss)
    return final_scores(spikes_dir, game, loss, tag=f"_spike{k}")


def plot_spikes(main_dir, spikes_dir, out_path):
    """Extension: final return (top) and fraction of the noise-free score kept (bottom) vs spike size."""
    fig, axes = plt.subplots(2, len(SPIKE_GAMES), figsize=(4.2 * len(SPIKE_GAMES), 6), sharex=True)
    x = np.arange(len(SPIKE_SIZES))
    offsets = {"mse": -0.06, "hlgauss": 0.06}  # keep the two methods' dots apart
    found_spike_runs = False
    print(f"\n{'game':15s} {'loss':8s} {'K':>4s} {'final return':>16s} {'% of K=0':>9s}")
    for col, game in enumerate(SPIKE_GAMES):
        for loss in LOSSES:
            style = STYLE[loss]
            base_scores = spike_scores(main_dir, spikes_dir, game, loss, 0)
            base = base_scores.mean() if len(base_scores) else np.nan
            means, kept = [], []
            for i, k in enumerate(SPIKE_SIZES):
                s = spike_scores(main_dir, spikes_dir, game, loss, k)
                if len(s) == 0:
                    means.append(np.nan)
                    kept.append(np.nan)
                    continue
                if k > 0:
                    found_spike_runs = True
                means.append(s.mean())
                kept.append(s.mean() / base)
                xs = np.full(len(s), x[i] + offsets[loss])
                axes[0, col].scatter(xs, s, color=style["color"], s=14, alpha=0.6)
                axes[1, col].scatter(xs, s / base, color=style["color"], s=14, alpha=0.6)
                spread = s.std(ddof=1) if len(s) > 1 else 0.0
                print(f"{game:15s} {loss:8s} {k:4d} {s.mean():8.2f} ± {spread:5.2f} {s.mean() / base * 100:8.1f}%")
            label = style["label"] if col == 0 else None
            axes[0, col].plot(x + offsets[loss], means, color=style["color"], marker="o", linewidth=1.5, label=label)
            axes[1, col].plot(x + offsets[loss], kept, color=style["color"], marker="o", linewidth=1.5)
        axes[0, col].set_title(game)
        axes[1, col].axhline(1.0, color="#c2c2c2", linewidth=1, linestyle="--")
        axes[1, col].set_xticks(x)
        axes[1, col].set_xticklabels([f"K = {k}" for k in SPIKE_SIZES])
        axes[1, col].set_xlabel("reward spike size (±K with probability 0.01)")
        for row in range(2):
            axes[row, col].set_ylim(bottom=0)
            axes[row, col].grid(color="#e7e7e7", linewidth=0.8)
            axes[row, col].spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Final return")
    axes[1, 0].set_ylabel("Fraction of noise-free score")

    if not found_spike_runs:
        print("No spike runs found yet, skipping spike plot.")
        plt.close(fig)
        return
    fig.legend(loc="upper center", ncol=len(LOSSES), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("Saved:", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--spikes-dir", default="results/runs_spikes")
    args = parser.parse_args()

    for game in GAMES:
        for loss in LOSSES:
            for seed in SEEDS:
                run = load_run(args.runs_dir, game, loss, seed)
                if run is None:
                    continue
                frames, returns = run
                centers, curve = binned_curve(frames, returns)
                print(f"{game:15s} {loss:8s} seed{seed}  episodes={len(returns):5d}  "
                      f"final={final_score(frames, returns):6.2f}  "
                      f"empty bins={np.isnan(curve).sum()}")

    plot_learning_curves(args.runs_dir, os.path.join("figures", "learning_curves.png"))
    plot_learning_curves(args.runs_dir, os.path.join("figures", "max_q.png"),
                         key="max_qs", ylabel="Max Q per episode")
    plot_improvement(args.runs_dir, os.path.join("figures", "final_improvement.png"))
    plot_aggregate(args.runs_dir, os.path.join("figures", "aggregate_iqm.png"))

    plot_spikes(args.runs_dir, args.spikes_dir, os.path.join("figures", "spike_robustness.png"))