"""Play the five MinAtar games with a random agent.

For every game, this measures the reward values, the episode return and length,
the minimal action set and the sticky action probability. The mean returns are the
"0 = random agent" reference of the normalized scores in scripts/plot_figures.py.
The results are printed and saved to results/random_baseline.json.

Run from the project root: python scripts/explore_env.py
"""
import json
import os

import numpy as np
from minatar import Environment

GAMES = ["breakout", "asterix", "freeway", "seaquest", "space_invaders"]
NUM_EPISODES = 100
SEED = 0


def explore_game(game, num_episodes, seed):
    """Play num_episodes with uniformly random actions and return the statistics."""
    env = Environment(game)
    env.seed(seed)

    # The random actions use their own generator, separate from the environment's
    rng = np.random.default_rng(seed)
    num_actions = env.num_actions()

    returns = []           # total reward of every episode
    lengths = []           # number of steps of every episode
    reward_values = set()  # all different reward values seen

    for _ in range(num_episodes):
        env.reset()
        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            action = rng.integers(num_actions)
            reward, done = env.act(action)
            reward_values.add(float(reward))
            total_reward += reward
            steps += 1

        returns.append(total_reward)
        lengths.append(steps)

    returns = np.array(returns)
    lengths = np.array(lengths)

    return {
        "obs_shape": list(env.state_shape()),  # 10 x 10 x channels
        "num_actions": num_actions,
        "minimal_action_set": [int(a) for a in env.minimal_action_set()],
        "sticky_action_prob": env.sticky_action_prob,
        "reward_values": sorted(reward_values),
        "return_mean": float(returns.mean()),
        "return_std": float(returns.std()),
        "return_min": float(returns.min()),
        "return_max": float(returns.max()),
        "length_mean": float(lengths.mean()),
        "length_max": int(lengths.max()),
    }


def main():
    results = {"num_episodes": NUM_EPISODES, "seed": SEED, "games": {}}

    for game in GAMES:
        r = explore_game(game, NUM_EPISODES, SEED)
        results["games"][game] = r
        print(
            f"{game:15s} shape={r['obs_shape']} "
            f"actions={r['num_actions']} minimal={r['minimal_action_set']} "
            f"sticky={r['sticky_action_prob']} rewards={r['reward_values']}\n"
            f"{'':15s} return={r['return_mean']:.2f} +- {r['return_std']:.2f} "
            f"(min {r['return_min']:.0f}, max {r['return_max']:.0f}) "
            f"length={r['length_mean']:.0f} (max {r['length_max']})"
        )

    os.makedirs("results", exist_ok=True)
    with open("results/random_baseline.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved: results/random_baseline.json")


if __name__ == "__main__":
    main()