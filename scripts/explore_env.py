"""MinAtar ortamlarini rastgele bir ajanla kesfeder.

Her oyun icin: odul degerleri, episode getirisi, episode uzunlugu,
minimal aksiyon seti ve sticky action ayari olculur.
Sonuclar ekrana yazdirilir ve results/random_baseline.json dosyasina kaydedilir.

Calistirmak icin (proje klasorunde, .venv aktifken):
    python scripts/explore_env.py
"""

import json
import os

import numpy as np
from minatar import Environment

GAMES = ["breakout", "asterix", "freeway", "seaquest", "space_invaders"]
NUM_EPISODES = 100
SEED = 0


def explore_game(game, num_episodes, seed):
    # Ortami olustur ve rastgeleligini sabitle (tekrarlanabilirlik icin)
    env = Environment(game)
    env.seed(seed)

    # Bizim rastgele aksiyon seciminin kendi uretecini ayri tutuyoruz
    rng = np.random.default_rng(seed)
    num_actions = env.num_actions()

    returns = []          # her episode'un toplam odulu
    lengths = []          # her episode'un adim sayisi
    reward_values = set() # karsilasilan farkli odul degerleri

    for _ in range(num_episodes):
        env.reset()
        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            action = rng.integers(num_actions)   # rastgele aksiyon
            reward, done = env.act(action)       # ortami bir adim ilerlet
            reward_values.add(float(reward))
            total_reward += reward
            steps += 1

        returns.append(total_reward)
        lengths.append(steps)

    returns = np.array(returns)
    lengths = np.array(lengths)

    return {
        "obs_shape": list(env.state_shape()),          # 10 x 10 x kanal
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
            f"aksiyon={r['num_actions']} minimal={r['minimal_action_set']} "
            f"sticky={r['sticky_action_prob']} odul={r['reward_values']}\n"
            f"{'':15s} getiri={r['return_mean']:.2f} +- {r['return_std']:.2f} "
            f"(min {r['return_min']:.0f}, max {r['return_max']:.0f}) "
            f"uzunluk={r['length_mean']:.0f} (max {r['length_max']})"
        )

    os.makedirs("results", exist_ok=True)
    with open("results/random_baseline.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nKaydedildi: results/random_baseline.json")


if __name__ == "__main__":
    main()