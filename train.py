"""Train one DQN agent on one MinAtar game and save the results as JSON.

Example: python train.py --game breakout --loss hlgauss --seed 0
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from minatar import Environment

from src.agent import DQNAgent
from src.replay_buffer import ReplayBuffer
from src.losses import HLGaussLoss

# DQN settings, the same as in the MinAtar reference DQN
BATCH_SIZE = 32
BUFFER_SIZE = 100000
GAMMA = 0.99                # discount factor
TARGET_UPDATE_FREQ = 1000   # copy the weights to the target network every 1000 updates
REPLAY_START_SIZE = 5000    # frames of random play before learning starts
EPS_START = 1.0
EPS_END = 0.1
EPS_DECAY_FRAMES = 100000


def parse_args():
    """Command line options; the defaults are the settings of the main experiment."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", type=str, default="breakout")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-frames", type=int, default=1000000)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--loss", type=str, default="mse", choices=["mse", "hlgauss"])
    # HL-Gauss only: value range and number of bins
    parser.add_argument("--v-min", type=float, default=-1.0)
    parser.add_argument("--v-max", type=float, default=50)
    parser.add_argument("--num-bins", type=int, default=101)
    # Extension: with probability spike-prob, add +spike-size or -spike-size to the reward
    parser.add_argument("--spike-prob", type=float, default=0.0)
    parser.add_argument("--spike-size", type=float, default=0.0)
    parser.add_argument("--out-dir", default="results/runs")
    return parser.parse_args()


def set_seed(seed):
    """Seed all global random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_epsilon(frame):
    """Epsilon of epsilon-greedy: 1.0 until learning starts, then linear decay to EPS_END."""
    if frame < REPLAY_START_SIZE:
        return EPS_START
    progress = (frame - REPLAY_START_SIZE) / EPS_DECAY_FRAMES
    eps = EPS_START - (EPS_START - EPS_END) * progress
    return max(EPS_END, eps)


def main():
    torch.set_num_threads(1)  # one CPU thread per run, so parallel runs do not compete
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    env = Environment(args.game)
    env.seed(args.seed)
    in_channels = env.state_shape()[2]
    num_actions = env.num_actions()
    if args.loss == "mse":
        categorical_loss = None
    else:
        categorical_loss = HLGaussLoss(v_min=args.v_min, v_max=args.v_max, num_bins=args.num_bins)

    agent = DQNAgent(in_channels=in_channels, num_actions=num_actions, device=device, lr=args.lr,
                     gamma=GAMMA, seed=args.seed, categorical_loss=categorical_loss)
    buffer = ReplayBuffer(capacity=BUFFER_SIZE, obs_shape=env.state_shape(), seed=args.seed)

    # Separate generator, so the spikes do not change the agent's random numbers
    spike_rng = np.random.default_rng(args.seed + 1000)

    env.reset()
    obs = env.state()
    episode_return = 0.0
    episode_max_q = float("-inf")
    returns = []        # score of every finished episode
    max_qs = []         # largest Q-value seen in every episode
    frame_stamps = []   # frame at which every episode ended
    num_updates = 0
    start_time = time.time()

    for frame in range(args.num_frames):
        # 1) Act in the environment: in state s take action a, observe r and s'
        epsilon = get_epsilon(frame)
        action, max_q = agent.select_action(obs, epsilon)
        episode_max_q = max(episode_max_q, max_q)
        reward, done = env.act(action)

        # 2) Store the transition. Spikes only change the reward used for learning;
        #    episode_return is always the true game score.
        learn_reward = reward
        if args.spike_prob > 0 and spike_rng.random() < args.spike_prob:
            learn_reward += args.spike_size * spike_rng.choice([-1.0, 1.0])
        next_obs = env.state()
        buffer.add(obs=obs, action=action, reward=learn_reward, next_obs=next_obs, done=done)
        episode_return += reward
        obs = next_obs

        if done:
            returns.append(episode_return)
            max_qs.append(episode_max_q)
            frame_stamps.append(frame + 1)
            env.reset()
            obs = env.state()
            episode_return = 0.0
            episode_max_q = float("-inf")

            if len(returns) % 100 == 0:
                avg = np.mean(returns[-100:])
                recent_max_q = max(max_qs[-100:])
                elapsed = time.time() - start_time
                print(f"frame {frame + 1:>8} | episode {len(returns):>6} | "
                      f"avg return (last 100) {avg:6.2f} | "
                      f"max Q (last 100) {recent_max_q:6.2f} | "
                      f"eps {epsilon:.2f} | {elapsed / 60:.1f} min")

        # 3) Learn: one update per frame, on a random batch of stored transitions.
        #    Random batches break the similarity between consecutive steps.
        if frame >= REPLAY_START_SIZE:
            batch = buffer.sample(batch_size=BATCH_SIZE, device=device)
            agent.update(batch)
            num_updates += 1
            if num_updates % TARGET_UPDATE_FREQ == 0:
                agent.update_target()

    # Save the results; the plotting script reads these files
    os.makedirs(args.out_dir, exist_ok=True)
    suffix = f"_spike{args.spike_size:g}" if args.spike_prob > 0 else ""
    out_path = os.path.join(args.out_dir, f"{args.game}_{args.loss}{suffix}_seed{args.seed}.json")
    data = {
        "game": args.game,
        "seed": args.seed,
        "loss": args.loss,
        "lr": args.lr,
        "num_frames": args.num_frames,
        "returns": returns,
        "max_qs": max_qs,
        "frame_stamps": frame_stamps,
        "total_minutes": (time.time() - start_time) / 60,
        "spike_prob": args.spike_prob,
        "spike_size": args.spike_size,
    }
    with open(out_path, "w") as f:
        json.dump(data, f)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()