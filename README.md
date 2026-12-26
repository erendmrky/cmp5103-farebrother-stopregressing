# Stop Regressing on MinAtar: HL-Gauss vs. MSE in DQN

A scaled-down reproduction of **Farebrother et al., "Stop Regressing: Training Value Functions via Classification for Scalable Deep RL" (ICML 2024)** for the CMP5103 semester project.

The paper replaces the mean-squared-error (MSE) regression loss of value-based deep RL with a cross-entropy loss on a categorical (histogram) representation of the value, and finds that the **HL-Gauss** target distribution works best. This repository reimplements DQN with both losses from scratch, compares them on the five [MinAtar](https://github.com/kenjyoung/MinAtar) games, and adds an extension that tests robustness to sparse outlier reward spikes.

The full explanation of the method and the discussion of the results are in the project report (submitted as a PDF).

**Report page:** https://erendmrky.github.io/cmp5103-farebrother-stopregressing/

## Repository layout

| Path | What it is |
|---|---|
| `src/networks.py` | Q-network (MinAtar-sized CNN) |
| `src/replay_buffer.py` | Circular replay buffer (NumPy) |
| `src/losses.py` | `HLGaussLoss`: target → histogram (Gaussian CDF over bins), logits → Q, cross-entropy loss |
| `src/agent.py` | DQN agent; MSE when `categorical_loss=None`, otherwise the categorical (HL-Gauss) head |
| `train.py` | One training run; writes `results/.../{game}_{loss}[_spike{K}]_seed{seed}.json` |
| `scripts/run_all.py` | Main experiment: 5 games × 3 seeds × 2 losses, run in parallel |
| `scripts/run_spikes.py` | Extension: reward spikes, 2 games × 2 spike sizes × 3 seeds × 2 losses |
| `scripts/plot_figures.py` | All result figures and tables, from the saved JSON files |
| `scripts/method_figures.py` | Figures for the method section (no training needed) |
| `scripts/explore_env.py` | Random-agent baseline on the five games |
| `results/runs/`, `results/runs_spikes/` | Saved runs (JSON) of the main experiment and the extension |
| `results/runs_pilot/` | Early test runs, used only to choose the value range; not part of the reported results |
| `results/*_commit.txt` | Git commit each experiment was run with |
| `figures/` | Generated figures |
| `docs/` | Report web page (GitHub Pages) |

## Setup

Tested on WSL2 (Ubuntu 24.04), Python 3.12, PyTorch with CUDA. A GPU is optional; the MinAtar network is small and the runtime is dominated by the CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run every command from the repository root.

## Reproducing the results

The saved results are in `results/`, so **all figures can be regenerated without training**:

```bash
python scripts/plot_figures.py     # result figures + tables printed to the console (~1 min)
python scripts/method_figures.py   # method figures (seconds)
```

To rerun the experiments from scratch:

```bash
# one run (about 45 min for 1M frames on one CPU core + GPU)
python train.py --game breakout --loss hlgauss --seed 0

# main experiment: 30 runs of 1M frames, 6 in parallel (about 9 hours on an 8-core CPU)
python scripts/run_all.py

# extension: 24 runs of 1M frames with reward spikes (about 7 hours)
python scripts/run_spikes.py

# random-agent baseline used for normalization
python scripts/explore_env.py
```

Both runners skip runs whose JSON file already exists, so they can be stopped and restarted. Because the saved results are included in this repository, **move or delete `results/runs/` and `results/runs_spikes/` first** to really rerun everything. Runs with the same seed can differ slightly on a GPU.

The exact code version of each experiment is stored in `results/main_experiment_commit.txt` and `results/extension_commit.txt` (`git checkout <hash>` restores it).

## Figures

| Figure | Shows | Paper counterpart | Produced by |
|---|---|---|---|
| `figures/learning_curves.png` | Return over training, per game (mean, min–max over 3 seeds) | Fig. D.7 | `plot_figures.py` |
| `figures/final_improvement.png` | HL-Gauss improvement over MSE per game (final 100k frames) | Fig. D.3 (left) | `plot_figures.py` |
| `figures/aggregate_iqm.png` | IQM of normalized score over all games (0 = random, 1 = final MSE), 95% stratified bootstrap CI | Fig. 2 (left), Fig. D.3 (right) | `plot_figures.py` |
| `figures/max_q.png` | Largest Q estimate per episode over training | — | `plot_figures.py` |
| `figures/spike_robustness.png` | Extension: final return vs. reward spike size | — (new) | `plot_figures.py` |
| `figures/hl_gauss_target.png` | Two-Hot vs. HL-Gauss target for y = 6.2 (paper's Section 3 example) | Section 3 table | `method_figures.py` |
| `figures/boundary_shift.png` | Round-trip bias of HL-Gauss near the support edges | — | `method_figures.py` |

## Main settings

| Setting | Value |
|---|---|
| Environment | MinAtar (breakout, asterix, freeway, seaquest, space_invaders), full action set, sticky actions 0.1 (MinAtar defaults) |
| Training length | 1M frames per run (scaled down from 200M Atari frames) |
| Seeds | 3 per setting |
| Optimizer | Adam, learning rate 1e-4 for **both** losses |
| Discount γ | 0.99 |
| Replay buffer / batch size | 100,000 / 32 |
| Learning starts / update frequency | after 5,000 frames / one update per frame |
| Target network update | every 1,000 updates |
| Exploration ε | 1.0 for the first 5,000 frames, then linear to 0.1 over 100,000 frames |
| HL-Gauss support | [−1, 50], 101 bins, σ/ς = 0.75 |
| Extension | reward spike ±K with probability 0.01 per step, K ∈ {10, 100}; added only to the reward used for learning |

The implementation details that the paper leaves open are discussed in the report.

## References

- J. Farebrother et al., *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL*, ICML 2024.
- K. Young and T. Tian, *MinAtar: An Atari-Inspired Testbed for Thorough and Reproducible Reinforcement Learning Experiments*, 2019. The DQN in this repository was written by me with [`examples/dqn.py`](https://github.com/kenjyoung/MinAtar/blob/4241f24685622cfb52f843cab9bbcf385a53484a/examples/dqn.py) (commit `4241f24`) as a reference; no code from it is included.

## License

MIT, see `LICENSE`.