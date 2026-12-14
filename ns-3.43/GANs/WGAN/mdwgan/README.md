# Objective-adaptive MD-WGAN

Implementation and per-seed results of the objective-adaptive multi-discriminator
WGAN framework for the Internet of Vehicles: conditional generators at roadside
units, critics on vehicles, and a controller that sets the training
configuration from the deployment's cost priorities.

## Layout

```
core/
  adaptive.py    objective-adaptive controller (static policy, online dual ascent)
  agent.py       critic selection: DQN and rule-based selectors
  setsel.py      critic selection: lazy-greedy and genetic search
  game.py        game-theoretic epoch allocation
  models.py      conditional generator and critic, gradient penalty
  network.py     channel, latency and traffic model
  trainer.py     training loop, configuration and evaluation
  baselines.py   HVS-GAN, FedAvg-GAN, MD-GAN, early-update MD-GAN
  data.py        sampled NGSIM data (NGSIM-S)
  ngsim.py       full NGSIM release (NGSIM-F) and TGSIM
experiments/
  suite.py          experiment matrix
  runner.py         parallel, resumable runner
  prewarm.py        builds the dataset cache
  tgsim_prepare.py  converts TGSIM to the NGSIM column layout
  ns3_replay.py     replays recorded rounds over ns-3 802.11p
                    (ns-3.43/scratch/mdwgan-replay.cc)
results/            one JSON record per configuration and seed
```

## Requirements

Python 3 with `numpy`, `pandas`, `scipy`, `torch` and `psutil`.

## Data

- **NGSIM-S**: `../data.csv`, included in this repository.
- **NGSIM-F**: the full public release (data.transportation.gov, dataset
  `8ect-6jqj`), saved as `../ngsim_full/ngsim_full.csv`.
- **TGSIM**: the I-90/I-94 trajectories (data.transportation.gov, dataset
  `6a6e-vfvi`), converted with
  `python experiments/tgsim_prepare.py IN.csv ../tgsim/tgsim_i90_94.csv`.

## Running

From this directory:

```bash
# NGSIM-S
python experiments/runner.py --suites sota adaptive knobs ablation baseline \
    --generators 2 --seeds 5 --rounds 60 --out runs/NGSIM-S

# NGSIM-F
python experiments/runner.py --suites adaptive adaptive_baselines scale_rsu scale_pool \
    --noniid ngsim --generators 2 --seeds 5 --rounds 60 --out runs/NGSIM-F

# TGSIM
python experiments/runner.py --suites sota adaptive \
    --noniid tgsim --generators 2 --seeds 5 --rounds 60 --out runs/TGSIM
```

The runner skips every record that already exists in the output folder. The
epoch allocation uses measured wall-clock time, so repeated runs can differ
slightly.

## Results

| Folder | Content |
|---|---|
| `results/NGSIM-S/sota` | proposed framework (fixed) and the four baselines |
| `results/NGSIM-S/adaptive` | controller off, static and online, five weightings |
| `results/NGSIM-S/knobs` | controller ablation, one setting at a time |
| `results/NGSIM-S/ablation` | component ablation |
| `results/NGSIM-S/baseline` | critic-selection strategies |
| `results/NGSIM-F/adaptive` | proposed framework, balanced weighting |
| `results/NGSIM-F/adaptive_baselines` | controller attached to MD-GAN and early-update MD-GAN, balanced weighting |
| `results/NGSIM-F/scale_rsu`, `scale_pool` | scalability in RSUs and in pool size |
| `results/TGSIM/sota`, `adaptive` | second dataset |

Files are named `<configuration>__seed<n>.json`. Each holds

- `config`: the full configuration;
- `rounds`: one entry per RSU and round, with the active critics, epochs,
  losses, latency (s), traffic (bytes), compute (`cpu_usage`) and memory (MB);
- `evals`: accuracy after every round (RMSE, MAE, minADE, CRPS, PICP, mode
  coverage).

Reported costs are means over the last 20% of the rounds; accuracy is the value
after the last round.
