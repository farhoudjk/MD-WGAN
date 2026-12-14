# Objective-Adaptive Multi-Discriminator WGAN Training for Resource-Constrained Internet of Vehicles

Official implementation and simulation environment for:

> F. Jafari Kaleibar, A. M. Zaki, and M. Litoiu, "Objective-Adaptive Multi-Discriminator WGAN Training for Resource-Constrained Internet of Vehicles," *Vehicular Communications* (under review), 2026.

This repository contains two components:

1. **Vehicular network simulation** (ns-3 + SUMO) — models the IoV
   communication environment, mobility, and V2I links.
2. **MD-WGAN training pipeline** (`ns-3.43/GANs/WGAN/mdwgan`) — the
   objective-adaptive controller, the multi-discriminator WGAN, the
   baselines, and the per-seed results on the NGSIM and TGSIM datasets.

---

## Repository Structure

```
MD-WGAN/
├── ns-3.43/                       # ns-3 network simulator core
│   ├── scratch/
│   │   └── dsrc-simulations4.cc   # main DSRC/V2I simulation entry point
│   └── GANs/
│       └── WGAN/
│           └── mdwgan/            # Python training code and results
│               ├── core/          # controller, models, selection, baselines
│               ├── experiments/   # experiment matrix and runner
│               └── results/       # per-seed records (NGSIM and TGSIM)
├── netanim-3.109/                 # NetAnim visualization tool
├── bake/                          # ns-3 build tool
├── build.py                       # builds ns-3 + NetAnim
├── constants.py
├── util.py
└── README.md
```

---

## 1. Setting Up and Running the ns-3 Simulation

This repo follows the standard `ns-3-allinone` layout. To build ns-3 and
NetAnim:

```bash
./build.py --enable-examples --enable-tests
```

This builds `ns-3.43` and `netanim-3.109`. Build time is typically
15–30 minutes depending on your machine.

### Running the DSRC/V2I simulation

The main simulation entry point is:

```
ns-3.43/scratch/dsrc-simulations4.cc
```

From the `ns-3.43` directory, run it with:

```bash
cd ns-3.43
./ns3 run scratch/dsrc-simulations4
```

Or, to pass simulation parameters (adjust flags to match what the script
accepts):

```bash
./ns3 run "scratch/dsrc-simulations4 --numVehicles=40 --simTime=150 --numRSU=8"
```

Simulation output (trace files, mobility logs, resource/latency metrics)
is written by the simulation. The Python training pipeline below runs
independently of it.

### Visualizing with NetAnim

```bash
cd netanim-3.109
./NetAnim
```

Open the `.xml` animation trace produced by the ns-3 run.

---

## 2. Setting Up the Python Training Pipeline (MD-WGAN)

The objective-adaptive controller, critic selection, game-theoretic epoch
allocation, multi-discriminator WGAN and baselines (HVS-GAN, FedAvg-GAN,
MD-GAN, early-update MD-GAN) are implemented under
[`ns-3.43/GANs/WGAN/mdwgan`](./ns-3.43/GANs/WGAN/mdwgan).

```bash
cd ns-3.43/GANs/WGAN/mdwgan
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install numpy pandas scipy torch psutil

# baselines and adaptive framework on NGSIM, five seeds
python experiments/runner.py --suites sota adaptive \
    --generators 2 --seeds 5 --rounds 60 --out runs/NGSIM-S
```

The [package README](./ns-3.43/GANs/WGAN/mdwgan/README.md) lists the commands
for the ablations, the scalability study and the second dataset, and describes
the result files.

---

## Datasets

The experiments use two real vehicle-trajectory datasets, both published by the
U.S. Department of Transportation:

| Dataset | Content | Use |
|---|---|---|
| [NGSIM](https://data.transportation.gov/stories/s/Next-Generation-Simulation-NGSIM-Open-Data/i5zb-xe34/) | I-80, US-101, Lankershim and Peachtree; a sampled version (NGSIM-S, included) and the full release (NGSIM-F) | main experiments |
| [TGSIM I-90/I-94](https://data.transportation.gov/d/6a6e-vfvi) | freeway trajectories in Chicago recorded by a moving aerial camera | second dataset, repeating the baseline and cost comparison |

The full NGSIM release and TGSIM are not included because of their size. The
[package README](./ns-3.43/GANs/WGAN/mdwgan/README.md#data) explains how to
download and prepare them.

---

## Citation

If you use this code, please cite:

```bibtex
@article{jafarikaleibar2026objective,
  title   = {Objective-Adaptive Multi-Discriminator {WGAN} Training for
             Resource-Constrained {Internet of Vehicles}},
  author  = {Jafari Kaleibar, Farhoud and Zaki, Amr M. and Litoiu, Marin},
  journal = {Vehicular Communications},
  year    = {2026},
  note    = {Under review}
}
```

## License

<!-- TODO: add license (e.g. MIT) -->

## Contact

Farhoud Jafari Kaleibar — farhoud [at] yorku.ca
Department of Electrical and Computer Engineering, York University
