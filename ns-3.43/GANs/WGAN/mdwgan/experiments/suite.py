"""Experiment matrix.

Each entry returns a list of Config overrides; `runner.py` expands these over
seeds and executes them.
"""
from dataclasses import replace
from core.trainer import Config


def _c(base, name, **kw):
    return replace(base, name=name, **kw)


def adaptive(base):
    """Objective-adaptive control under the five weightings: no controller, the
    static policy and the online controller.
    """
    from core.adaptive import SCENARIOS
    out = []
    for name, a in SCENARIOS.items():
        for mode in ("none", "static", "online"):
            out.append(_c(base, f"adapt-{name}-{mode}",
                          objective_weights=a, adaptive_cfg=mode))
    return out


# ---------------------------------------------------------------------------
# Component ablations.
# ---------------------------------------------------------------------------
def ablations(base):
    return [
        _c(base, "full"),

        # -- leave one out --
        _c(base, "no-rl",        selector="random"),
        _c(base, "no-game",      use_game=False),
        _c(base, "no-ensemble",  use_ensemble=False),

        # -- leave two out --
        _c(base, "no-rl-game",      selector="random", use_game=False),
        _c(base, "no-rl-ensemble",  selector="random", use_ensemble=False),
        _c(base, "no-game-ensemble", use_game=False, use_ensemble=False),

        # -- all three off: the plain federated WGAN skeleton --
        _c(base, "none", selector="random", use_game=False, use_ensemble=False),

        # -- finer-grained variants of each mechanism --
        # Epoch game with fixed parameters.
        _c(base, "static-game", adaptive_game=False),
        # No context conditioning.
        _c(base, "unconditional", conditional=False),
        # No supervised term.
        _c(base, "no-supervised", lambda_sup=0.0),
        # No adversarial term.
        _c(base, "supervised-only", use_adversarial=False),
        # Performance-weighted ensemble.
        _c(base, "ensemble-weighted", ensemble_weighting="performance"),
    ]


# ---------------------------------------------------------------------------
# Critic-selection strategies.
# ---------------------------------------------------------------------------
def selection_baselines(base):
    return [
        _c(base, "sel-dqn",        selector="dqn"),
        _c(base, "sel-random",     selector="random"),
        _c(base, "sel-greedy",     selector="greedy"),
        _c(base, "sel-roundrobin", selector="roundrobin"),
        _c(base, "sel-all",        selector="all"),
        _c(base, "sel-genetic",    selector="genetic"),
        _c(base, "sel-lazygreedy", selector="lazygreedy"),
        _c(base, "sel-residence",  selector="residence"),
    ]


# ---------------------------------------------------------------------------
# Sensitivity studies.
# ---------------------------------------------------------------------------
def sensitivity(base):
    out = []

    # (a) subset size k: the accuracy/resource knob.
    for k in (1, 2, 3, 4, 5):
        out.append(_c(base, f"k{k}", top_k=k))

    # (b) discriminator pool size per generator (scalability in K).
    for dpg in (3, 5, 8):
        out.append(_c(base, f"pool{dpg}", disc_per_gen=dpg, top_k=min(3, dpg)))

    # (c) generator count (scalability in N_G).
    for ng in (2, 4, 6):
        out.append(_c(base, f"gens{ng}", n_generators=ng))

    # (d) reward weighting.
    scenarios = {
        "rw-balanced":   (0.2, 0.2, 0.2, 0.2, 0.2),
        "rw-accuracy":   (0.4, 0.15, 0.15, 0.15, 0.15),
        "rw-delay":      (0.15, 0.4, 0.15, 0.15, 0.15),
        "rw-network":    (0.15, 0.15, 0.4, 0.15, 0.15),
        "rw-resource":   (0.14, 0.14, 0.14, 0.29, 0.29),
    }
    for nm, w in scenarios.items():
        out.append(_c(base, nm, reward_weights=w))

    # (e) supervised/adversarial balance.
    for ls in (0.0, 1.0, 5.0, 10.0, 25.0):
        out.append(_c(base, f"lsup{ls:g}", lambda_sup=ls))

    # (f) interference coefficient of the coordination game.
    for g in (0.0, 0.3, 0.5, 0.7, 0.9):
        out.append(_c(base, f"gnash{g:g}", gamma_nash=g))

    return out


# ---------------------------------------------------------------------------
# Data partitioning.
# ---------------------------------------------------------------------------
def noniid(base):
    """Data partitioning across the critics."""
    return [_c(base, f"noniid-{s}", noniid=s)
            for s in ("segment", "lane", "iid-split", "natural", "shuffled")]


def diversity(base):
    """Diversity mechanisms: mode-seeking regulariser and best-of-k supervision."""
    out = [_c(base, "div-none")]
    for lam in (0.1, 0.5, 1.0):
        out.append(_c(base, f"div-ms{lam:g}", lambda_div=lam))
    out.append(_c(base, "div-bok", sup_mode="best_of_k"))
    out.append(_c(base, "div-bok-ms0.5", sup_mode="best_of_k", lambda_div=0.5))
    for k in (4, 16):
        out.append(_c(base, f"div-bok-k{k}", sup_mode="best_of_k", sup_k=k))
    return out


def sota(base):
    """External comparison methods, all under one evaluation protocol."""
    best = dict(selector="greedy", sup_mode="best_of_k")
    return [
        _c(base, "ours", **best),
        _c(base, "ours-dqn"),
        _c(base, "hvs-gan", method="hvs-gan"),
        _c(base, "fedavg-gan", method="fedavg-gan"),
        _c(base, "md-gan", method="md-gan"),
        _c(base, "early-update-mdgan", method="early-update-mdgan"),
    ]


def knobs(base):
    """Controller ablation: one setting enabled at a time, plus all and none, under
    the network and resource weightings.
    """
    from core.adaptive import SCENARIOS
    out = []
    for scen in ("network", "resource"):
        a = SCENARIOS[scen]
        out.append(_c(base, f"knob-{scen}-none", objective_weights=a,
                      adaptive_cfg="none"))
        out.append(_c(base, f"knob-{scen}-all", objective_weights=a,
                      adaptive_cfg="static"))
        for k in ("top_k", "E_G", "sync_every", "lambda_sup"):
            out.append(_c(base, f"knob-{scen}-{k}", objective_weights=a,
                          adaptive_cfg="static", adaptive_knobs=(k,)))
    return out


# ---------------------------------------------------------------------------
# Scalability.  Selection strategies of the proposed framework (DQN, greedy,
# random), each with the objective-adaptive controller (static policy,
# balanced weighting) so only the selector differs, plus the related-work
# baselines at their fixed configurations.  k = 3 throughout
# (all critics active when the pool has 3).
#   scale_pool: N_G = 2, local pool 3 / 5 / 8 / 10
#   scale_rsu : pool 5, N_G = 2 / 4 / 6 / 8
# The baselines load one shipped per-node dataset per vehicle and only 20
# exist, so they are limited to N_G * pool <= 20 here.
# ---------------------------------------------------------------------------
_SCALE_SEL = ("dqn", "greedy", "random")
_SCALE_BL = ("hvs-gan", "fedavg-gan", "early-update-mdgan")
_MAX_BASELINE_NODES = 20
_SCALE_ALPHA = (0.2, 0.2, 0.2, 0.2, 0.2)


def _scale_arms(base, tag, n_gen, pool):
    out = [_c(base, f"{tag}-{sel}", n_generators=n_gen, disc_per_gen=pool,
              top_k=min(3, pool), selector=sel, adaptive_cfg="static",
              objective_weights=_SCALE_ALPHA)
           for sel in _SCALE_SEL]
    # Shipped per-node datasets cap the baselines at 20 vehicles; the full
    # NGSIM shards (noniid="ngsim") have no such limit.
    if base.noniid.startswith("ngsim") or n_gen * pool <= _MAX_BASELINE_NODES:
        out += [_c(base, f"{tag}-{m}", n_generators=n_gen, disc_per_gen=pool,
                   top_k=min(3, pool), method=m) for m in _SCALE_BL]
    return out


def scale_pool(base):
    return [a for pool in (3, 5, 8, 10) for a in _scale_arms(base, f"pool{pool}", 2, pool)]


def scale_rsu(base):
    return [a for g in (2, 4, 6, 8) for a in _scale_arms(base, f"rsu{g}", g, 5)]


def partition(base):
    """Full-NGSIM partitioning control: site-aware shards vs the same tracks
    redealt uniformly within each RSU (statistically identical shards)."""
    best = dict(selector="greedy", sup_mode="best_of_k")
    return [_c(base, "part-site", noniid="ngsim", **best),
            _c(base, "part-shuffled", noniid="ngsim-shuffled", **best)]


def sens_channel(base):
    """Training-side channel sensitivity (full NGSIM): mobility dropout off or
    doubled, and independent feedback loss of 10/20/30%, for the adaptive
    framework (balanced weighting, static policy) and two baselines.  The
    unperturbed level is adapt-balanced-static (adaptive suite) and the
    baselines of the sota suite."""
    from core.adaptive import SCENARIOS
    arms = {"ours": dict(objective_weights=SCENARIOS["balanced"], adaptive_cfg="static"),
            "fedavg-gan": dict(method="fedavg-gan"),
            "early-update-mdgan": dict(method="early-update-mdgan")}
    levels = {"drop-off": dict(mobility_dropout=False), "drop-x2": dict(dropout_scale=2.0),
              "loss10": dict(packet_loss=0.1), "loss20": dict(packet_loss=0.2),
              "loss30": dict(packet_loss=0.3)}
    return [_c(base, f"sens-{lv}-{m}", **kw, **lk)
            for lv, lk in levels.items() for m, kw in arms.items()]


def adaptive_baselines(base):
    """The objective-adaptive controller attached to the two multi-critic baselines,
    static and online, under the five weightings.
    """
    from core.adaptive import SCENARIOS
    out = []
    for m in ("md-gan", "early-update-mdgan"):
        for name, a in SCENARIOS.items():
            for mode in ("static", "online"):
                out.append(_c(base, f"actl-{m}-{name}-{mode}", method=m,
                              objective_weights=a, adaptive_cfg=mode))
    return out


SUITES = {
    "sens_channel": sens_channel,
    "adaptive_baselines": adaptive_baselines,
    "knobs": knobs,
    "adaptive": adaptive,
    "sota": sota,
    "diversity": diversity,
    "ablation": ablations,
    "baseline": selection_baselines,
    "sensitivity": sensitivity,
    "noniid": noniid,
    "scale_pool": scale_pool,
    "scale_rsu": scale_rsu,
    "partition": partition,
}
