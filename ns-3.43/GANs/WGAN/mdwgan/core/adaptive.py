"""Objective-adaptive configuration control.

Maps the deployment's objective weights alpha to the training settings:

    top_k        number of active critics
    E_G          generator steps per round
    sync_every   generator steps between two synchronisations
    lambda_sup   weight of the supervised term
    sup_mode     supervision on the mean of the draws, or best-of-k

`StaticPolicy` sets the configuration once, before training.
`OnlineController` starts from the same map and updates it every round by dual
ascent on the realised cost terms.
"""
import numpy as np


# Knob ranges. Each is (lo, hi); the controller only moves inside these.
BOUNDS = {
    "top_k": (1, 5),
    "E_G": (2, 25),
    "sync_every": (1, 4),
    "lambda_sup": (0.0, 25.0),
}

# Effect of raising each knob on each cost term (+1: the term increases).
#                  train   cpu   mem   lat  traffic
DIRECTION = {
    "top_k":      (-1.0, +1.0, +1.0, +1.0, +1.0),
    "E_G":        (-1.0, +1.0,  0.0, +1.0, +1.0),
    "sync_every": (+1.0, -0.3,  0.0, -1.0, -1.0),
    "lambda_sup": (-0.5,  0.0,  0.0,  0.0,  0.0),
}


def _clip(name, v):
    lo, hi = BOUNDS[name]
    return float(np.clip(v, lo, hi))


class StaticPolicy:
    """Map an alpha vector to a configuration once, before training.

    alpha = (training, compute, memory, latency, traffic), summing to one.
    """

    name = "static-policy"

    def __init__(self, alpha, base=None):
        self.alpha = np.asarray(alpha, float)
        self.alpha = self.alpha / max(self.alpha.sum(), 1e-9)
        self.base = dict(top_k=3, E_G=15, sync_every=1, lambda_sup=10.0)
        if base:
            self.base.update(base)

    def configure(self):
        a = self.alpha
        cfg = dict(self.base)
        # Positive score: raising this knob is expensive under this alpha.
        for knob, d in DIRECTION.items():
            cost = float(np.dot(a, np.asarray(d, float)))
            lo, hi = BOUNDS[knob]
            span = hi - lo
            # Move proportionally against the cost direction, at most half the
            # range, so a single weighting can never drive a knob to a corner.
            cfg[knob] = _clip(knob, cfg[knob] - 0.5 * span * cost)
        cfg["top_k"] = int(round(cfg["top_k"]))
        cfg["E_G"] = int(round(cfg["E_G"]))
        cfg["sync_every"] = int(round(cfg["sync_every"]))
        # Accuracy-weighted deployments use mean supervision (slightly better RMSE);
        # all others use best-of-k (better calibration).
        cfg["sup_mode"] = "mean" if a[0] > 0.35 else "best_of_k"
        return cfg


class OnlineController(StaticPolicy):
    """Static map plus dual ascent on the realised cost terms.

    A term that takes more than its weighted share of the realised total raises
    its multiplier, which pushes down the settings that drive it; a term below
    its share relaxes them.
    """

    name = "online-controller"

    def __init__(self, alpha, base=None, lr=0.25, ema=0.7):
        super().__init__(alpha, base)
        self.lr = lr
        self.ema = ema
        self.mult = np.ones(5)        # dual variables, one per cost term
        self.avg = None               # smoothed realised terms
        self.cfg = self.configure()
        self.history = []

    def update(self, terms):
        """terms: realised normalised (train, cpu, mem, latency, traffic) in [0,1]."""
        t = np.asarray(terms, float)
        t = np.clip(np.nan_to_num(t, nan=0.0), 0.0, 1.0)
        self.avg = t if self.avg is None else self.ema * self.avg + (1 - self.ema) * t

        # A term's fair share of the realised total, given its weight.
        total = float(self.avg.sum()) + 1e-9
        share = self.avg / total
        excess = share - self.alpha            # >0 means over-consuming
        self.mult = np.clip(self.mult * np.exp(self.lr * excess), 0.25, 4.0)

        eff = self.alpha * self.mult
        eff = eff / max(eff.sum(), 1e-9)

        cfg = dict(self.base)
        for knob, d in DIRECTION.items():
            cost = float(np.dot(eff, np.asarray(d, float)))
            lo, hi = BOUNDS[knob]
            cfg[knob] = _clip(knob, cfg[knob] - 0.5 * (hi - lo) * cost)
        cfg["top_k"] = int(round(cfg["top_k"]))
        cfg["E_G"] = int(round(cfg["E_G"]))
        cfg["sync_every"] = int(round(cfg["sync_every"]))
        cfg["sup_mode"] = "mean" if eff[0] > 0.35 else "best_of_k"
        self.cfg = cfg
        self.history.append({"terms": t.tolist(), "mult": self.mult.tolist(),
                             **{k: cfg[k] for k in BOUNDS}})
        return cfg


SCENARIOS = {
    # (alpha_G, cpu, mem, latency, traffic)
    "balanced":  (0.20, 0.20, 0.20, 0.20, 0.20),
    "accuracy":  (0.40, 0.15, 0.15, 0.15, 0.15),
    "delay":     (0.15, 0.15, 0.15, 0.40, 0.15),
    "network":   (0.15, 0.15, 0.15, 0.15, 0.40),
    "resource":  (0.14, 0.29, 0.29, 0.14, 0.14),
}


# ---------------------------------------------------------------------------
# Knob ablation: `only` restricts the policy to a subset of the knobs and
# leaves the rest at their defaults.
# ---------------------------------------------------------------------------

class RestrictedPolicy(StaticPolicy):
    """StaticPolicy restricted to a named subset of knobs."""

    name = "restricted-policy"

    def __init__(self, alpha, base=None, only=()):
        super().__init__(alpha, base)
        self.only = tuple(only) if only else tuple(BOUNDS)

    def configure(self):
        a = self.alpha
        cfg = dict(self.base)
        for knob, d in DIRECTION.items():
            if knob not in self.only:
                continue          # left at its default: this is the ablation
            cost = float(np.dot(a, np.asarray(d, float)))
            lo, hi = BOUNDS[knob]
            cfg[knob] = _clip(knob, cfg[knob] - 0.5 * (hi - lo) * cost)
        cfg["top_k"] = int(round(cfg["top_k"]))
        cfg["E_G"] = int(round(cfg["E_G"]))
        cfg["sync_every"] = int(round(cfg["sync_every"]))
        cfg["sup_mode"] = ("mean" if ("sup_mode" in self.only and a[0] > 0.35)
                           else self.base.get("sup_mode", "best_of_k"))
        return cfg
