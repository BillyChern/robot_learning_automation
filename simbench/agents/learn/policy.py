"""Learned policy: numpy MLP over generic state features, loaded from runs/<LEARN_RUN>/<task>/policy.npz."""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def features(obs):
    """Current hand, fingers, objects and goal plus pairwise offsets; the previous frame is left out (copycat risk)."""
    o = np.asarray(obs, dtype=np.float32)
    single = o.ndim == 1
    o = o[None] if single else o
    hand, o1, o2, goal = o[:, 0:3], o[:, 4:7], o[:, 11:14], o[:, 36:39]
    rel = [o1 - hand, o2 - hand, goal - hand, goal - o1, goal - o2, o2 - o1]
    f = np.concatenate([o[:, 0:18], goal, *rel], axis=1)
    return f[0] if single else f


class Policy:
    """Average of an MLP ensemble; weights stacked as (members, in, out)."""

    def __init__(self, path):
        z = np.load(path)
        self.mu, self.sd = z["mu"], z["sd"]
        n, k = int(z["n_layers"]), int(z["n_nets"])
        self.layers = [(np.stack([z[f"w{j}_{i}"] for j in range(k)]), np.stack([z[f"b{j}_{i}"] for j in range(k)])[:, None])
                       for i in range(n)]

    def reset(self):
        pass

    def act(self, obs):
        h = np.clip((features(obs) - self.mu) / self.sd, -10, 10)[None, None]
        for i, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0)
        return np.clip(h.mean(axis=(0, 1)), -1, 1).astype(np.float32)


def make(task):
    out = os.environ.get("LEARN_OUT") or os.path.join(HERE, "runs", os.environ.get("LEARN_RUN", "agent"), task)
    return Policy(os.path.join(out, "policy.npz"))
