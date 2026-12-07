"""Deterministic SAC policies (tanh of the Gaussian mean), one network per task."""
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


class Policy:
    def __init__(self, path):
        st = torch.load(path, map_location="cpu", weights_only=False)
        self.w = [w.float() for w in st["w"]]
        self.b = [b.float().reshape(-1) for b in st["b"]]

    @torch.no_grad()
    def act(self, obs):
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32))
        n = len(self.w)
        for j in range(n):
            x = x @ self.w[j] + self.b[j]
            if j < n - 1:
                x = torch.relu(torch.nn.functional.layer_norm(x, x.shape[-1:]))
        return torch.tanh(x[:4]).numpy()

    def reset(self):
        pass


def make(task):
    torch.set_num_threads(1)
    d = f"{HERE}/ckpt/{task}"
    path = f"{d}/final.pt" if os.path.exists(f"{d}/final.pt") else f"{d}/best.pt"
    return Policy(path)
