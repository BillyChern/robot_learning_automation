"""SAC with one independent network per task, batched over tasks with bmm."""
import math
import torch
import torch.nn.functional as F

OBS, ACT, HID = 39, 4, 256
LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


class BMLP(torch.nn.Module):
    """K independent MLPs evaluated together; x is [K, B, in]."""

    def __init__(self, k, sizes, ln=False):
        super().__init__()
        self.ln = ln
        self.w = torch.nn.ParameterList()
        self.b = torch.nn.ParameterList()
        for i, o in zip(sizes[:-1], sizes[1:]):
            bound = 1 / math.sqrt(i)
            self.w.append(torch.nn.Parameter(torch.empty(k, i, o).uniform_(-bound, bound)))
            self.b.append(torch.nn.Parameter(torch.empty(k, 1, o).uniform_(-bound, bound)))

    def forward(self, x):
        n = len(self.w)
        for j in range(n):
            x = torch.baddbmm(self.b[j], x, self.w[j])
            if j < n - 1:
                if self.ln:
                    x = F.layer_norm(x, x.shape[-1:])
                x = F.relu(x)
        return x


class Actor(torch.nn.Module):
    def __init__(self, k, hid=HID):
        super().__init__()
        self.net = BMLP(k, [OBS, hid, hid, hid, 2 * ACT], ln=True)

    def dist(self, obs):
        mu, log_std = self.net(obs).chunk(2, -1)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (torch.tanh(log_std) + 1)
        return mu, log_std

    def sample(self, obs):
        mu, log_std = self.dist(obs)
        std = log_std.exp()
        u = mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        logp = logp - (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return a, logp

    def mode(self, obs):
        return torch.tanh(self.dist(obs)[0])


class Critic(torch.nn.Module):
    """Two Q networks per task, stored as 2K batched MLPs."""

    def __init__(self, k, hid=HID):
        super().__init__()
        self.k = k
        self.net = BMLP(2 * k, [OBS + ACT, hid, hid, hid, 1], ln=True)

    def forward(self, obs, act):
        x = torch.cat([obs, act], -1)
        x = x.unsqueeze(1).expand(-1, 2, -1, -1).reshape(2 * self.k, x.shape[1], x.shape[2])
        return self.net(x).view(self.k, 2, -1)


class SAC:
    def __init__(self, k, device, lr=3e-4, gamma=0.99, tau=0.005, hid=HID, init_alpha=0.1):
        self.k, self.device, self.gamma, self.tau = k, device, gamma, tau
        self.actor = Actor(k, hid).to(device)
        self.critic = Critic(k, hid).to(device)
        self.target = Critic(k, hid).to(device)
        self.target.load_state_dict(self.critic.state_dict())
        self.log_alpha = torch.full((k,), math.log(init_alpha), device=device, requires_grad=True)
        self.target_ent = -float(ACT)
        cap = device != "cpu"
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr, capturable=cap)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=lr, capturable=cap)
        self.opt_al = torch.optim.Adam([self.log_alpha], lr=lr, capturable=cap)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        a = self.actor.mode(o) if deterministic else self.actor.sample(o)[0]
        return a.cpu().numpy()

    def update(self, o, a, r, o2, d):
        """All inputs are [K, B, ...] tensors on device; d is the terminal mask (1 = no bootstrap)."""
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = self.actor.sample(o2)
            q2 = self.target(o2, a2).min(1).values - alpha[:, None] * logp2
            y = r + self.gamma * (1 - d) * q2
        q = self.critic(o, a)
        lc = ((q - y.unsqueeze(1)) ** 2).mean(-1).sum()
        self.opt_c.zero_grad(set_to_none=True)
        lc.backward()
        self.opt_c.step()

        pa, logp = self.actor.sample(o)
        for p in self.critic.parameters():
            p.requires_grad_(False)
        qp = self.critic(o, pa).min(1).values
        for p in self.critic.parameters():
            p.requires_grad_(True)
        la = (alpha[:, None] * logp - qp).mean(-1).sum()
        self.opt_a.zero_grad(set_to_none=True)
        la.backward()
        self.opt_a.step()

        lal = -(self.log_alpha[:, None] * (logp.detach() + self.target_ent)).mean(-1).sum()
        self.opt_al.zero_grad(set_to_none=True)
        lal.backward()
        self.opt_al.step()

        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.target.parameters()):
                tp.lerp_(p, self.tau)
        return lc.detach(), (-logp.detach().mean(-1)), q.detach().mean((1, 2))

    def graph_update(self, buf, meta_t, batch, n_updates, new_rows=None, ptr_t=None):
        """CUDA-graph: write new_rows [K, N, W] into buf at rows ptr_t.., then n_updates SAC updates.

        meta_t [2, K]: per task start row and number of valid rows (ring buffer)."""
        K = self.k
        kk = torch.arange(K, device=self.device)[:, None]
        out = {}
        if new_rows is not None:
            ar = torch.arange(new_rows.shape[1], device=self.device)

        def body():
            if new_rows is not None:
                buf.index_copy_(1, (ar + ptr_t) % buf.shape[1], new_rows)
            for _ in range(n_updates):
                idx = (meta_t[0].long()[:, None] + (torch.rand(K, batch, device=self.device) * meta_t[1][:, None]).long()) % buf.shape[1]
                tb = buf[kk, idx]
                o, a, r, o2 = tb[..., :39], tb[..., 39:43], tb[..., 43], tb[..., 44:]
                out["stats"] = self.update(o, a, r, o2, torch.zeros_like(r))

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()

        def replay():
            g.replay()
            return out["stats"]
        return replay

    def actor_state(self, i):
        """Plain tensors of task i's actor, for single-task loading."""
        return {"w": [w[i].detach().cpu().clone() for w in self.actor.net.w],
                "b": [b[i].detach().cpu().clone() for b in self.actor.net.b]}

    def state(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "target": self.target.state_dict(), "log_alpha": self.log_alpha.detach().cpu()}
