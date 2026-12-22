"""One small network shared by every drone (actor and critic).

Neighbours are read with a "deep sets" layer: the same little network is
applied to each neighbour and the results are averaged, so the order of the
neighbours does not matter and an empty slot (a 2-drone swarm has only one
neighbour) is simply left out. Everything is float32.

Smaller policies: only the actor (the part that flies the drone) is shrunk;
the critic is used only during training. Two ways:
  - after training ("post-training"): quantize_actor_(net, "int8"|"int4"|"ternary")
    rounds every actor weight to 255, 15 or 3 levels per output row;
  - during training ("ternary-aware"): ActorCritic(quant="ternary") flies with
    ternary weights from the start, keeping float copies only to learn with.
Biases, per-row scales and the arithmetic stay float32.
"""
import torch
import torch.nn as nn


def _quant(w, mode):
    """Round a weight matrix row by row. Returns float32 values on the quantized grid."""
    if mode == "ternary":                      # three levels: -a, 0, +a (Li et al. 2016)
        delta = 0.7 * w.abs().mean(dim=1, keepdim=True)
        keep = (w.abs() > delta).float()
        a = (w.abs() * keep).sum(1, keepdim=True) / keep.sum(1, keepdim=True).clamp(min=1)
        return a * torch.sign(w) * keep
    bits = {"int8": 8, "int4": 4}[mode]
    qmax = 2 ** (bits - 1) - 1                 # 127 or 7 steps each side of zero
    s = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
    return torch.round(w / s).clamp(-qmax, qmax) * s


class QLinear(nn.Linear):
    """A linear layer that can fly with ternary weights while learning float ones."""
    quant = None

    def forward(self, x):
        if self.quant is None:
            return super().forward(x)
        w = self.weight + (_quant(self.weight, self.quant) - self.weight).detach()  # straight-through
        return nn.functional.linear(x, w, self.bias)


class Encoder(nn.Module):
    def __init__(self, h=64, self_dim=9, lin=nn.Linear):
        super().__init__()
        self.self_net = nn.Sequential(lin(self_dim, h), nn.Tanh())
        self.nb_net = nn.Sequential(lin(6, h), nn.Tanh(), lin(h, h), nn.Tanh())
        self.trunk = nn.Sequential(lin(2 * h, h), nn.Tanh(), lin(h, h), nn.Tanh())

    def forward(self, s, nb, m):
        e = self.nb_net(nb) * m.unsqueeze(-1)
        e = e.sum(-2) / m.sum(-1, keepdim=True).clamp(min=1.0)
        return self.trunk(torch.cat([self.self_net(s), e], -1))


class ActorCritic(nn.Module):
    def __init__(self, h=64, self_dim=9, quant=None):
        super().__init__()
        lin = QLinear if quant else nn.Linear
        self.pi_enc = Encoder(h, self_dim, lin); self.v_enc = Encoder(h, self_dim)
        self.mu = lin(h, 3); self.v = nn.Linear(h, 1)
        self.log_std = nn.Parameter(torch.full((3,), -0.5))
        nn.init.orthogonal_(self.mu.weight, 0.01); nn.init.zeros_(self.mu.bias)
        if quant:
            for mod in self.actor_linears():
                mod.quant = quant

    def actor_linears(self):
        return [m for m in list(self.pi_enc.modules()) + [self.mu] if isinstance(m, nn.Linear)]

    def dist(self, s, nb, m):
        mu = self.mu(self.pi_enc(s, nb, m))
        return torch.distributions.Normal(mu, self.log_std.exp())

    def value(self, s, nb, m):
        return self.v(self.v_enc(s, nb, m)).squeeze(-1)

    @torch.no_grad()
    def act_mean(self, s, nb, m):
        return self.mu(self.pi_enc(s, nb, m)).clamp(-1, 1)


@torch.no_grad()
def quantize_actor_(net, mode):
    """Post-training: overwrite the actor's weights with their quantized values."""
    for m in net.actor_linears():
        m.weight.copy_(_quant(m.weight, mode))
        if isinstance(m, QLinear):
            m.quant = None
    return net


def actor_bytes(net, mode=None):
    """Storage for the actor: weights at their bit width, plus float32 biases and row scales."""
    bits = {None: 32, "int8": 8, "int4": 4, "ternary": 2}[mode]
    w = sum(m.weight.numel() for m in net.actor_linears())
    rows = sum(m.weight.shape[0] for m in net.actor_linears())
    b = sum(m.bias.numel() for m in net.actor_linears())
    return w * bits / 8 + 4 * b + (0 if mode is None else 4 * rows)
