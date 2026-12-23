"""GAT + GRU trajectory forecaster in plain PyTorch (no torch-geometric needed).

    past 2 s per agent --GRU--> one vector per agent
        --GAT layers--> each agent looks at neighbours within `radius_m`
        --decoder--> correction added to the constant-velocity path, 3 s ahead

GRU: a recurrent network that summarises a sequence (here: the recent motion).
GAT: graph attention; every agent takes a weighted mean of its neighbours, and learns the
weights ("the one walking towards me matters, the one behind me does not").

Three choices do most of the work:
- Agent-centric frames: each agent's inputs are rotated so it always moves along +x. The
  model never has to learn that walking north and walking east are the same thing.
- Forklifts keep the constant-velocity path. No forklift ever drives in the NVIDIA scenes, so
  a learned correction for them would be made up. They still influence people via the graph.
- Residual output: it predicts the *error* of constant velocity, and starts at zero, so an
  untrained model equals the baseline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn

PERSON = 0  # index in forecast.data.CLASSES
VEHICLE_FIT_STEPS = 3  # forklift velocity = mean of the last 0.6 s, like the best baseline
MIN_HEADING_M = 0.2  # moved less than this over the window: heading is noise, use 0


@dataclass(frozen=True)
class ModelConfig:
    obs_steps: int = 10
    pred_steps: int = 15
    dt_s: float = 0.2
    hidden: int = 64
    heads: int = 4
    gat_layers: int = 2
    radius_m: float = 8.0
    k_max: int = 12  # nearest neighbours kept per agent: cost grows with N, not N^2
    dropout: float = 0.1
    n_classes: int = 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def rotate(v: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate (..., 2) vectors by the angle given as cos / sin (broadcast)."""
    x, y = v[..., 0], v[..., 1]
    return torch.stack([cos * x - sin * y, sin * x + cos * y], dim=-1)


def gather_nodes(x: Tensor, idx: Tensor) -> Tensor:
    """x (B, N, D), idx (B, N, K) -> (B, N, K, D): the features of each agent's neighbours."""
    b, n, k = idx.shape
    flat = idx.reshape(b, n * k, 1).expand(-1, -1, x.shape[-1])
    return x.gather(1, flat).view(b, n, k, x.shape[-1])


class GraphAttention(nn.Module):
    """Multi-head attention over neighbours, with edge features (relative motion)."""

    def __init__(self, dim: int, edge_dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("hidden must be divisible by heads")
        self.heads, self.d = heads, dim // heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.edge = nn.Sequential(nn.Linear(edge_dim, dim), nn.ReLU(), nn.Linear(dim, dim + heads))
        self.out = nn.Linear(dim, dim)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h: Tensor, idx: Tensor, edge: Tensor, adj: Tensor) -> Tensor:
        """h (B, N, D); idx (B, N, K) neighbour of each agent; edge (B, N, K, E) that neighbour
        as seen by the agent; adj (B, N, K) False = empty slot."""
        b, n, d = h.shape
        nk = idx.shape[-1]
        x = self.norm1(h)
        q = self.q(x).view(b, n, 1, self.heads, self.d)
        k, v = gather_nodes(self.kv(x), idx).view(b, n, nk, 2, self.heads, self.d).unbind(dim=3)
        e = self.edge(edge)
        e_val, e_bias = e[..., :d].view(b, n, nk, self.heads, self.d), e[..., d:]
        score = ((q * (k + e_val)).sum(-1) / self.d**0.5) + e_bias  # (B, N, K, heads)
        score = score.masked_fill(~adj[..., None], -1e9)
        w = self.drop(score.softmax(dim=2) * adj[..., None])  # no neighbours -> all zeros
        msg = (w[..., None] * (v + e_val)).sum(dim=2).reshape(b, n, d)
        h = h + self.drop(self.out(msg))
        return h + self.drop(self.ff(self.norm2(h)))


class GatGru(nn.Module):
    EDGE_DIM = 7

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden
        self.cls_emb = nn.Embedding(cfg.n_classes, 8)
        self.inp = nn.Linear(4 + 8, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.gats = nn.ModuleList(
            GraphAttention(d, self.EDGE_DIM, cfg.heads, cfg.dropout) for _ in range(cfg.gat_layers)
        )
        self.dec = nn.Sequential(
            nn.Linear(2 * d, 2 * d),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(2 * d, 2 * cfg.pred_steps),
        )
        nn.init.zeros_(self.dec[-1].weight)
        nn.init.zeros_(self.dec[-1].bias)

    def forward(self, obs: Tensor, cls: Tensor, mask: Tensor) -> Tensor:
        """obs (B, N, T, 2) meters, cls (B, N), mask (B, N) -> (B, N, pred, 2) meters."""
        cfg = self.cfg
        b, n, t, _ = obs.shape
        last = obs[:, :, -1]
        disp = last - obs[:, :, 0]
        dist = disp.norm(dim=-1)
        moving = dist > MIN_HEADING_M
        safe = dist.clamp(min=1e-6)
        cos = torch.where(moving, disp[..., 0] / safe, torch.ones_like(dist))
        sin = torch.where(moving, disp[..., 1] / safe, torch.zeros_like(dist))

        # Own past, in the agent's frame (rotate by minus heading).
        c1, s1 = cos[..., None], -sin[..., None]
        pos = rotate(obs - last[:, :, None], c1, s1)
        vel = torch.diff(obs, dim=2) / cfg.dt_s
        vel = rotate(torch.cat([vel[:, :, :1], vel], dim=2), c1, s1)
        emb = self.cls_emb(cls)
        x = self.inp(torch.cat([pos, vel, emb[:, :, None].expand(-1, -1, t, -1)], dim=-1))
        _, h = self.gru(torch.relu(x).reshape(b * n, t, -1))
        h = own = h[-1].view(b, n, -1)

        # Neighbours, as seen by each agent.
        v = (last - obs[:, :, -3]) / (2 * cfg.dt_s)
        rel_p = last[:, None] - last[:, :, None]  # (B, i, j, 2): from i to j
        gap = rel_p.norm(dim=-1)
        near = (gap < cfg.radius_m) & mask[:, None] & mask[:, :, None]
        near = near & ~torch.eye(n, dtype=torch.bool, device=obs.device)
        gap, idx = gap.masked_fill(~near, 1e6).topk(min(cfg.k_max, n), dim=-1, largest=False)
        adj = gap < cfg.radius_m
        rel_p = rel_p.gather(2, idx[..., None].expand(-1, -1, -1, 2))
        rel_v = gather_nodes(v, idx) - v[:, :, None]
        rp, rv = rotate(rel_p, c1, s1), rotate(rel_v, c1, s1)
        closing = -(rel_p * rel_v).sum(-1) / gap.clamp(min=0.1)
        is_vehicle = gather_nodes(cls[..., None], idx)[..., 0].to(obs.dtype)
        edge = torch.stack(
            [
                rp[..., 0] / cfg.radius_m,
                rp[..., 1] / cfg.radius_m,
                rv[..., 0],
                rv[..., 1],
                1.0 / (gap + 0.5),
                closing,
                is_vehicle,
            ],
            dim=-1,
        )
        edge = edge * adj[..., None]
        for gat in self.gats:
            h = gat(h, idx, edge, adj)

        residual = self.dec(torch.cat([own, h], dim=-1)).view(b, n, cfg.pred_steps, 2)
        residual = residual * (cls == PERSON)[..., None, None]
        steps = torch.arange(1, cfg.pred_steps + 1, device=obs.device, dtype=obs.dtype)
        k = min(VEHICLE_FIT_STEPS, t - 1)
        v_vehicle = (last - obs[:, :, -1 - k]) / (k * cfg.dt_s)
        base_v = torch.where((cls == PERSON)[..., None], v, v_vehicle)
        cv = last[:, :, None] + base_v[:, :, None] * (steps * cfg.dt_s)[:, None]
        return cv + rotate(residual, cos[..., None], sin[..., None])


def save_model(model: GatGru, path: Any, extra: dict[str, Any] | None = None) -> None:
    torch.save(
        {"config": model.cfg.to_dict(), "state": model.state_dict(), "extra": extra or {}}, path
    )


def load_model(path: Any) -> GatGru:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = GatGru(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state"])
    return model.eval()
