"""Edge-classification GNNs. One class; every idea is a switch, so each ablation removes exactly one thing.

  standard GNNs  : GIN / GAT / PNA, forward messages only
  Multi-GNN      : + reverse messages, ego IDs, port numbers, edge updates (Egressy et al., 2024)
  proposed (MuleGNN): + account/wallet/agent types, cross-institution encoding, time-gap encoding, joint mule-account head
  hybrid         : proposed + the engineered graph features on every edge
"""
from dataclasses import dataclass, replace, asdict
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GINEConv, GATv2Conv, PNAConv


@dataclass
class GNNConfig:
    conv: str = "gin"
    hidden: int = 48
    layers: int = 2
    dropout: float = 0.1
    reverse: bool = False
    ego: bool = False
    port: bool = False
    edge_update: bool = False
    node_types: bool = False
    cross_inst: bool = False
    temporal: bool = False
    multitask: bool = False
    engineered: bool = False


MULTI = dict(reverse=True, ego=True, port=True, edge_update=True)
OURS = dict(**MULTI, node_types=True, cross_inst=True, temporal=True, multitask=True)
PRESETS = {"GIN": GNNConfig(), "GAT": GNNConfig(conv="gat"), "PNA": GNNConfig(conv="pna"),
           "Multi-GNN": GNNConfig(**MULTI), "MuleGNN": GNNConfig(**OURS), "MuleGNN-hybrid": GNNConfig(**OURS, engineered=True)}
ABLATIONS = {f"- {k}": replace(PRESETS["MuleGNN"], **{k: False}) for k in
             ("reverse", "ego", "port", "edge_update", "node_types", "cross_inst", "temporal", "multitask")}


def mlp(i, h, o): return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


def make_conv(kind, h):
    if kind == "gin": return GINEConv(mlp(h, h, h), edge_dim=h)
    if kind == "gat": return GATv2Conv(h, h // 4, heads=4, edge_dim=h, add_self_loops=False)
    if kind == "pna": return PNAConv(h, h, ["mean", "min", "max", "std"], ["identity", "amplification", "attenuation"],
                                     deg=torch.tensor([0, 40, 20, 10, 8, 6, 5, 4, 3, 2, 2, 1]), edge_dim=h)
    raise ValueError(kind)


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__(); h = c.hidden
        self.fwd = make_conv(c.conv, h); self.rev = make_conv(c.conv, h) if c.reverse else None
        self.mix = nn.Linear(2 * h if c.reverse else h, h)
        self.norm = nn.LayerNorm(h)          # LayerNorm, not BatchNorm: batch statistics break under federated averaging
        self.upd = mlp(3 * h, h, h) if c.edge_update else None
        self.enorm = nn.LayerNorm(h) if c.edge_update else None

    def forward(self, x, ei, ea):
        m = self.fwd(x, ei, ea)
        if self.rev is not None: m = torch.cat([m, self.rev(x, ei.flip(0), ea)], -1)
        x = x + F.relu(self.norm(self.mix(m)))
        if self.upd is not None: ea = ea + self.enorm(self.upd(torch.cat([x[ei[0]], x[ei[1]], ea], -1)))
        return x, ea


class MuleGNN(nn.Module):
    TIME_SCALES = (0.1, 0.5, 2., 8., 24., 72., 168.)      # hours

    def __init__(self, cfg, n_raw, n_graph, n_kind=8):
        super().__init__(); self.cfg, h = cfg, cfg.hidden
        self.node_in = nn.Linear((n_kind if cfg.node_types else 1) + 2 * cfg.ego, h)
        self.edge_in = mlp(n_raw + 3 * cfg.port + 3 * cfg.cross_inst + (len(self.TIME_SCALES) + 1) * cfg.temporal +
                           n_graph * cfg.engineered, h, h)
        self.layers = nn.ModuleList(Layer(cfg) for _ in range(cfg.layers))
        self.head = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(h, 1))
        self.acct = mlp(h, h, 1) if cfg.multitask else None
        self.register_buffer("scales", torch.tensor(self.TIME_SCALES), persistent=False)

    def inputs(self, b):
        c = self.cfg
        x = [b["x"] if c.node_types else torch.ones(len(b["x"]), 1)] + ([b["ego"]] if c.ego else [])
        e = [b["e_raw"]] + ([b["e_port"]] if c.port else []) + ([b["e_cross"]] if c.cross_inst else [])
        if c.temporal: e += [torch.exp(-b["dt"][:, None] / self.scales), torch.log1p(b["dt"])[:, None] / 5]
        if c.engineered: e += [b["e_graph"]]
        return torch.cat(x, -1), torch.cat(e, -1)

    def core(self, x, ei, ea, target, ends):
        x, ea = self.node_in(x), self.edge_in(ea)
        for l in self.layers: x, ea = l(x, ei, ea)
        s, r = x[ends[:, 0]], x[ends[:, 1]]
        return self.head(torch.cat([s, r, ea[target]], -1)).squeeze(-1), (
            torch.cat([self.acct(s), self.acct(r)], -1) if self.acct is not None else None)

    def forward(self, b):
        x, e = self.inputs(b)
        return self.core(x, b["edge_index"], e, b["target"], b["ends"])


def save(model, thr, path, extra=None):
    torch.save(dict(cfg=asdict(model.cfg), state=model.state_dict(), thr=thr, dims=model.dims, extra=extra or {}), path)


def load(path):
    d = torch.load(path, weights_only=True); m = MuleGNN(GNNConfig(**d["cfg"]), *d["dims"]); m.dims = d["dims"]
    m.load_state_dict(d["state"]); m.eval(); return m, d["thr"]
