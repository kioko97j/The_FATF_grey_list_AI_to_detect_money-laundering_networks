"""Which earlier transactions drove an alert? GNNExplainer on the alert's own causal subgraph."""
import numpy as np, torch
from torch_geometric.explain import Explainer, GNNExplainer


class Wrapped(torch.nn.Module):
    """`target` is a reserved argument name in PyG's Explainer, so it is fixed here instead of passed."""
    def __init__(self, model, target): super().__init__(); self.m, self.t = model, target
    def forward(self, x, edge_index, edge_attr, ends):
        return self.m.core(x, edge_index, edge_attr, self.t, ends)[0].view(1, 1)


def explain_alert(model, G, e, epochs=80, seed=0):
    """Returns (edge ids of earlier transactions, importance in [0,1]), most important first."""
    b = G.batch([e]); x, ea = model.inputs(b)
    if b["edge_index"].size(1) < 2: return np.zeros(0, int), np.zeros(0)
    torch.manual_seed(seed)
    ex = Explainer(Wrapped(model, b["target"]), algorithm=GNNExplainer(epochs=epochs, lr=0.05), explanation_type="model", edge_mask_type="object",
                   model_config=dict(mode="binary_classification", task_level="graph", return_type="raw"))
    m = ex(x, b["edge_index"], edge_attr=ea, ends=b["ends"]).edge_mask.detach().numpy()
    keep = b["edge_id"] != e; ids, w = b["edge_id"][keep], m[keep]; o = np.argsort(-w, kind="stable")
    return ids[o], w[o]


@torch.no_grad()
def score_without(model, G, e, drop=None, only=None):
    """Alert probability after deleting some context transactions, or keeping only some (for fidelity)."""
    b = G.batch([e]); x, ea = model.inputs(b); ids = b["edge_id"]
    k = ids == e
    k = k | (~np.isin(ids, drop) if drop is not None else np.isin(ids, only) if only is not None else True)
    k = torch.from_numpy(np.asarray(k)); tgt = torch.tensor([int(np.where(ids[k.numpy()] == e)[0][0])])
    return float(torch.sigmoid(model.core(x, b["edge_index"][:, k], ea[k], tgt, b["ends"])[0])[0])
