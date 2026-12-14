"""The most important tests in the project: nothing may depend on the future or on labels."""
import numpy as np, torch
from src.graph.features import graph_features, raw_features, ports, time_split
from src.graph.sampler import TxGraph
from src.models.gnn import PRESETS
from src.train.train_gnn import new_model


def cut(df, frac=0.6):
    t = df.t.iloc[int(frac * len(df))]; return df[df.t <= t].reset_index(drop=True)


def test_features_unchanged_when_future_deleted(data):
    df, nodes = data; p = cut(df)
    for f in (raw_features, graph_features): np.testing.assert_allclose(f(df, nodes).to_numpy()[:len(p)], f(p, nodes).to_numpy(), atol=1e-6)
    np.testing.assert_allclose(ports(df, nodes)[:len(p)], ports(p, nodes))


def test_features_ignore_labels(data):
    df, nodes = data; d2 = df.assign(is_laundering=0, pattern="", group=""); n2 = nodes.assign(role="normal")
    np.testing.assert_array_equal(graph_features(df, nodes), graph_features(d2, n2)); np.testing.assert_array_equal(raw_features(df, nodes), raw_features(d2, n2))


def test_subgraph_is_strictly_past(data):
    df, nodes = data; G = TxGraph(df, nodes); i = np.arange(len(df) - 200, len(df)); b = G.batch(i)
    other = np.ones(len(b["edge_id"]), bool); other[b["target"].numpy()] = False
    assert (b["dt"].numpy()[other] > 0).all() and (b["edge_id"][b["target"].numpy()] == i).all()


def test_model_score_unchanged_by_future_and_labels(data):
    df, nodes = data; p = cut(df); i = np.arange(len(p) - 100, len(p))
    G1, G2 = TxGraph(df, nodes), TxGraph(p.assign(is_laundering=0), nodes.assign(role="normal")); m = new_model(PRESETS["MuleGNN-hybrid"], G1, 0).eval()
    with torch.no_grad(): np.testing.assert_allclose(m(G1.batch(i))[0], m(G2.batch(i))[0], atol=1e-4)


def test_time_split_order(data):
    df, _ = data; tr, va, te = time_split(df.t)
    assert df.t[tr].max() < df.t[va].min() and df.t[va].max() < df.t[te].min() and (tr | va | te).all()


def test_fanout_feature_matches_brute_force(data):
    df, nodes = data; F = graph_features(df, nodes); u = np.rint(np.expm1(F.src_out_uniq24h * 2)).to_numpy()
    for e in np.random.default_rng(0).choice(len(df), 300, replace=False):
        r = df.iloc[e]; w = df[(df.src == r.src) & (df.t < r.t) & (df.t >= r.t - 86400)]
        if len(w) < 400: assert u[e] == w.dst.nunique()
