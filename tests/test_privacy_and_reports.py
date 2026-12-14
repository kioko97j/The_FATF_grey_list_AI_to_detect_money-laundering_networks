import numpy as np
from src.federated.privacy import mask_update, unmask_sum, epsilon, clip
from src.explain.cases import evidence_pack, build_cases
from src.explain.str_writer import draft_str, grounding_check
from src.graph.sampler import TxGraph


def test_masks_cancel_and_hide():
    r = np.random.default_rng(0); U = [r.normal(0, 1, 500) for _ in range(6)]; M = [mask_update(u, i, 6, 7) for i, u in enumerate(U)]
    np.testing.assert_allclose(unmask_sum(M), np.sum(U, 0), atol=1e-4)
    assert abs(np.corrcoef(M[0].astype(float), U[0])[0, 1]) < 0.2


def test_dp_accounting():
    assert epsilon(1.0, 10) > epsilon(2.0, 10) and epsilon(1.0, 20) > epsilon(1.0, 10) and np.linalg.norm(clip(np.ones(100), 2.0)) <= 2.0001


def test_client_cannot_see_foreign_customer_details(data):
    df, nodes = data; m = (df.src_inst == "BANK_A") | (df.dst_inst == "BANK_A"); d = df[m].reset_index(drop=True); far = nodes.institution != "BANK_A"
    n2 = nodes.copy(); n2.loc[far, "created"] -= 500; n2.loc[far, "kyc_tier"] = 3
    a, b = (TxGraph(d, n, hide_institutions_except="BANK_A") for n in (nodes, n2))
    np.testing.assert_array_equal(a.X_raw, b.X_raw); np.testing.assert_array_equal(a.X_graph, b.X_graph); np.testing.assert_array_equal(a.kyc, b.kyc)


def test_every_template_draft_is_grounded(data):
    df, nodes = data
    for g, x in df[df.is_laundering == 1].groupby("group"):
        ev = evidence_pack("CASE-0001", df, nodes, list(x.index), list(x.index), 0.9); txt, who, s, _ = draft_str(ev); assert who == "template" and s == 1.0 and "NOT FILED" in txt


def test_grounding_check_catches_invention(data):
    df, nodes = data; x = df[df.is_laundering == 1].index[:5]; ev = evidence_pack("CASE-0001", df, nodes, list(x), list(x), 0.9); t = draft_str(ev)[0]
    for lie in ("KES 7,654,321.00", "MNO_9:W999999", "2031-05-05", "BANK_Z"): assert grounding_check(t + " " + lie, ev)[1]


def test_cases_never_link_through_agents(data):
    df, nodes = data; i = df[(df.ttype == "CASH_OUT")].drop_duplicates("src").index[:50]; assert all(len(c) == 1 for c in build_cases(df, nodes, i))
