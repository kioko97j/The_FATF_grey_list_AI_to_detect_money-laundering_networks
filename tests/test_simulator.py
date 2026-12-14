import pandas as pd, yaml
from kenyaamlsim.sim import simulate
from kenyaamlsim.laundering import PATTERNS


def test_structure(data):
    df, nodes = data
    assert df.t.is_monotonic_increasing and (df.amount > 0).all() and (df.src != df.dst).all()
    assert set(df[df.is_laundering == 1].pattern) == set(PATTERNS)
    assert (df[df.is_laundering == 0].group == "").all()


def test_no_activity_before_account_opens(data):
    df, nodes = data
    for c in ("src", "dst"): assert (df.t / 86400 + 1 >= nodes.created.to_numpy()[df[c]]).all()


def test_wallet_limit(data):
    df, nodes = data; w = (nodes.kind == "wallet").to_numpy()
    assert df.amount[w[df.src] | w[df.dst]].max() <= 250_000


def test_reproducible():
    c = yaml.safe_load(open("configs/tiny.yaml")); pd.testing.assert_frame_equal(simulate(c)[0], simulate(c)[0])


def test_no_absurd_amounts(data):
    """Regression: lender paybills (unlimited float) were once swept to the bank as KES 950 trillion."""
    df, _ = data; assert df.amount.max() < 1e8


def test_no_giveaway_patterns():
    """No simple description of a single transaction may identify launderers. Version 1 of the simulator failed this:
    only launderers deposited cash into personal accounts, and only forwarded proceeds carried cents."""
    from kenyaamlsim.audit import tells
    c = yaml.safe_load(open("configs/tiny.yaml")); c.update(customers=2000, businesses=130, illicit_ratio=0.01)
    assert tells(*simulate(c)) == []
