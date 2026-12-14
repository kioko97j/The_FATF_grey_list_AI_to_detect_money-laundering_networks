import pytest
from src.graph.amlworld import convert
from src.graph.sampler import TxGraph
HEAD = "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering\n"
ROWS = "2022/09/01 00:20,010,8000EBD30,010,8000EBD30,3697.34,US Dollar,3697.34,US Dollar,Reinvestment,0\n2022/09/01 00:10,03208,8000F4580,001,8000F5340,0.01,US Dollar,0.01,US Dollar,Cheque,1\n"


def test_convert(tmp_path):
    f = tmp_path / "a.csv"; f.write_text(HEAD + ROWS); df, nodes = convert(f)
    assert len(nodes) == 3 and list(df.is_laundering) == [1, 0] and nodes.account_id[df.src[0]] == "BANK_03208:AC8000F4580"
    TxGraph(df, nodes).batch([0, 1])


def test_changed_header_fails(tmp_path):
    f = tmp_path / "a.csv"; f.write_text(HEAD.replace("From Bank", "Bank") + ROWS)
    with pytest.raises(ValueError, match="header"): convert(f)
