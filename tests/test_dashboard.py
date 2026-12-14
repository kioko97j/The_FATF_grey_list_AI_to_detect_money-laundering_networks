import sys
from pathlib import Path
import pandas as pd, pytest

ROOT = Path(__file__).parents[1]


@pytest.mark.skipif(not (ROOT / "results/tiny/cases.parquet").exists(), reason="run the tiny pipeline first")
def test_dashboard_requires_a_reason(monkeypatch):
    from streamlit.testing.v1 import AppTest
    log = ROOT / "results/tiny/decisions.csv"; log.unlink(missing_ok=True); monkeypatch.setattr(sys, "argv", ["app.py", "--data", "tiny"])
    at = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=60).run()
    assert not at.exception and at.title[0].value == "Mule network cases" and all(b.disabled for b in at.button) and not log.exists()
    cid = at.selectbox[1].value; at.text_input[0].set_value("weekly wages, payroll seen").run(); assert not any(b.disabled for b in at.button)
    at.button[1].click().run(); assert not at.exception
    d = pd.read_csv(log); assert d.case_id[0] == cid and d.decision[0] == "dismissed"; log.unlink()
