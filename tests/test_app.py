"""Smoke test: the dashboard runs end to end on the pipeline outputs and its
default view reproduces the report's headline numbers."""
import pytest

from src.common import PROCESSED

APP = str(PROCESSED.parents[1] / "app" / "dashboard.py")
needed = ["fx.parquet", "direction_preds.parquet", "vol_forecasts.parquet", "var_es.parquet", "chosen_var_model.txt"]


@pytest.mark.skipif(not all((PROCESSED / f).exists() for f in needed), reason="run the pipeline first (make all)")
def test_dashboard_runs_and_matches_report():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    m = {x.label: x.value for x in at.metric}
    assert m["Direction: combos with an edge"].startswith("0 /")
    assert m["Kupiec p"].startswith("0.117")
    assert m["Static limit"] == "$9.0M"
    at.sidebar.radio[0].set_value("Русский").run()
    assert not at.exception
