"""Offline dashboard checks. Run with python -m pytest test_dashboard.py."""
import pytest
from dashboard import run, parameters, paper, threadpool_limits, CFG

def test_reference():
    assert len(paper["rows"])==14
    assert ["Enhanced","BERTweet",95.2,94.9,98.8,91.2] in paper["rows"]
    assert "NO" in CFG["countries"]

@pytest.mark.parametrize("model",parameters)
def test_offline(model):
    with threadpool_limits(1):
        r=run(dict(model=model,size="smoke",view="Paired",seed=42,threshold=.5,features=5000,param=parameters[model][2]))
    assert len(r["rows"])==2 and r["records"]==200
    for detail in r["details"].values():
        assert len(detail["folds"])==10
        assert sum(detail["ensemble"][key] for key in ("tp","tn","fp","fn"))==40
