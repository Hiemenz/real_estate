"""An unavailable optional source must not stop the run; a required one must."""
import pytest
import requests

import pipeline


def _fail(*args, **kwargs):
    raise requests.HTTPError("403 Client Error: Forbidden")


def test_unavailable_optional_source_is_skipped(monkeypatch):
    monkeypatch.setattr(pipeline, "SOURCES", {"extra": {"optional": True}})
    monkeypatch.setattr(pipeline.fetching, "sync_source", _fail)

    [result] = pipeline.cmd_fetch()

    assert result.changed is False
    assert result.downloaded is False
    assert "403" in result.reason


def test_only_redfin_is_optional_in_config():
    assert [n for n, s in pipeline.SOURCES.items() if s["optional"]] == ["redfin_zip"]


def test_unavailable_required_source_raises(monkeypatch):
    monkeypatch.setattr(pipeline, "SOURCES", {"core": {}})
    monkeypatch.setattr(pipeline.fetching, "sync_source", _fail)

    with pytest.raises(requests.HTTPError):
        pipeline.cmd_fetch()
