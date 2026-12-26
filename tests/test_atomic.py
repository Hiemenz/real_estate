import pandas as pd
import pytest

import atomic


def test_failed_write_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "a.parquet"
    atomic.write_parquet(pd.DataFrame({"a": [1]}), path)

    def crash(self, target, **kwargs):
        open(target, "w").write("half")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", crash)
    with pytest.raises(OSError):
        atomic.write_parquet(pd.DataFrame({"a": [2]}), path)
    monkeypatch.undo()
    assert pd.read_parquet(path)["a"].tolist() == [1]
