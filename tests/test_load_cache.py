import os

import pipeline


def test_history_is_parsed_once_until_the_file_changes(tmp_path, monkeypatch):
    path = tmp_path / "z.csv"
    path.write_text("postal_code,month_date_yyyymm\n501,202611\n")
    monkeypatch.setitem(pipeline.SOURCES, "zip_history", {"path": path})
    first = pipeline._load_zip_history()
    assert pipeline._load_zip_history() is first
    os.utime(path, ns=(1, 1))
    assert pipeline._load_zip_history() is not first
