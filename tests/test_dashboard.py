import dashboard


def test_problem_banner_escapes_and_hides_when_clean():
    assert dashboard.problem_banner([]) == ""
    out = dashboard.problem_banner(["<b>old</b> data"])
    assert "&lt;b&gt;old" in out and "<b>" not in out


def test_page_builds_from_the_committed_data(tmp_path):
    from pathlib import Path

    out = tmp_path / "d.html"
    dashboard.build_dashboard(Path("data"), out, problems=["something is old"])
    page = out.read_text()
    assert "something is old" in page and "Top 25 hottest ZIPs" in page
