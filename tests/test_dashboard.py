import dashboard


def test_problem_banner_escapes_and_hides_when_clean():
    assert dashboard.problem_banner([]) == ""
    out = dashboard.problem_banner(["<b>old</b> data"])
    assert "&lt;b&gt;old" in out and "<b>" not in out
