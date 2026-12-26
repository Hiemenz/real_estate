import pytest
import requests

import fetching


class Reply:
    def __init__(self, status):
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code), response=self)


@pytest.mark.parametrize("statuses, calls, ok", [([503, 200], 2, True), ([403, 200], 1, False),
                                                 ([500, 500, 500], 3, False)])
def test_retry(statuses, calls, ok):
    seen = []

    def method(url):
        seen.append(url)
        return Reply(statuses[len(seen) - 1])

    if ok:
        assert fetching.get_with_retry(method, "u", wait=0).status_code == 200
    else:
        with pytest.raises(requests.HTTPError):
            fetching.get_with_retry(method, "u", wait=0)
    assert len(seen) == calls
