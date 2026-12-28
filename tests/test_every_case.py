"""Cases run as one test: all of them run, and each that fails is named."""

import pytest
from every_case import every


def test_every_case_runs_and_each_failure_is_named(tmp_path):
    seen = []

    @every("a, b", [(1, 1), (1, 2), (2, 3)])
    @every("c", ["x", "y"])
    def check(where, a, b, c):
        seen.append((where, a, b, c))
        assert a == b, "not equal"

    with pytest.raises(AssertionError, match="2 of 3 cases failed") as error:
        check(where=tmp_path)
    assert len(seen) == 6 and {s[0] for s in seen} == {tmp_path}
    said = str(error.value)
    assert "[1, 2]" in said and "[2, 3]" in said and "[1, 1]" not in said
    assert "2 of 2 cases failed" in said and "[y]" in said
    with pytest.raises(ValueError, match="needs cases of 2"):
        every("a, b", [(1, 2, 3)])
