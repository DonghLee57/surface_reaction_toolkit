"""One table per question asked of an element."""

import pytest

from srxnkit.graphs.elements import (
    STANDARD_VALENCE,
    TYPICAL_VALENCE,
    van_der_waals_radius,
)


def test_valences_and_radii():
    assert STANDARD_VALENCE["N"] == 3 and STANDARD_VALENCE["O"] == 2     # closed shells
    assert "Al" not in STANDARD_VALENCE and "Si" in TYPICAL_VALENCE      # on a surface
    assert van_der_waals_radius("C") == pytest.approx(1.70)
    with pytest.raises(ValueError):
        van_der_waals_radius("Hf")
