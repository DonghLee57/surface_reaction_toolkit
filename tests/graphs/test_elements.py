"""One table per question asked of an element."""

import pytest

from srxnkit.graphs.elements import (
    ELECTRONEGATIVITY,
    METAL_ELECTRONEGATIVITY,
    NONMETALS,
    STANDARD_VALENCE,
    TYPICAL_VALENCE,
    electronegativity,
    is_metal,
    van_der_waals_radius,
)


def test_a_metal_is_whatever_is_not_a_ligand_element():
    assert not any(is_metal(e) for e in ("H", "C", "N", "O", "Cl"))
    assert all(is_metal(e) for e in ("Cu", "Pt", "Al", "Ga"))
    assert NONMETALS == frozenset(ELECTRONEGATIVITY)


def test_a_metal_takes_the_one_metal_electronegativity():
    assert electronegativity("O") == ELECTRONEGATIVITY["O"]
    assert electronegativity("Hf") == METAL_ELECTRONEGATIVITY
    assert electronegativity("C") > electronegativity("H") > METAL_ELECTRONEGATIVITY


def test_closed_shell_and_surface_valences_answer_different_questions():
    assert STANDARD_VALENCE["N"] == 3 and STANDARD_VALENCE["O"] == 2
    assert "Al" not in STANDARD_VALENCE and "Si" in TYPICAL_VALENCE


def test_an_element_without_a_van_der_waals_radius_is_refused():
    assert van_der_waals_radius("C") == pytest.approx(1.70)
    with pytest.raises(ValueError):
        van_der_waals_radius("Hf")
