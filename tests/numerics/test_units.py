"""Unit conversions and constants."""

import math

import pytest

from srxnkit.numerics import units
from srxnkit.numerics.units import (
    BAR_TO_EV_PER_A3,
    EV_PER_A3_TO_BAR,
    EV_PER_A3_TO_GPA,
    KB_EV_PER_K,
    THZ_EV,
    kT,
    pv_energy_eV,
)


def test_constants_and_conversions():
    assert KB_EV_PER_K == pytest.approx(8.617333262e-5, rel=1e-12)          # CODATA 2018
    assert kT(1000.0) == pytest.approx(0.08617333262, rel=1e-10)
    assert THZ_EV == pytest.approx(4.135667696e-3, rel=1e-9)                 # h nu
    assert EV_PER_A3_TO_BAR * BAR_TO_EV_PER_A3 == pytest.approx(1.0, rel=1e-15)
    assert EV_PER_A3_TO_BAR / EV_PER_A3_TO_GPA == pytest.approx(1e4, rel=1e-12)
    assert pv_energy_eV(1.0, 18.0) == pytest.approx(18.0 / EV_PER_A3_TO_BAR)


def test_the_thermal_wavelength_of_aluminum_at_900_K():
    """h / sqrt(2 pi m kB T) by hand, in SI units: 1.12e-11 m."""
    mass = 26.98 * 1.66054e-27
    by_hand = 6.62607e-34 / math.sqrt(2 * math.pi * mass * 1.380649e-23 * 900)
    assert units.thermal_wavelength(26.98, 900.0) == pytest.approx(by_hand * 1e10, rel=1e-5)
    assert units.beta(900.0) * units.kT(900.0) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="positive"):
        units.thermal_wavelength(26.98, 0.0)
