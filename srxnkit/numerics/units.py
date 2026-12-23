"""Units and constants.

ASE's units throughout unless a name says otherwise:

    length A | energy eV | temperature K | pressure bar | time ps | mass amu

Constants: CODATA 2018.
"""

from __future__ import annotations

import math

__all__ = [
    "AMU_KG",
    "A_TO_M",
    "BAR_TO_EV_PER_A3",
    "EV_PER_A3_TO_BAR",
    "EV_PER_A3_TO_GPA",
    "EV_TO_J",
    "HBAR_J_S",
    "H_J_S",
    "KB_EV_PER_K",
    "KB_J_PER_K",
    "MEV",
    "NA",
    "THZ_EV",
    "beta",
    "kT",
    "mode_energy_eV",
    "pv_energy_eV",
    "thermal_wavelength",
]

# --------------------------------------------------------------------------
# constants (CODATA 2018)
# --------------------------------------------------------------------------
KB_EV_PER_K = 8.617333262e-5          #: Boltzmann constant [eV/K]
KB_J_PER_K = 1.380649e-23             #: Boltzmann constant [J/K]
H_J_S = 6.62607015e-34                #: Planck constant [J s]
HBAR_J_S = H_J_S / (2.0 * math.pi)    #: reduced Planck constant [J s]
NA = 6.02214076e23                    #: Avogadro constant [1/mol]
EV_TO_J = 1.602176634e-19             #: 1 eV in J
A_TO_M = 1.0e-10                      #: 1 Angstrom in m
AMU_KG = 1.0e-3 / NA                  #: 1 atomic mass unit in kg
THZ_EV = H_J_S * 1.0e12 / EV_TO_J     #: 1 THz in eV, = h nu at nu = 1 THz

EV_PER_A3_TO_BAR = 1.602176634e6      #: 1 eV/A^3 in bar
EV_PER_A3_TO_GPA = 160.2176634        #: 1 eV/A^3 in GPa
BAR_TO_EV_PER_A3 = 1.0 / EV_PER_A3_TO_BAR
MEV = 1.0e-3                          #: 1 meV in eV


# --------------------------------------------------------------------------
# thermal quantities
# --------------------------------------------------------------------------
def kT(temperature_K: float) -> float:
    """Thermal energy ``kB*T`` in eV."""
    return KB_EV_PER_K * temperature_K


def beta(temperature_K: float) -> float:
    """``1/(kB*T)`` in 1/eV."""
    return 1.0 / kT(temperature_K)


def thermal_wavelength(mass_amu: float, temperature_K: float) -> float:
    """de Broglie thermal wavelength ``Lambda = h / sqrt(2 pi m kB T)`` in A.

    Sets the absolute zero of the classical free energy -- this is where
    Planck's constant enters a purely classical calculation.  Classical
    statistical mechanics is valid while ``Lambda << rho^(-1/3)``; for aluminum
    at 900 K that is 0.056 A against a mean spacing of 2.65 A.
    """
    if mass_amu <= 0 or temperature_K <= 0:
        raise ValueError("mass and temperature must be positive")
    m_kg = mass_amu / NA * 1.0e-3
    lam_m = H_J_S / math.sqrt(2.0 * math.pi * m_kg * KB_J_PER_K * temperature_K)
    return lam_m / A_TO_M


def mode_energy_eV(eigenvalue_eV_per_amu_A2: float) -> float:
    """``hbar*omega`` in eV from a dynamical-matrix eigenvalue in eV/(amu A^2).

    A vibrational analysis diagonalises ``D = H / sqrt(m_i m_j)`` with the
    Hessian in eV/A^2 and masses in amu, so its eigenvalues are ``omega^2`` in
    those units and the mode energy is ``hbar sqrt(lambda)``.  This is the one
    place that conversion is written, for the same reason
    :func:`pv_energy_eV` exists: the alternative is a
    ``sqrt(1.60218e-19 / (1.66054e-27 * 1e-20))`` appearing in whichever module
    needs it, which is how two spellings of one factor come to differ in their
    last digit.  Agrees with ASE's own factor to 4e-9 relative.

    **A negative eigenvalue is refused.**  It is an imaginary mode -- the
    structure is a saddle, not a minimum -- and the caller has to represent it
    as such: a complex energy, which is what ASE's ``Vibrations`` returns and
    what a harmonic partition function consumes.  Handing back a negative *energy*
    instead is the convention that loses it, because every downstream filter
    that keeps ``e > 0`` then discards the one mode that mattered.
    """
    lam = float(eigenvalue_eV_per_amu_A2)
    if lam < 0.0:
        raise ValueError(
            f"eigenvalue {lam:g} eV/(amu A^2) is negative: an imaginary mode. "
            "Pass its magnitude and carry the imaginary part explicitly "
            "(complex(0, mode_energy_eV(-lam))); a negative energy is silently "
            "dropped by anything that filters on sign.")
    omega = math.sqrt(lam * EV_TO_J / (AMU_KG * A_TO_M ** 2))    # rad/s
    return HBAR_J_S * omega / EV_TO_J


def pv_energy_eV(press_bar: float, volume_A3: float) -> float:
    """``P V`` in eV, from a pressure in bar and a volume in cubic angstrom.

    A name for the one conversion that keeps turning up: ``G = F + PV``, the
    Clapeyron slope, the enthalpy of a barostatted run.  It exists so the raw
    factor lives in exactly one place -- three separate definitions of it had
    already drifted apart in their last digit.

    At 1 bar and 18 A^3/atom this is 1.1e-5 eV, which is why it is easy to
    forget; at 10 kbar it is 0.11 eV, which is why forgetting it matters.
    """
    return press_bar * volume_A3 * BAR_TO_EV_PER_A3
