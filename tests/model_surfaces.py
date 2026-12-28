"""Surfaces with known saddles, for the tests and the benchmark of saddle searches.

Wolfe and Quapp's quartic in the plane, with two minima that its saddles join through an
intermediate or not, and the London-Eyring-Polanyi-Sato (LEPS) surface of three atoms
A, B, C, on a line or in space.  Energies in eV, lengths in A; a surface of the plane has
a harmonic third coordinate, as :mod:`muller_brown` does.

:func:`stationary_points` finds saddles without any of the searches under test: roots of
the analytic gradient from a grid of starts, told apart by their Hessian.
"""

from __future__ import annotations

import numpy as np

#: turns the unit of the quartic into eV, so that forces are those of a structure
QUARTIC_EV = 0.2


def wolfe_quapp(x):
    X, Y, Z = x
    e = X**4 + Y**4 - 2 * X**2 - 4 * Y**2 + X * Y + 0.3 * X + 0.1 * Y
    gx = 4 * X**3 - 4 * X + Y + 0.3
    gy = 4 * Y**3 - 8 * Y + X + 0.1
    return QUARTIC_EV * e + 0.5 * Z * Z, -np.array([QUARTIC_EV * gx, QUARTIC_EV * gy, Z])


#: Morse depths (eV) of AB, BC and AC, their common length (A) and exponent (1/A), and
#: Sato's parameters
DEPTH = np.array([4.746, 4.746, 3.445])
LENGTH, EXPONENT = 0.742, 1.942
SATO = np.array([0.05, 0.30, 0.05])


def leps(r, changed=0.0):
    """Energy and its derivatives by the distances ``(AB, BC, AC)``; ``changed`` makes
    another surface of it: bonds weaker by a tenth of it and longer by 0.05 A times it,
    Sato's parameters larger by 0.05 times it."""
    depth = DEPTH * (1.0 - 0.1 * changed)
    e = np.exp(-EXPONENT * (np.asarray(r, float) - LENGTH - 0.05 * changed))
    scale = 1.0 / (1.0 + SATO + 0.05 * changed)
    coulomb = 0.5 * depth * (1.5 * e**2 - e) * scale
    d_coulomb = 0.5 * depth * EXPONENT * (e - 3.0 * e**2) * scale
    exchange = 0.25 * depth * (e**2 - 6.0 * e) * scale
    d_exchange = 0.25 * depth * EXPONENT * (6.0 * e - 2.0 * e**2) * scale
    a, b, c = exchange
    root = np.sqrt(a * a + b * b + c * c - a * b - b * c - a * c)
    d_root = np.array([2 * a - b - c, 2 * b - a - c, 2 * c - a - b]) * d_exchange / (2 * root)
    return float(coulomb.sum() - root), d_coulomb - d_root


def leps_line(x, changed=0.0):
    """On a line: ``x`` = (AB, BC, a harmonic coordinate)."""
    e, g = leps([x[0], x[1], x[0] + x[1]], changed)
    return e + 0.5 * x[2]**2, -np.array([g[0] + g[2], g[1] + g[2], x[2]])


def leps_space(x, changed=0.0):
    """Of three atoms in space, nine coordinates."""
    p = np.asarray(x, float).reshape(3, 3)
    pairs = ((0, 1), (1, 2), (0, 2))
    v = np.array([p[j] - p[i] for i, j in pairs])
    r = np.linalg.norm(v, axis=1)
    e, g = leps(r, changed)
    forces = np.zeros((3, 3))
    for (i, j), slope, along in zip(pairs, g, v / r[:, None]):
        forces[i] += slope * along
        forces[j] -= slope * along
    return e, forces.ravel()


def stationary_points(surface, starts, *, tolerance=1e-10):
    """``[(x, energy, number of negative curvatures)]`` of what the gradient's roots
    from ``starts`` are, each once.  The Hessian is differenced from the forces."""
    from scipy.optimize import root
    found = []
    for start in starts:
        got = root(lambda x: -surface(x)[1], start, tol=1e-13)
        if np.abs(surface(got.x)[1]).max() > tolerance:
            continue
        if any(np.abs(got.x - x).max() < 1e-5 for x, _, _ in found):
            continue
        h = np.array([(surface(got.x - 1e-5 * e)[1] - surface(got.x + 1e-5 * e)[1]) / 2e-5
                      for e in np.eye(got.x.size)])
        found.append((got.x, surface(got.x)[0],
                      int((np.linalg.eigvalsh(0.5 * (h + h.T)) < -1e-6).sum())))
    return found
