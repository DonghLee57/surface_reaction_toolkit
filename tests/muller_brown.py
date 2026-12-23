"""The Muller-Brown surface, shared by the tests of saddles and paths.

Muller and Brown, Theor. Chim. Acta 53, 75 (1979): two minima joined through
an intermediate one; the saddle between the deepest minimum and the
intermediate lies at (-0.822, 0.624).  It is embedded in three coordinates
with a harmonic third one, so every method also has a stiff direction it must
not mistake for the reaction, and scaled by 1/100 so its forces are of the
size a real structure has in eV/A.
"""

import numpy as np

A = np.array([-200.0, -100.0, -170.0, 15.0])
a = np.array([-1.0, -1.0, -6.5, 0.7])
b = np.array([0.0, 0.0, 11.0, 0.6])
c = np.array([-10.0, -10.0, -6.5, 0.7])
X0 = np.array([1.0, 0.0, -0.5, -1.0])
Y0 = np.array([0.0, 0.5, 1.5, 1.0])
SCALE = 0.01
SADDLE = np.array([-0.82200, 0.62431, 0.0])
SADDLE_ENERGY = -40.66484 * SCALE
MINIMUM_A = np.array([-0.55822, 1.44173, 0.0])
INTERMEDIATE = np.array([-0.05001, 0.46669, 0.0])


def muller_brown(x):
    X, Y, Z = x
    terms = A * np.exp(a * (X - X0) ** 2 + b * (X - X0) * (Y - Y0) + c * (Y - Y0) ** 2)
    gx = SCALE * np.sum(terms * (2 * a * (X - X0) + b * (Y - Y0)))
    gy = SCALE * np.sum(terms * (b * (X - X0) + 2 * c * (Y - Y0)))
    return SCALE * terms.sum() + 0.5 * Z * Z, -np.array([gx, gy, Z])
