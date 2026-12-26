"""Freezing- and growing-string paths between two minima.

A band that starts as a straight line between the endpoints relaxes from
wherever that line lies -- and when the line runs over a ridge, or puts two
atoms on top of each other, the band starts far from the path it should find.
A string instead grows from both ends toward the middle: each new node is put
a fixed fraction of the remaining gap beyond the last one and relaxed only
*perpendicular* to the direction of growth, so the string bends into the
valley as it is built and the next node starts from where the valley went
(Peters, Heyden, Bell and Chakraborty, J. Chem. Phys. 120, 7877 (2004)).

``"freezing"``  each node is relaxed for a few steps as it is added and then
                left alone (Behn, Zimmerman, Bell and Head-Gordon, J. Chem.
                Phys. 135, 224108 (2011)): cheapest, and a rough path.
``"growing"``   after the two halves meet, every interior node is relaxed
                perpendicular to the local tangent and the string
                re-spaced to equal arc length, sweep after sweep, until the
                perpendicular forces are below ``fmax``.

Either is a start, not a saddle: the result has the form of a band
(:class:`srxnkit.saddles.results.NEBResult`, no springs, no climbing
image), so it goes straight into :func:`.neb.nudged_elastic_band` as
``images`` and through the same profile and checks.

A string joins the endpoints it is given; it cannot repair them.  On a
182-atom CpZr precursor on hydroxylated SiO2 both strings ended
unconverged with highest
nodes of 16 and 14 eV: the product had been built by hand and did not map
atom for atom onto the reactant, so no path between them is chemical.  Check
that the endpoints are relaxed minima of one step before growing a string.

Both act on the objective's flat coordinates and count force calls like
every other search.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import unit_vector
from ..saddles.objective import as_counted, max_atom_norm
from ..saddles.optimize import Fire
from ..saddles.results import NEBResult
from .neb import tangent

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import ArrayLike

__all__ = ["StringSettings", "string_path"]


@dataclass(frozen=True)
class StringSettings:
    """``n_images`` counts the interior nodes, as ``NEBSettings`` does.

    ``node_steps`` perpendicular steps for each node as it is grown, stopping
    early below ``node_fmax``; ``sweeps`` refinement sweeps of the growing
    string after the halves meet, each ``sweep_steps`` steps, stopping when
    every interior node is below ``fmax``.
    """

    method: str = "growing"
    n_images: int = 7
    node_steps: int = 20
    node_fmax: float = 0.05
    sweeps: int = 30
    sweep_steps: int = 5
    fmax: float = 0.05
    max_step: float = 0.1

    def __post_init__(self) -> None:
        if self.method not in ("freezing", "growing"):
            raise ValueError("method must be 'freezing' or 'growing'")
        if self.n_images < 1:
            raise ValueError("a string needs at least one interior node")
        if self.node_steps < 0 or self.sweeps < 0 or self.sweep_steps < 1:
            raise ValueError("step counts must be non-negative (sweep_steps >= 1)")
        if self.max_step <= 0.0:
            raise ValueError("max_step must be positive")


def _direction(gap) -> np.ndarray:
    return unit_vector(gap, "two string nodes coincide (the endpoints are one "
                            "structure, or the string folded back): a tangent")


def _perpendicular(forces, direction) -> np.ndarray:
    return forces - float(forces @ direction) * direction


def _relax_node(obj, x, direction, steps, fmax, max_step, history, phase):
    """FIRE on the force perpendicular to ``direction``."""
    energy, forces = obj(x)
    fire = Fire(max_step=max_step)
    for _ in range(int(steps)):
        perp = _perpendicular(forces, direction)
        if max_atom_norm(perp) <= fmax:
            break
        x = fire.step(x, perp)
        energy, forces = obj(x)
    perp = _perpendicular(forces, direction)
    history.append(dict(phase=phase, fmax=float(max_atom_norm(perp)),
                        energy_eV=float(energy)))
    return x, energy, forces, float(max_atom_norm(perp))


def _respace(path):
    """Interior nodes moved to equal arc length along the polyline."""
    steps = [np.linalg.norm(b - a) for a, b in itertools.pairwise(path)]
    s = np.concatenate([[0.0], np.cumsum(steps)])
    targets = np.linspace(0.0, s[-1], len(path))
    out = [path[0].copy()]
    for t in targets[1:-1]:
        i = int(np.clip(np.searchsorted(s, t, side="right") - 1, 0, len(path) - 2))
        length = s[i + 1] - s[i]
        u = 0.0 if length <= 0.0 else (t - s[i]) / length
        out.append(path[i] + u * (path[i + 1] - path[i]))
    out.append(path[-1].copy())
    return out


def string_path(objective: Callable, x_initial: ArrayLike, x_final: ArrayLike,
                settings: StringSettings = StringSettings(), *,
                rigid: str = "none") -> NEBResult:
    """Grow a string from ``x_initial`` and ``x_final`` toward each other.

    Returns a band (:class:`.results.NEBResult` with ``spring_eV_A2 = 0`` and
    no climbing image).  ``converged`` means every node reached its
    perpendicular threshold: ``node_fmax`` as grown for the freezing string,
    ``fmax`` after refinement for the growing one.
    """
    obj = as_counted(objective, rigid)
    start_calls = obj.calls
    a = np.asarray(x_initial, float).ravel().copy()
    b = np.asarray(x_final, float).ravel().copy()
    if a.shape != b.shape:
        raise ValueError("the endpoints have different numbers of coordinates")
    ea, fa = obj(a)
    eb, fb = obj(b)
    left = [(a, ea, fa)]
    right = [(b, eb, fb)]
    history = []
    reached = True
    n = settings.n_images
    while len(left) + len(right) - 2 < n:
        remaining = n - (len(left) + len(right) - 2)
        gap = right[-1][0] - left[-1][0]
        direction = _direction(gap)
        if remaining >= 2:
            fraction = 1.0 / (remaining + 1)
            for side, origin, sign in ((left, left[-1][0], 1.0),
                                       (right, right[-1][0], -1.0)):
                guess = origin + sign * fraction * gap
                x, e, f, worst = _relax_node(obj, guess, direction, settings.node_steps,
                                             settings.node_fmax, settings.max_step,
                                             history, "grow")
                reached &= worst <= settings.node_fmax
                side.append((x, e, f))
        else:
            guess = left[-1][0] + 0.5 * gap
            x, e, f, worst = _relax_node(obj, guess, direction, settings.node_steps,
                                         settings.node_fmax, settings.max_step,
                                         history, "grow")
            reached &= worst <= settings.node_fmax
            left.append((x, e, f))

    nodes = left + right[::-1]
    path = [x for x, _, _ in nodes]
    energies = np.array([e for _, e, _ in nodes])
    forces = [f for _, _, f in nodes]
    steps = 0
    converged = reached

    if settings.method == "growing":
        converged = False
        fire = Fire(max_step=settings.max_step)
        width = path[0].size
        for sweep in range(settings.sweeps):
            tangents = [tangent(path[i - 1], path[i], path[i + 1],
                                energies[i - 1], energies[i], energies[i + 1])
                        for i in range(1, len(path) - 1)]
            perps = [_perpendicular(forces[i], tangents[i - 1])
                     for i in range(1, len(path) - 1)]
            worst = max(max_atom_norm(p) for p in perps)
            history.append(dict(phase="refine", sweep=sweep, fmax=float(worst),
                                max_energy_eV=float(energies[1:-1].max())))
            if worst <= settings.fmax:
                converged = True
                break
            fire.reset()
            for _ in range(settings.sweep_steps):
                inner = np.concatenate(path[1:-1])
                moved = fire.step(inner, np.concatenate(perps))
                for k in range(len(path) - 2):
                    path[k + 1] = moved[k * width:(k + 1) * width]
                    energies[k + 1], forces[k + 1] = obj(path[k + 1])
                tangents = [tangent(path[i - 1], path[i], path[i + 1],
                                    energies[i - 1], energies[i], energies[i + 1])
                            for i in range(1, len(path) - 1)]
                perps = [_perpendicular(forces[i], tangents[i - 1])
                         for i in range(1, len(path) - 1)]
                steps += 1
            path = _respace(path)
            for k in range(1, len(path) - 1):
                energies[k], forces[k] = obj(path[k])

    full_tangents = [_direction(path[1] - path[0])] + [
        tangent(path[i - 1], path[i], path[i + 1],
                energies[i - 1], energies[i], energies[i + 1])
        for i in range(1, len(path) - 1)] + [_direction(path[-1] - path[-2])]
    return NEBResult(images=path, energies_eV=np.asarray(energies, float),
                     forces=forces, tangents=full_tangents, climbing_index=None,
                     converged=bool(converged), steps=steps,
                     force_calls=obj.calls - start_calls, spring_eV_A2=0.0,
                     history=history)
