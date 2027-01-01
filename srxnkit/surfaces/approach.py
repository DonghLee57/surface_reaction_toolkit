"""Whether a species meets a barrier on its way to the surface.

:func:`approach_profile` computes the energy on the way from an adsorbed state to the same species
lifted off a relaxed slab.  A path that never rises above its higher end proves that there is no
barrier beyond the energy difference, whichever path it is.  One that does rise proves nothing:
another way in may be lower, and a search for a saddle has to say.

The species goes straight up.  When the slab lets go of the shape it had below the species is not
known, so more than one way is tried: evenly to the end, or sooner.  A slab still bent after the
species has left costs some meV that are no barrier.  The same holds for a molecule, which has
another shape when it is free; without that shape the far end is too high, and hides a barrier.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import minimum_image
from ..numerics.primitives import kabsch_align
from ..validation.verdicts import Severity, Verdict

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ase import Atoms
    from ase.calculators.calculator import Calculator

__all__ = ["ApproachProfile", "approach_profile"]

#: the parts of the way after which the slab and the species have their own shapes again
FREE_AT = (1.0, 0.6, 0.4, 0.25)


@dataclass(frozen=True)
class ApproachProfile:
    """Energies from the adsorbed state (first) to the lifted one (last), and what they prove."""

    lift_A: tuple
    energies_eV: tuple
    tolerance_eV: float
    adsorbed: Atoms
    lifted: Atoms
    highest: Atoms

    @property
    def adsorption_eV(self) -> float:
        """Adsorbed less lifted: negative for a bound state."""
        return self.energies_eV[0] - self.energies_eV[-1]

    @property
    def rise_eV(self) -> float:
        """How far the profile goes above the higher of its ends."""
        return max(self.energies_eV) - max(self.energies_eV[0], self.energies_eV[-1])

    @property
    def barrierless(self) -> bool:
        """Whether the profile proves that no barrier exceeds the energy difference."""
        return self.rise_eV <= self.tolerance_eV

    @property
    def verdict(self) -> Verdict:
        """A pass when barrierless; a warning when a saddle has to be searched."""
        return Verdict(
            "approach.barrierless", Severity.PASS if self.barrierless else Severity.WARN,
            "the straight way in does not rise above its ends" if self.barrierless
            else "the straight way in rises: search for a saddle", self.rise_eV,
            f"at most {self.tolerance_eV:g} eV",
            blind_to="" if self.barrierless else "a lower way in than the straight one")


def approach_profile(adsorbed: Atoms, adsorbate: Iterable[int], calculator: Calculator, *,
                     bare: Atoms | None = None, free: Atoms | None = None,
                     lift_A: float = 6.0, n_points: int = 13,
                     tolerance_eV: float = 1e-3) -> ApproachProfile:
    """The energies of ``adsorbed`` on its way off the surface along +z.

    ``adsorbate`` -- its atoms.  ``bare`` -- the relaxed slab, the other atoms in their order;
    on the way the slab goes to it by each of :data:`FREE_AT` until one shows no rise, and the
    way of the least rise is returned (default: the slab keeps its shape).
    ``free`` -- the species relaxed by itself, its atoms in the order of their numbers in
    ``adsorbed``: it goes to that shape as the slab does to ``bare``, without turning.
    ``lift_A`` has to be beyond the reach of the potential, and the cell high enough for it.
    """
    chosen = sorted(set(map(int, adsorbate)))
    rest = [i for i in range(len(adsorbed)) if i not in set(chosen)]
    if not chosen or n_points < 3:
        raise ValueError("an approach needs the atoms of an adsorbate and three points")
    end = adsorbed.copy()
    end.positions[chosen, 2] += lift_A
    if bare is not None:
        if list(bare.numbers) != list(adsorbed.numbers[rest]):
            raise ValueError("bare is not the slab of the adsorbed state")
        end.positions[rest] = bare.positions
    change = np.zeros((len(chosen), 3))
    if free is not None:
        if list(free.numbers) != list(adsorbed.numbers[chosen]):
            raise ValueError("free is not the adsorbate of the adsorbed state")
        here = adsorbed.positions[chosen]
        here = here[0] + minimum_image(here - here[0], adsorbed.cell[:], adsorbed.pbc)
        change = kabsch_align(here, free.positions) - here
        end.positions[chosen] += change
    # close steps where the bond breaks
    parts = np.linspace(0.0, 1.0, n_points) ** 1.5
    step = end.positions - adsorbed.positions
    best = None
    for free_at in (1.0,) if bare is None and free is None else FREE_AT:
        energies, ways = [], []
        for part in parts:
            here = adsorbed.copy()
            own = min(1.0, part / free_at)
            here.positions[chosen] += part * (step[chosen] - change) + own * change
            here.positions[rest] += own * step[rest]
            ways.append(here.copy())
            here.calc = calculator
            energies.append(float(here.get_potential_energy()))
        found = ApproachProfile(tuple(float(p * lift_A) for p in parts), tuple(energies),
                                tolerance_eV, adsorbed.copy(), end,
                                ways[int(np.argmax(energies))])
        if best is None or found.rise_eV < best.rise_eV:
            best = found
        if found.barrierless:
            break
    return best
