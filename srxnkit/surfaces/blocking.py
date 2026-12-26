"""How well an inhibitor keeps a precursor off: which free sites it can still reach.

A layer of inhibitor leaves sites unreacted, and what counts is how many of them the
next molecule gets to.  :func:`evaluate_precursor_blocking` puts the whole precursor
on each, as near as two atoms that are not bonded come, in many orientations, and
calls the site blocked when none is clear of the inhibitors and the surface: the probe
of G. Kim, S. Han and Y. Kang, arXiv:2610.22911 (2026).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import molecule_bonds
from ..graphs.contacts import CONTACT_SCALE
from ..graphs.elements import is_metal
from ..graphs.roles import AtomRole, read_roles
from ..numerics import check_settings
from ..validation.verdicts import GuardReport, Severity, Verdict
from .functional_groups import group_density_per_nm2
from .steric_fit import Body, Surroundings, anchors_of, random_turns

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ase import Atoms

__all__ = ["BlockingReport", "SiteBlockingStatus", "evaluate_precursor_blocking"]


@dataclass(frozen=True)
class SiteBlockingStatus:
    """One free site: where it is (``position``, A), whether the precursor gets to it,
    and in what fraction of the orientations tried it had room."""

    index: int
    label: str
    position: tuple[float, float, float]
    accessible: bool
    clear_fraction: float


@dataclass
class BlockingReport:
    """What a precursor finds on a covered surface.

    ``total_sites`` are those an inhibitor holds and the free ones together, the free
    ones ``unreacted_sites``: ``accessible_sites`` or ``sterically_blocked_sites``.
    ``blocking_efficiency`` is 1 less the accessible fraction of all.
    """

    total_sites: int
    occupied_by_inhibitor: int
    unreacted_sites: int
    accessible_sites: int
    sterically_blocked_sites: int
    blocking_efficiency: float
    accessible_density_nm2: float
    per_site_status: tuple[SiteBlockingStatus, ...]
    verdicts: GuardReport = field(repr=False)


def _center(precursor) -> int:
    """The metal of a precursor; of several atoms that could be it, the one with the
    most bonds, and the only atom when there is one."""
    symbols = precursor.get_chemical_symbols()
    metals = [i for i, s in enumerate(symbols) if is_metal(s)]
    if len(symbols) == 1:
        return 0
    if not metals:
        raise ValueError("the precursor has no metal: give binding_atom")
    bonds = Counter(i for pair in molecule_bonds(precursor) for i in pair)
    return max(metals, key=lambda i: (bonds[i], -i))


def evaluate_precursor_blocking(atoms: Atoms, free_sites: Sequence, precursor: Atoms, *,
                                binding_atom: int | None = None,
                                orientation_tries: int = 24,
                                contact_scale: float = CONTACT_SCALE, seed: int = 0,
                                max_tilt_deg: float = 90.0,
                                distance_A: float | None = None,
                                occupied: int | None = None) -> BlockingReport:
    """Which of ``free_sites`` of ``atoms`` the whole ``precursor`` can come to.

    ``free_sites`` are records numbered as in ``atoms``, such as
    ``GCMCResult.open_sites`` or the groups of a bare slab; there may be none.
    ``binding_atom`` faces the site (default: the metal), ``distance_A`` from the atom
    that holds it (default:
    :func:`~srxnkit.graphs.contacts.contact_distance`), and the precursor is tilted by at
    most ``max_tilt_deg``.  ``occupied`` -- how many sites inhibitors hold; by default the
    inhibitor groups in the roles of ``atoms``, one site each: give
    ``len(result.occupied_sites)`` when some hold two.  The same ``seed`` tries the same
    orientations, on every site, so two surfaces are compared alike.
    """
    check_settings(positive=dict(orientation_tries=orientation_tries),
                   not_negative=dict(contact_scale=contact_scale, max_tilt_deg=max_tilt_deg))
    if occupied is None:
        roles = read_roles(atoms)
        occupied = 0 if roles is None else len(roles.groups_of(AtomRole.INHIBITOR))
    anchors = anchors_of(atoms, free_sites)
    if not anchors and not occupied:
        raise ValueError("no sites, neither free nor held by an inhibitor")
    body = Body.of(precursor, _center(precursor) if binding_atom is None else binding_atom)
    around = Surroundings(atoms.get_chemical_symbols(), atoms.cell[:], atoms.pbc)
    x, bonds_away = atoms.get_positions(), Surroundings.bonds_from(atoms, anchors)
    turns = random_turns(np.random.default_rng(seed), orientation_tries, max_tilt_deg)
    status = []
    for k, anchor in enumerate(anchors):
        there = np.ones(len(atoms), bool)
        there[list(anchor.leaving)] = False
        base = np.zeros(3) if anchor.parent is None else x[anchor.parent]
        center = base + anchor.offset(atoms, body.symbols[body.binding[0]], distance_A,
                                      bonded=False)
        clear = around.fits(body, body.x @ (anchor.axis @ turns).transpose(0, 2, 1), center,
                            x, there, bonds_away[[k]], contact_scale)
        status.append(SiteBlockingStatus(
            k, anchor.site.label, tuple(anchor.site.position.tolist()), bool(clear.any()),
            float(clear.mean())))
    open_ = sum(s.accessible for s in status)
    total = occupied + len(status)
    report = GuardReport("blocking")
    marginal = sum(s.accessible and s.clear_fraction * orientation_tries < 2 for s in status)
    report.add(Verdict(
        "blocking.orientations", Severity.WARN if marginal > 0.1 * total else Severity.PASS,
        "many sites were reached in one orientation only: more tries may open others"
        if marginal > 0.1 * total else "enough orientations were tried",
        float(marginal), "at most a tenth of the sites open in a single orientation",
        blind_to="the inhibitors moving aside, a precursor that bends, and whether it reacts "
                 "with an inhibitor instead"))
    return BlockingReport(total, occupied, len(status), open_, len(status) - open_,
                          1.0 - open_ / total, group_density_per_nm2(open_, atoms),
                          tuple(status), report)
