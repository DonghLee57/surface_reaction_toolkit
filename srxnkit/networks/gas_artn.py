"""Blind ARTn exploration and Good-Turing saturation audit for gas-phase states.

:func:`gas_artn_exploration` looks from one state for minima that the reaction families
did not generate; :func:`srxnkit.networks.explore_gas_network` runs it on chosen states.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..geometry.state_structures import state_of
from ..reactions import NetworkState, molecules_of
from ..saddles import FollowingSettings
from ..validation.verdicts import GuardReport, Severity, Verdict
from .compute_shared import artn_coverage, artn_saddles, atom_subset, piece_state
from .keys import canonical_key

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ase.calculators.calculator import Calculator

    from ..saddles.artn import ARTnSettings
    from .enumeration import ReactionNetwork

__all__ = [
    "MAX_UNSEEN_PROBABILITY",
    "MIN_SATURATION_EVENTS",
    "gas_artn_exploration",
]

#: fewest descents to new minima before the Good-Turing estimate may pass:
#: below it, n1 / N is too coarse to say the minima are exhausted
MIN_SATURATION_EVENTS = 10
#: the largest unseen probability that passes
MAX_UNSEEN_PROBABILITY = 0.1


def _approach_complex(atoms, ids, state: NetworkState, approach_A: float):
    """Shift separated fragments together along center-to-center vectors so
    each added fragment's nearest inter-fragment distance equals
    ``approach_A``.  A fragment whose atoms all pass farther than
    ``approach_A`` from the line of approach cannot be brought that close
    by a shift along it, and is refused."""
    out = atoms.copy()
    pieces = sorted(state.components(), key=min)
    if len(pieces) < 2:
        return out
    x = out.get_positions()
    index = {i: n for n, i in enumerate(ids)}
    placed = [index[i] for i in pieces[0]]
    for piece in pieces[1:]:
        rows = [index[i] for i in piece]
        u = x[rows].mean(axis=0) - x[placed].mean(axis=0)
        norm = float(np.linalg.norm(u))
        axis = u / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
        diff = x[rows][:, None, :] - x[placed][None, :, :]
        proj = diff @ axis
        perp2 = np.maximum(np.sum(diff ** 2, axis=-1) - proj ** 2, 0.0)
        gap = float(np.sqrt(np.sum(diff ** 2, axis=-1)).min())
        if gap > approach_A:
            if not np.any((perp2 <= approach_A ** 2) & (proj > 0.0)):
                raise ValueError(
                    f"no shift along the line of centers brings a fragment within "
                    f"{approach_A} A: every atom pair passes farther apart")
            # pair (i, j) first meets at approach_A after a shift of
            # proj - sqrt(A^2 - perp^2); the fragment stops at the first
            reach = perp2 <= approach_A ** 2
            shift = proj[reach] - np.sqrt(approach_A ** 2 - perp2[reach])
            x[rows] -= float(shift[shift >= 0.0].min()) * axis
        placed.extend(rows)
    out.set_positions(x)
    return out


def _saturation(name: str, hits: dict) -> Verdict | None:
    """``network.artn_saturation``: the Good-Turing probability that the next
    descent reaches a minimum not reached yet, ``n1 / N`` -- ``N`` descents
    to new minima (a minimum counted once per saddle), ``n1`` of the minima
    reached from one saddle only.  It passes at ``N >=``
    :data:`MIN_SATURATION_EVENTS` and ``n1 / N <=``
    :data:`MAX_UNSEEN_PROBABILITY`."""
    total = sum(hits.values())
    if not total:
        return None
    singletons = sum(1 for c in hits.values() if c == 1)
    unseen = singletons / total
    passed = total >= MIN_SATURATION_EVENTS and unseen <= MAX_UNSEEN_PROBABILITY
    return Verdict(
        "network.artn_saturation", Severity.PASS if passed else Severity.INFO,
        f"Good-Turing estimate of an unreached minimum from {name}",
        float(unseen),
        f"P_unseen = n1 / N <= {MAX_UNSEEN_PROBABILITY:g} with N >= "
        f"{MIN_SATURATION_EVENTS}",
        f"n1={singletons}, N={total}, P_unseen={unseen:.2f}",
        interpretation="The probability that the next ARTn descent reaches a "
                       "minimum not reached yet; run more searches until it "
                       "drops and N is large enough to trust it.",
        blind_to="minima behind barriers the pushes did not climb; distinct "
                 "saddles to one minimum count as one")


def _lower(a, b):
    """The lower of two saddle energies, either of which may be missing."""
    return b if a is None else a if b is None else min(a, b)


def _artn_targets(r, st: NetworkState, approach_A: float | None) -> list:
    """Structures and id subsets to audit from gas-phase state ``st``."""
    pieces = sorted(st.components(), key=min)
    if len(pieces) == 1:
        return [(r.atoms.copy(), list(r.ids), set(r.ids))]
    if approach_A is not None:
        if approach_A <= 0.0:
            raise ValueError("approach_A must be positive")
        cpx = _approach_complex(r.atoms, r.ids, st, float(approach_A))
        return [(cpx, list(r.ids), set(r.ids))]
    targets, seen_mols = [], set()
    for piece in pieces:
        mk = canonical_key(piece_state(st, piece), frozenset())
        if mk in seen_mols:
            continue
        seen_mols.add(mk)
        sub, sub_ids = atom_subset(r.atoms, r.ids, piece)
        targets.append((sub, sub_ids, set(piece)))
    return targets


def _record_saddle_ends(network, key: str, st: NetworkState, full_len: int,
                        ids_t, touched, saddle: dict, found: dict, hits: dict) -> None:
    """Map both endpoints of one ARTn saddle into ``found`` and ``hits``."""
    e_saddle, reached = saddle["energy_eV"], set()
    for relaxed, e in saddle["ends"]:
        read = state_of(relaxed, ids_t)
        if len(ids_t) == full_len:
            whole = read
        else:
            inside = {(i, j) for i, j in st.bonds if i in touched and j in touched}
            whole = st.edit(break_=inside, form=read.bonds)
        k = network.key(whole)
        if k == key:
            continue
        if k not in reached:
            reached.add(k)
            hits[k] = hits.get(k, 0) + 1
        if k not in found or e < found[k]["energy_eV"]:
            mols = molecules_of(whole)
            desc = (network.describe(k) if k in network.states
                    else " + ".join(mols) + " (not generated)")
            found[k] = dict(
                key=k, in_network=k in network.states,
                molecules=mols, energy_eV=e,
                saddle_energy_eV=(e_saddle if k not in found
                                  else _lower(e_saddle, found[k]["saddle_energy_eV"])),
                description=desc, atoms=relaxed)
        else:
            found[k]["saddle_energy_eV"] = _lower(
                e_saddle, found[k]["saddle_energy_eV"])
        found[k]["hits"] = hits[k]


def gas_artn_exploration(network: ReactionNetwork, realized: dict, key: str,
                         calculator: Calculator, *, searches: int = 4,
                         settings: ARTnSettings | None = None,
                         displacement_A: float = 0.15,
                         relax_settings: FollowingSettings = FollowingSettings(),
                         push_atoms: Iterable[int] | None = None,
                         approach_A: float | None = None,
                         tag: str = "gas network") -> dict:
    """Blind ARTn audit of a gas-phase state ``key``: random pushes find
    saddles, each saddle is descended both ways, and every minimum reached is
    mapped back to its canonical key in ``network``.

    For a multi-molecule state: with ``approach_A`` given, fragments are
    brought to that closest inter-fragment distance to probe bimolecular
    channels; with ``approach_A=None``, each distinct molecule is audited
    alone for unimolecular self-decomposition while spectator molecules stay
    unchanged.  Returns ``minima``, ``converged``, ``hits`` (per minimum, the
    saddles that reached it), ``total_events``, ``singletons``,
    ``unseen_probability`` (Good-Turing ``n1 / N``) and ``guards``
    (``network.artn_coverage`` and ``network.artn_saturation``).
    """
    states = (realized["states"] if isinstance(realized, dict) and "states" in realized
              else realized)
    r = states[key]
    st = network.states[key]
    targets = _artn_targets(r, st, approach_A)

    name = network.names[key]
    report = GuardReport(f"{tag} ARTn from {name}")
    found, hits, converged = {}, {}, 0
    for t_idx, (atoms_t, ids_t, touched) in enumerate(targets):
        push = list(range(len(atoms_t))) if push_atoms is None else list(push_atoms)
        saddles = artn_saddles(atoms_t, calculator, push=push, searches=searches,
                               settings=settings, displacement_A=displacement_A,
                               relax_settings=relax_settings,
                               tag=f"{tag} {t_idx}",
                               seed_offset=t_idx * max(searches, 1))
        converged += len(saddles)
        for saddle in saddles:
            _record_saddle_ends(network, key, st, len(r.ids), ids_t, touched,
                                saddle, found, hits)

    report.add(artn_coverage(name, found, converged, searches * len(targets)))
    if not converged:
        return dict(minima=[], converged=0, hits={}, total_events=0,
                    singletons=0, unseen_probability=None, guards=report)
    saturation = _saturation(name, hits)
    if saturation is not None:
        report.add(saturation)
    total = sum(hits.values())
    singletons = sum(1 for c in hits.values() if c == 1)
    return dict(minima=list(found.values()), converged=converged, hits=hits,
                total_events=total, singletons=singletons,
                unseen_probability=(singletons / total) if total else None,
                guards=report)
