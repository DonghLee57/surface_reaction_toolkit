"""One transition computed and turned into a record of a store.

:func:`measure_transition` relaxes both ends, finds the saddle, and returns what
:class:`~srxnkit.export.transition_store.TransitionStore` keeps, also when the search fails.
:func:`measure_approach` does it for a species that comes to the surface or leaves it, and
:func:`measure_network` for the steps of a network that has been computed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING

import numpy as np

from ..atoms import (
    QUICK_DESCENT,
    minimum_energy_path,
    refine_barrier_with_calculator,
    relax_to_minimum,
)
from ..graphs.bonds import molecule_bonds, ordered_pairs
from ..numerics import minimum_image
from ..paths import NEBSettings
from ..saddles import EigenvectorFollowingSettings, FollowingSettings
from ..surfaces import approach_profile
from .msdep_handoff import CM1_PER_MEV, path_degeneracy, path_fields
from .transition_store import failure_of, state_name

if TYPE_CHECKING:
    from ase import Atoms
    from ase.calculators.calculator import Calculator

__all__ = ["measure_approach", "measure_network", "measure_transition"]

RELAX = FollowingSettings(fmax=0.01, max_relax_steps=600)
#: a good guess is a few steps from the saddle; one that is not should give way to the band soon
FROM_GUESS = EigenvectorFollowingSettings(fmax=0.01, max_steps=40, max_refreshes=1)
SAME_eV = 1e-3
#: atoms nearer than this to where they were have not moved to another minimum
SAME_A = 0.3


def _named(record: dict, initial: Atoms, final: Atoms, name: Mapping) -> dict:
    """``record`` with the fields of its key; ``name`` holds those that are not of the ends."""
    return {"initial": state_name(initial), "final": state_name(final), **record, **name}


def measure_transition(initial: Atoms, final: Atoms, calculator: Calculator, name: Mapping, *,
                       breaks: Iterable[tuple[int, int]] = (),
                       guess: Callable[[Atoms, Atoms, float], Atoms] | None = None,
                       identity: str = "positions", band: NEBSettings = NEBSettings(n_images=5),
                       relax: FollowingSettings = RELAX) -> tuple[dict, dict]:
    """``(record, structures)`` of the step from ``initial`` to ``final``.

    ``name`` -- ``calculator``, ``slab``, ``channel``, ``mechanism_detail``, ``sites`` and whatever
    else the record is to hold.  ``breaks`` -- pairs of atoms bonded at the start and not at the end.
    A relaxation can undo what a step is named for: when a pair is not so any more the record
    fails as ``other_step``, and as ``same_minimum`` when both ends came to one; neither is searched.
    Without ``guess`` a band is relaxed first.  ``guess`` makes a
    structure near the saddle from the relaxed ends and the reaction energy; the search begins
    there, and falls back to the band when that saddle is not one between the two ends.
    ``identity`` -- when a descent has reached an end (:func:`~srxnkit.atoms.verify.same_minimum`).
    ``force_calls`` counts the search, both tries of it, and not the relaxation of the ends, which is the same
    in every way.
    """
    runs = [relax_to_minimum(atoms, calculator, settings=relax, tag=side)
            for atoms, side in ((initial, "initial"), (final, "final"))]
    ends = [run["atoms"] for run in runs]
    energy = [float(run["energy_eV"]) for run in runs]
    record = dict(E_elec_is_eV=energy[0], E_elec_fs_eV=energy[1], dE_eV=energy[1] - energy[0],
                  started_from="band" if guess is None else "guess", fell_back=False)
    failure = _not_worth_a_search(runs, breaks)
    if failure is not None:
        return (_named({**record, "trusted": False, "failure": failure, "force_calls": 0},
                       *ends, name), dict(initial=ends[0], final=ends[1]))
    calls, path = 0, None
    if guess is not None:
        try:
            path = refine_barrier_with_calculator(
                {"atoms": guess(*ends, record["dE_eV"]), "images": ends}, calculator,
                initial=ends[0], final=ends[1], settings=FROM_GUESS, relax_settings=relax,
                identity=identity, descent_settings=QUICK_DESCENT)
            calls = _search_calls(path)
        except (RuntimeError, ValueError):             # a guess that is of no use
            path = None
        if path is None or not path["trusted"]:
            path, record["fell_back"] = None, True
    if path is None:
        path = minimum_energy_path(*ends, calculator, settings=band, refine="surrogate",
                                   identity=identity, descent_settings=QUICK_DESCENT)
        calls += _search_calls(path)
    found = path_fields(path, *runs)
    failure = failure_of(path)
    highest = max(found["E_elec_is_eV"], found["E_elec_fs_eV"])
    if failure is not None and found["E_elec_ts_eV"] - highest < SAME_eV:
        failure = "barrierless"
    waves = found["vib_ts_cm_inv"]
    record.update(found, trusted=failure is None, failure=failure, force_calls=calls,
                  Ea_fwd_eV=found["E_elec_ts_eV"] - found["E_elec_is_eV"],
                  Ea_rev_eV=found["E_elec_ts_eV"] - found["E_elec_fs_eV"],
                  n_imag_ts=None if waves is None else int(path["verification"]["order"]),
                  guards=path["guards"])
    return (_named(record, *ends, name),
            dict(initial=ends[0], saddle=path["atoms"], final=ends[1]))


def measure_network(bands: Mapping[tuple, Mapping], calculator: Calculator, name: Mapping,
                    channels: Mapping[str, str], *, identity: str = "bond_graph",
                    relax: FollowingSettings = RELAX) -> list[tuple[dict, dict]]:
    """``(record, structures)`` of each step of a network that has a saddle.

    ``bands`` -- those of :func:`~srxnkit.networks.explore_network`.  Each saddle is the guess of
    :func:`measure_transition`, so that a step of a network is held to what every other record
    is: its ends, one imaginary mode and both descents are computed again.  ``channels`` gives the
    channel of each reaction family; a step of a family that is not in it is left out.  The sites are the
    names of the two states, and ``degeneracy_sigma`` is counted from the bonds that change.
    """
    out = []
    for step in bands.values():
        saddle = step.get("saddle")
        if saddle is None or step["family"] not in channels:
            continue
        first, last = step["initial"], step["final"]
        before, after = molecule_bonds(first), molecule_bonds(last)
        out.append(measure_transition(
            first, last, calculator,
            {**name, "channel": channels[step["family"]], "mechanism_detail": step["family"],
             "sites": step["edge"], "degeneracy_sigma": path_degeneracy(first, before ^ after)},
            breaks=before - after, identity=identity, relax=relax,
            guess=lambda *_, found=saddle: found.copy()))
    return out


def _not_worth_a_search(runs: list, breaks: Iterable) -> str | None:
    """What is wrong with the relaxed ends, if anything is."""
    if not all(map(_at_a_minimum, runs)):
        return "step_limit"
    first, last = (run["atoms"] for run in runs)
    apart = minimum_image(last.positions - first.positions, first.cell[:], first.pbc)
    if np.linalg.norm(apart, axis=1).max() < SAME_A:
        return "same_minimum"
    before, after = (molecule_bonds(atoms) for atoms in (first, last))
    pairs = ordered_pairs(breaks)
    return None if all(p in before and p not in after for p in pairs) else "other_step"


def _at_a_minimum(run: Mapping) -> bool:
    """Whether a relaxation converged with no imaginary mode beyond the floor the saddles are
    counted with: a molecule let go of rests on next to nothing, and its softest modes are noise."""
    seen = run["verification"]
    return bool(run["converged"] and seen and seen["order"] == 0)


def _search_calls(path: Mapping) -> int:
    """The force calls of a search: band, saddle, modes and descents."""
    refined = (path.get("comparison") or {}).get("force_calls") or {}
    parts = [path.get("band"), path["verification"], *(path["descent"] or {}).values()]
    found = refined.get("saddle", (path["saddle"] or {}).get("force_calls"))
    return int((found or 0) + sum((part or {}).get("force_calls") or 0 for part in parts))


def measure_approach(adsorbed: Atoms, adsorbate: Iterable[int], bare: Atoms,
                     calculator: Calculator, name: Mapping, *, lift_A: float = 6.0,
                     relax: FollowingSettings = RELAX) -> list[tuple[dict, dict]]:
    """``(record, structures)`` of the adsorption and of the desorption.

    Trusted when the straight way in proves that there is no barrier beyond the energy
    difference (:func:`~srxnkit.surfaces.approach.approach_profile`); otherwise the records
    say ``barrierless: False`` and ``needs_saddle``: a saddle has to be searched.  ``bare`` is the slab
    without the adsorbate, its atoms in the same order.  The adsorbate comes as it stands: a
    molecule keeps its bound shape on the way.
    """
    chosen = sorted(adsorbate)
    bound = relax_to_minimum(adsorbed, calculator, settings=relax, tag="adsorbed")
    slab = relax_to_minimum(bare, calculator, settings=relax, tag="bare")
    profile = approach_profile(bound["atoms"], chosen, calculator, bare=slab["atoms"],
                               lift_A=lift_A)
    good = bool(bound["trusted"] and slab["trusted"] and profile.barrierless
                and profile.adsorption_eV < 0)
    waves = {"bound": _waves(bound), "away": _waves(slab)}
    zero = {side: sum(v for v in w if v > 0) / CM1_PER_MEV / 2000 for side, w in waves.items()}
    energy = {"bound": profile.energies_eV[0], "away": profile.energies_eV[-1]}
    states = {"bound": profile.adsorbed, "away": profile.lifted}
    out = []
    for channel, first, last in (("adsorption", "away", "bound"), ("desorption", "bound", "away")):
        top = max(energy.values())
        record = dict(
            E_elec_is_eV=energy[first], E_elec_ts_eV=top, E_elec_fs_eV=energy[last],
            dE_eV=energy[last] - energy[first], Ea_fwd_eV=top - energy[first],
            Ea_rev_eV=top - energy[last], barrierless=profile.barrierless,
            # the highest state is the one away, so no more than its own zero point counts
            dZPE_eV=zero["away"] - zero[first], vib_is_cm_inv=waves[first], vib_ts_cm_inv=None,
            vib_fs_cm_inv=waves[last], endpoint_relaxed=bool(bound["trusted"] and slab["trusted"]),
            trusted=good, failure=None if good else (
                "step_limit" if profile.barrierless else "needs_saddle"),
            force_calls=len(profile.energies_eV),
            guards={"verdicts": [profile.verdict.id], "rise_eV": profile.rise_eV})
        out.append((_named(record, states[first], states[last], {**name, "channel": channel}),
                    dict(initial=states[first], final=states[last])))
    return out


def _waves(run: Mapping) -> list:
    seen = run["verification"] or {}
    return [float(e) * CM1_PER_MEV for e in seen.get("mode_energies_meV") or ()]
