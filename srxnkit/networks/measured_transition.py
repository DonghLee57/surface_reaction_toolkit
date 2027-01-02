"""One transition computed and turned into a record of a store.

:func:`measure_transition` relaxes both ends, finds the saddle, and returns what
:class:`~srxnkit.networks.transition_store.TransitionStore` keeps, also when the search fails.
:func:`measure_approach` does it for a species that comes to the surface or leaves it, and
:func:`measure_network` for the steps of a network that has been computed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from ..atoms import (
    QUICK_DESCENT,
    find_saddle,
    minimum_energy_path,
    relax_to_minimum,
)
from ..atoms.path_record import (
    calls_by_part,
    counted_calls,
    ends_alike,
    judged,
    path_fields,
)
from ..atoms.verify import CM1_PER_MEV
from ..graphs.bonds import molecule_bonds, ordered_pairs
from ..graphs.degeneracy import path_degeneracy
from ..numerics import minimum_image
from ..paths import NEBSettings
from ..saddles import EigenvectorFollowingSettings, FollowingSettings
from ..surfaces import approach_profile
from ..surrogate.saddle_following import SurrogateFollowingSettings
from .transition_store import state_name

if TYPE_CHECKING:
    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from ..surfaces import ApproachProfile

__all__ = ["measure_approach", "measure_network", "measure_transition"]

RELAX = FollowingSettings(fmax=0.01, max_relax_steps=600)
#: a good guess is a few steps from the saddle; one that is not should give way to the band soon
FROM_GUESS = dict(method="surrogate", settings=SurrogateFollowingSettings(
    fmax=0.01, max_evaluations=80))
#: the top of the straight way in is no such guess: there the whole Hessian shows the way
FROM_TOP = dict(method="eigenvector", settings=EigenvectorFollowingSettings(
    fmax=0.01, max_steps=40, max_refreshes=1))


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
    ``relax`` -- how the ends are relaxed; the descents go down to the same force.  A molecule that lies
    loosely beside the step is 0.3 A off its minimum at 0.01 eV/A: there ``fmax`` has to be lower.
    ``force_calls`` counts the search, both tries of it, and not the relaxation of the ends, which is the same
    in every way; ``force_calls_by_part`` has both.  The record of a band in a network has the same
    ``trusted``, ``failure``, ``failed_checks`` and force calls (:mod:`~srxnkit.atoms.path_record`).
    """
    runs = [relax_to_minimum(atoms, calculator, settings=relax, tag=side)
            for atoms, side in ((initial, "initial"), (final, "final"))]
    ends = [run["atoms"] for run in runs]
    energy = [float(run["energy_eV"]) for run in runs]
    record = dict(E_elec_is_eV=energy[0], E_elec_fs_eV=energy[1], dE_eV=energy[1] - energy[0],
                  started_from="band" if guess is None else "guess", fell_back=False)
    failure = _not_worth_a_search(runs, breaks)
    if failure is not None:
        return (_named({**record, "trusted": False, "failure": failure, "failed_checks": [],
                        **counted_calls(_relaxation_calls(runs))}, *ends, name),
                dict(initial=ends[0], final=ends[1]))
    record, saddle = _searched(runs, calculator, record, guess, identity, band, relax.fmax)
    return (_named(record, *ends, name), dict(initial=ends[0], saddle=saddle, final=ends[1]))


def _searched(runs: list, calculator: Calculator, record: dict, guess: Callable | None,
              identity: str, band: NEBSettings, fmax: float,
              search: Mapping = FROM_GUESS) -> tuple[dict, Atoms]:
    """``record`` with what a search between two ends relaxed to ``fmax`` found, and its saddle."""
    ends = [run["atoms"] for run in runs]
    # a descent that stops sooner than the ends did is beside them along a soft mode
    descent = replace(QUICK_DESCENT, fmax=min(QUICK_DESCENT.fmax, fmax))
    spent, path = dict(search=0, verification=0), None
    if guess is not None:
        try:
            path = find_saddle(
                guess(*ends, record["dE_eV"]), calculator, **search,
                initial=ends[0], final=ends[1], identity=identity,
                descent_settings=descent, stop_below_ends=True)
            spent = calls_by_part(path)
            spent["search"] += len(ends)                 # their energies
        except (RuntimeError, ValueError):             # a guess that is of no use
            path = None
        if path is None or not path["trusted"]:
            path, record["fell_back"] = None, True
    if path is None:
        path = minimum_energy_path(*ends, calculator, settings=band, refine="surrogate",
                                   identity=identity, descent_settings=descent)
        spent = {part: n + spent[part] for part, n in calls_by_part(path).items()}
    found = path_fields(path, *runs)
    waves = found["vib_ts_cm_inv"]
    record.update(found, **judged(path), **counted_calls(_relaxation_calls(runs), **spent),
                  Ea_fwd_eV=found["E_elec_ts_eV"] - found["E_elec_is_eV"],
                  Ea_rev_eV=found["E_elec_ts_eV"] - found["E_elec_fs_eV"],
                  n_imag_ts=None if waves is None else int(path["verification"]["order"]),
                  guards=path["guards"])
    return record, path["atoms"]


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
    if ends_alike(first, last):
        return "same_minimum"
    before, after = (molecule_bonds(atoms) for atoms in (first, last))
    pairs = ordered_pairs(breaks)
    return None if all(p in before and p not in after for p in pairs) else "other_step"


def _at_a_minimum(run: Mapping) -> bool:
    """Whether a relaxation converged with no imaginary mode beyond the floor the saddles are
    counted with: a molecule let go of rests on next to nothing, and its softest modes are noise."""
    seen = run["verification"]
    return bool(run["converged"] and seen and seen["order"] == 0)


def _relaxation_calls(runs: Iterable[Mapping]) -> int:
    """The force calls of relaxed structures, their modes included."""
    return sum(int(run.get("force_calls") or 0)
               + int((run["verification"] or {}).get("force_calls") or 0) for run in runs)


def measure_approach(adsorbed: Atoms, adsorbate: Iterable[int], bare: Atoms,
                     calculator: Calculator, name: Mapping, *, lift_A: float = 6.0,
                     band: NEBSettings = NEBSettings(n_images=9),
                     relax: FollowingSettings = RELAX) -> list[tuple[dict, dict]]:
    """``(record, structures)`` of the adsorption and of the desorption.

    Without a saddle when the straight way in proves that there is no barrier beyond the energy
    difference (:func:`~srxnkit.surfaces.approach.approach_profile`).  Where that way rises, its
    highest structure is where a search for the saddle begins, between the state far away and the
    bound one, held to all that :func:`measure_transition` asks of any other step; the records then say
    ``barrierless: False``, and ``rise_eV`` how high the straight way went.  A search that ends below the
    far state fails as ``barrierless``: the species is held loosely first, and what it meets from
    there is no barrier to one that comes from far away.  ``bare`` is the slab
    without the adsorbate, its atoms in the same order.

    Far away the slab and the adsorbate are each relaxed by themselves, and the modes of that
    state are those of the two, without the free motions of a molecule.  An adsorbate that is not
    one molecule, or whose bonds change as it is relaxed on the surface or off it, fails as
    ``other_step``: dissociation ends in other states, and lifting does not lead there.
    """
    chosen = sorted(set(map(int, adsorbate)))
    bound = relax_to_minimum(adsorbed, calculator, settings=relax, tag="adsorbed")
    slab = relax_to_minimum(bare, calculator, settings=relax, tag="bare")
    runs, free = [bound, slab], _alone(bound["atoms"], chosen)
    whole = _one_molecule(free) and _same_bonds(free, _alone(adsorbed, chosen))
    if whole and len(chosen) > 1:
        runs.append(relax_to_minimum(free, calculator, settings=relax, tag="free"))
        whole, free = _same_bonds(free, runs[-1]["atoms"]), runs[-1]["atoms"]
    profile = approach_profile(bound["atoms"], chosen, calculator, bare=slab["atoms"],
                               free=free if whole else None, lift_A=lift_A)
    far = dict(atoms=profile.lifted, energy_eV=profile.energies_eV[-1],
               converged=all(run["converged"] for run in runs[1:]),
               force_calls=_relaxation_calls(runs[1:]),
               verification=dict(expected_zero_modes=0, mode_energies_meV=[
                   v for run in runs[1:] for v in _modes(run)]))
    sound = all(map(_at_a_minimum, runs))
    if whole and sound and not profile.barrierless:
        return _approach_over_a_saddle(far, bound, profile, calculator, name, band,
                                       relax.fmax)
    good = bool(whole and sound and profile.barrierless and profile.adsorption_eV < 0)
    failure = None if good else "other_step" if not whole else "step_limit"
    waves = {"bound": _waves(bound), "away": _waves(far)}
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
            vib_fs_cm_inv=waves[last], endpoint_relaxed=sound, trusted=good, failure=failure,
            failed_checks=[], **counted_calls(_relaxation_calls(runs), len(profile.energies_eV)),
            guards={"verdicts": [profile.verdict.id], "rise_eV": profile.rise_eV})
        out.append((_named(record, states[first], states[last], {**name, "channel": channel}),
                    dict(initial=states[first], final=states[last])))
    return out


def _approach_over_a_saddle(far: dict, bound: Mapping, profile: ApproachProfile,
                            calculator: Calculator, name: Mapping,
                            band: NEBSettings, fmax: float) -> list[tuple[dict, dict]]:
    """Both records of an approach whose straight way rises, from one search."""
    ends = [far["atoms"], bound["atoms"]]
    record = dict(barrierless=False, rise_eV=profile.rise_eV, E_elec_is_eV=far["energy_eV"],
                  E_elec_fs_eV=bound["energy_eV"], dE_eV=bound["energy_eV"] - far["energy_eV"],
                  started_from="guess", fell_back=False)
    # where a free molecule comes to rest on the flat side is chance: its bonds say what it is
    record, saddle = _searched([far, bound], calculator, record,
                               lambda *_: profile.highest.copy(), "bond_graph", band, fmax, FROM_TOP)
    parts = record["force_calls_by_part"]
    record.update(counted_calls(**{**parts, "search": parts["search"] + len(profile.energies_eV)}))
    back = dict(record, dE_eV=-record["dE_eV"])
    for one, other in (("E_elec_is_eV", "E_elec_fs_eV"), ("Ea_fwd_eV", "Ea_rev_eV"),
                       ("vib_is_cm_inv", "vib_fs_cm_inv"),
                       ("reactant_species", "product_species")):
        back[one], back[other] = record[other], record[one]
    zero = [sum(v for v in record[f"vib_{s}_cm_inv"] if v > 0) / CM1_PER_MEV / 2000
            for s in ("is", "fs")]
    if record["dZPE_eV"] is not None:
        back["dZPE_eV"] = record["dZPE_eV"] + zero[0] - zero[1]
    return [(_named(one, *pair, {**name, "channel": channel}),
             dict(initial=pair[0], saddle=saddle, final=pair[1]))
            for channel, one, pair in (("adsorption", record, ends),
                                       ("desorption", back, ends[::-1]))]


def _alone(atoms: Atoms, chosen: list) -> Atoms:
    """The ``chosen`` atoms by themselves, in one piece and without a cell."""
    out = atoms[chosen]
    off = minimum_image(out.positions - out.positions[0], atoms.cell[:], atoms.pbc)
    out.positions = out.positions[0] + off
    out.set_constraint()
    out.set_cell(None)
    out.pbc = False
    return out


def _same_bonds(a: Atoms, b: Atoms) -> bool:
    return molecule_bonds(a) == molecule_bonds(b)


def _one_molecule(atoms: Atoms) -> bool:
    from networkx import Graph, is_connected

    graph = Graph(list(molecule_bonds(atoms)))
    graph.add_nodes_from(range(len(atoms)))
    return is_connected(graph)


def _modes(run: Mapping) -> list:
    """The modes of a relaxed structure in meV, without those of its free motion as a whole."""
    seen = run["verification"] or {}
    modes = sorted(map(float, seen.get("mode_energies_meV") or ()), key=abs)
    return sorted(modes[seen.get("expected_zero_modes", 0):])


def _waves(run: Mapping) -> list:
    return [e * CM1_PER_MEV for e in _modes(run)]
