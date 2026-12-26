"""Molecules on the sites of a surface: what may come, where it fits, what it changes.

:class:`SurfaceLayer` holds a surface, its sites and the molecules on them.  It says
which places are free for each kind, how many of some orientations have room there, and
what the structure is when one more comes or leaves.  Which of that happens is for others
to choose: :mod:`~srxnkit.surfaces.gcmc` by energies and a chemical potential,
:mod:`~srxnkit.surfaces.kmc` by rates.

A **place** is one site, or for a kind with ``denticity=2`` two neighboring ones.  A
kind held at two places by one atom, as an aluminum between two oxygens, sits over the
middle at its bond length from both; one held by two atoms has each at its own site, and
the two lie on the line between, either way around.  In a small cell two sites can be neighbors across more
than one boundary, and each way is a place of its own.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from ..graphs.bonds import BOND_SCALE, bond_pairs, covalent_distance, molecule_bonds
from ..graphs.contacts import CONTACT_SCALE
from ..graphs.roles import (
    AtomRole,
    StructureRoles,
    attach_roles,
    molecule_roles,
    read_roles,
)
from ..numerics import check_settings, minimum_image, neighbors_within, unit_vector
from ..validation.verdicts import Severity, Verdict
from .functional_groups import ReactiveGroup
from .orientations import binding_indices
from .steric_fit import (
    Body,
    Surroundings,
    anchors_of,
    perpendicular_to,
    random_pair_turns,
    random_turns,
)

if TYPE_CHECKING:
    from ase import Atoms
    from numpy.typing import ArrayLike

__all__ = ["GCMCSpecies", "Molecule", "SurfaceLayer", "Trial", "as_species",
           "bonds_verdict", "bound_verdict", "contacts_verdict", "final_surface"]

#: the distance of two atoms bridged by one, over its bond length: tetrahedral
BRIDGE_SPAN = 2.0 * math.sin(math.radians(109.47 / 2.0))
#: where nothing else is said, the role of a site's atoms once something binds there
_GROUP = AtomRole.REACTIVE_GROUP


@dataclass(frozen=True, eq=False)
class GCMCSpecies:
    """An inhibitor or a precursor: what it leaves on the surface, and what it comes as.

    ``fragment`` -- what stays, bound by atom ``binding``; ``axis`` -- the direction in
    it that points away from the surface (default: where the rest of it lies).
    ``intact`` -- the whole molecule before its leaving group is gone, with
    ``intact_binding`` and ``intact_axis``; without it only the fragment has to fit.
    ``reaction_energy_eV`` -- added to the energy of each insertion: the byproduct less
    the molecule from the gas, or the whole reaction energy when there is no potential.
    ``bond_length_A`` -- from the surface atom to the fragment (default: covalent radii);
    ``intact_distance_A`` -- to the whole molecule, not bonded yet (default: as near as
    two atoms that are not come, :func:`~srxnkit.graphs.contacts.contact_distance`).

    ``denticity`` -- 2 for a fragment on two sites at once.  ``binding`` is then the two
    atoms that hold it, or the one between both sites.  The sites are ``pair_distance_A``
    apart, give or take ``pair_tol_A``: for two atoms from one binding position to the
    other (default: as the two atoms are), for one atom between the atoms that hold the
    sites (default: as in a tetrahedral bridge).  ``delta_mu_eV`` -- the chemical
    potential of this kind, instead of that of the settings.  ``role`` -- of its atoms on
    the surface; a precursor's ligands get theirs.
    """

    name: str
    fragment: Atoms
    intact: Atoms | None = None
    reaction_energy_eV: float = 0.0
    binding: int | tuple[int, int] = 0
    axis: ArrayLike | None = None
    intact_binding: int | tuple[int, int] = 0
    intact_axis: ArrayLike | None = None
    bond_length_A: float | None = None
    intact_distance_A: float | None = None
    denticity: int = 1
    pair_distance_A: float | None = None
    pair_tol_A: float = 0.5
    delta_mu_eV: float | None = None
    role: AtomRole = AtomRole.INHIBITOR

    def __post_init__(self) -> None:
        if not math.isfinite(self.reaction_energy_eV) or not math.isfinite(
                self.delta_mu_eV or 0.0):
            raise ValueError("reaction_energy_eV and delta_mu_eV must be finite")
        check_settings(positive={n: v for n in ("bond_length_A", "intact_distance_A",
                                                "pair_distance_A")
                                 if (v := getattr(self, n)) is not None},
                       not_negative=dict(pair_tol_A=self.pair_tol_A))
        if self.denticity not in (1, 2):
            raise ValueError("denticity is 1 or 2")
        held = len(binding_indices(self.binding, len(self.fragment)))
        came = 1 if self.intact is None else len(
            binding_indices(self.intact_binding, len(self.intact)))
        if held > self.denticity or came > held:
            raise ValueError("no more atoms bind than there are sites, nor of the whole "
                             "molecule than of the fragment")
        object.__setattr__(self, "role", AtomRole(self.role))


def as_species(species: GCMCSpecies | Sequence[GCMCSpecies]) -> tuple:
    """One kind or several as a tuple; two of one name are refused."""
    out = (species,) if isinstance(species, GCMCSpecies) else tuple(species)
    if not out or not all(isinstance(s, GCMCSpecies) for s in out):
        raise TypeError("species is a GCMCSpecies, or a list of them")
    if len({s.name for s in out}) < len(out):
        raise ValueError("two species have one name")
    return out


@dataclass(frozen=True, eq=False)
class Molecule:
    """One on the surface: its kind and place, by number, and how it is turned."""

    kind: int
    place: int
    turn: np.ndarray


@dataclass
class Trial:
    """A state that a step may lead to: positions, which atoms exist, and the molecule
    then on ``site``, its first; ``log_weight`` -- the logarithm of what the choice of
    place and orientation weighs in the acceptance."""

    x: np.ndarray
    there: np.ndarray
    site: int
    molecule: Molecule | None
    log_weight: float = 0.0


@dataclass(frozen=True, eq=False)
class _Kind:
    """A species made ready: its bodies, the places it can take, ``(places, sites)``
    with the lattice vector to the second site, and where it binds from each site."""

    species: GCMCSpecies
    fragment: Body
    intact: Body | None
    places: np.ndarray
    steps: np.ndarray
    offsets: list
    intact_offsets: list
    first: int                    # of its atoms in a slot


class SurfaceLayer:
    """The surface and what is on it.  Every site has a slot of atoms at the end for a
    fragment of each kind, and ``there`` says which atoms of the whole list exist."""

    def __init__(self, slab: Atoms, sites: Sequence,
                 species: GCMCSpecies | Sequence[GCMCSpecies],
                 contact_scale: float = CONTACT_SCALE,
                 intact_contact_scale: float | None = None):
        self.species = as_species(species)
        self.scale = contact_scale
        self.intact_scale = contact_scale if intact_contact_scale is None \
            else intact_contact_scale
        self.anchors = anchors_of(slab, sites)
        self.cell, self.pbc = slab.cell[:], slab.pbc
        self.n_slab, m = len(slab), len(self.anchors)
        self.slot_size = sum(len(s.fragment) for s in self.species)
        self.full = _with_slots(slab, self.species, m)
        self.x = self.full.get_positions()
        self.there = np.arange(len(self.full)) < self.n_slab
        self.around = Surroundings(self.full.get_chemical_symbols(), self.cell, self.pbc)
        self.molecules: dict[int, Molecule] = {}
        self.taken = np.zeros(m, bool)
        self.near = Surroundings.bonds_from(slab, self.anchors)
        self.bonds_away = np.hstack([self.near, np.full((m, m * self.slot_size), 99, np.int8)])
        self.kinds: list = []
        for one in self.species:
            self.kinds.append(self._kind(slab, one))
        self.left = {k: (minimum_image(self.x[list(a.leaving)] - self.x[a.parent],
                                       self.cell, self.pbc), Body.of(slab[list(a.leaving)]))
                     for k, a in enumerate(self.anchors) if a.leaving}

    def _kind(self, slab, one: GCMCSpecies) -> _Kind:
        fragment = Body.of(one.fragment, one.binding, one.axis)
        intact = None if one.intact is None else Body.of(one.intact, one.intact_binding,
                                                         one.intact_axis)

        def offsets(body, length, bonded):         # two atoms may stand either way around
            return [np.mean([a.offset(slab, body.symbols[b], length, bonded=bonded)
                             for b in body.binding], axis=0) for a in self.anchors]
        m, first = len(self.anchors), sum(len(k.fragment.symbols) for k in self.kinds)
        held = offsets(fragment, one.bond_length_A, True)
        places, steps = np.arange(m)[:, None], np.zeros((m, 3))
        if one.denticity == 2:
            places, steps = self._pairs(one, fragment, held)
        return _Kind(one, fragment, intact, places, steps, held,
                     [] if intact is None else offsets(intact, one.intact_distance_A, False),
                     first)

    def _pairs(self, one: GCMCSpecies, body: Body, offsets: list) -> tuple:
        """The pairs of sites a kind reaches, each across every boundary it can."""
        parents = [a.parent for a in self.anchors]
        if len(body.binding) == 1:
            if None in parents:
                raise ValueError(f"{one.name}: one atom bridges two sites only where an "
                                 "atom holds each")
            length = np.linalg.norm(offsets, axis=1)
            wanted = one.pair_distance_A or BRIDGE_SPAN * float(length.mean())
            ends = self.x[parents]
        else:
            wanted = one.pair_distance_A or body.span_A
            base = np.array([np.zeros(3) if p is None else self.x[p] for p in parents])
            ends = base + offsets
        i, j, shift = neighbors_within(ends, wanted + one.pair_tol_A + 1e-9,
                                       cell=self.cell, pbc=self.pbc)
        turned = i > j
        i, j = np.where(turned, j, i), np.where(turned, i, j)
        shift = np.where(turned[:, None], -shift, shift)
        apart = np.linalg.norm(ends[j] + shift - ends[i], axis=1)
        good = (i != j) & (np.abs(apart - wanted) <= one.pair_tol_A)
        if len(body.binding) == 1:
            good &= apart < length[i] + length[j]
        good &= np.array([parents[a] is None or parents[a] != parents[b]
                          for a, b in zip(i, j)], bool)
        order = np.lexsort((*shift[good].T.round(6), j[good], i[good]))
        return np.column_stack([i, j])[good][order], shift[good][order]

    def slot(self, site: int, kind: int) -> slice:
        """The atoms kept for a fragment of ``kind`` whose first site is ``site``."""
        start = self.n_slab + site * self.slot_size + self.kinds[kind].first
        return slice(start, start + len(self.kinds[kind].fragment.symbols))

    def sites_of(self, kind: int, place: int) -> list:
        """The sites of a place, the first the one a molecule is filed under."""
        return self.kinds[kind].places[place].tolist()

    def free_places(self, kind: int) -> np.ndarray:
        """The numbers of the places of ``kind`` with nothing on their sites."""
        return np.flatnonzero(~self.taken[self.kinds[kind].places].any(axis=1))

    def held(self, kind: int | None = None) -> list:
        """The first sites of the molecules there, of one kind or of all."""
        return sorted(s for s, m in self.molecules.items() if kind is None or m.kind == kind)

    def counts(self) -> dict:
        """``{name: molecules}``."""
        kinds = [m.kind for m in self.molecules.values()]
        return {s.name: kinds.count(k) for k, s in enumerate(self.species)}

    def frame(self, kind: int, place: int, *, intact: bool = False) -> tuple:
        """``(center, axes, held_at)``: where the origin of a body goes, the rotation from
        its own axes to those of the place, and from that center to what holds it."""
        this = self.kinds[kind]
        body = this.intact if intact else this.fragment
        offsets = this.intact_offsets if intact else this.offsets
        sites = self.sites_of(kind, place)
        base = [np.zeros(3) if (p := self.anchors[s].parent) is None else self.x[p]
                for s in sites]
        if len(sites) == 1:
            return base[0] + offsets[sites[0]], self.anchors[sites[0]].axis, None
        base[1] = base[1] + this.steps[place]
        ends = [b + offsets[s] for b, s in zip(base, sites)]
        outward = sum(self.anchors[s].site.direction for s in sites)
        if len(body.binding) == 1:
            middle, along = 0.5 * (base[0] + base[1]), base[1] - base[0]
            length = 0.5 * sum(np.linalg.norm(offsets[s]) for s in sites)
            out = perpendicular_to(unit_vector(along), outward)
            middle = middle + math.sqrt(max(length**2 - along @ along / 4.0, 0.0)) * out
        else:
            middle, along = 0.5 * (ends[0] + ends[1]), ends[1] - ends[0]
            out = perpendicular_to(unit_vector(along), outward)
        along = unit_vector(along)
        held_at = np.array([e if self.anchors[s].parent is None else b
                            for e, b, s in zip(ends, base, sites)]) - middle
        return middle, np.array([along, np.cross(out, along), out]).T, held_at

    def turns(self, rng: np.random.Generator, kind: int, count: int,
              max_tilt_deg: float) -> np.ndarray:
        """``count`` orientations of a kind in the axes of its place."""
        this = self.kinds[kind]
        if this.species.denticity == 1:
            return random_turns(rng, count, max_tilt_deg)
        return random_pair_turns(rng, count, max_tilt_deg,
                                 spins=len(this.fragment.binding) == 1)

    def _without(self, sites: list) -> np.ndarray:
        """Which atoms exist when nothing is on ``sites`` and what they give up is gone."""
        there = self.there.copy()
        for s in sites:
            if s in self.molecules:
                there[self.slot(s, self.molecules[s].kind)] = False
            there[list(self.anchors[s].leaving)] = False
        return there

    def fits(self, kind: int, place: int, turns: np.ndarray, *,
             intact: bool = False) -> np.ndarray:
        """Which of ``turns`` leave room at a place, whatever is on its first site now."""
        body = self.kinds[kind].intact if intact else self.kinds[kind].fragment
        center, axes, held_at = self.frame(kind, place, intact=intact)
        sites = self.sites_of(kind, place)
        return self.around.fits(
            body, body.x @ (axes @ turns).transpose(0, 2, 1), center, self.x,
            self._without(sites), self.bonds_away[sites],
            self.intact_scale if intact else self.scale, held_at=held_at)

    def both_fit(self, kind: int, place: int, turns: np.ndarray) -> tuple:
        """``(the whole molecule fits, it and the fragment do)`` for each of ``turns``."""
        whole = (np.ones(len(turns), bool) if self.kinds[kind].intact is None
                 else self.fits(kind, place, turns, intact=True))
        both = whole.copy()
        if whole.any():
            both[whole] = self.fits(kind, place, turns[whole])
        return whole, both

    def group_fits(self, site: int) -> bool:
        """Whether what the sites of the molecule filed under ``site`` gave up has room
        among the other fragments."""
        molecule = self.molecules[site]
        there = self.there.copy()
        there[:self.n_slab] = False
        there[self.slot(site, molecule.kind)] = False
        for s in self.sites_of(molecule.kind, molecule.place):
            if s not in self.left:
                continue
            offsets, body = self.left[s]
            if not self.around.fits(
                    body, (offsets - offsets[0])[None],
                    self.x[self.anchors[s].parent] + offsets[0], self.x, there,
                    self.bonds_away[[s]], self.scale)[0]:
                return False
        return True

    def with_molecule(self, kind: int, place: int, turn: np.ndarray,
                      log_weight: float = 0.0) -> Trial:
        """The state with a molecule at a place, in place of one of its kind there."""
        x, there, sites = self.x.copy(), self.there.copy(), self.sites_of(kind, place)
        center, axes, _ = self.frame(kind, place)
        slot = self.slot(sites[0], kind)
        x[slot] = center + self.kinds[kind].fragment.x @ (axes @ turn).T
        there[slot] = True
        for s in sites:
            there[list(self.anchors[s].leaving)] = False
        return Trial(x, there, sites[0], Molecule(kind, place, turn), log_weight)

    def without_molecule(self, site: int, log_weight: float = 0.0) -> Trial:
        """The state without the molecule filed under ``site``, its sites as before."""
        x, there, molecule = self.x.copy(), self.there.copy(), self.molecules[site]
        there[self.slot(site, molecule.kind)] = False
        for s in self.sites_of(molecule.kind, molecule.place):
            if s in self.left:
                anchor = self.anchors[s]
                there[list(anchor.leaving)] = True
                x[list(anchor.leaving)] = self.x[anchor.parent] + self.left[s][0]
        return Trial(x, there, site, None, log_weight)

    def take(self, trial: Trial, x: np.ndarray | None = None) -> None:
        """Make ``trial`` the state, at the positions ``x`` when it was relaxed."""
        before = self.molecules.pop(trial.site, None)
        if before is not None:
            self.taken[self.sites_of(before.kind, before.place)] = False
        self.x, self.there = trial.x if x is None else x, trial.there
        now = trial.molecule
        if now is None:
            return
        sites = self.sites_of(now.kind, now.place)
        self.molecules[trial.site] = now
        self.taken[sites] = True
        away = self.kinds[now.kind].fragment.bonds_away
        self.bonds_away[:, self.slot(trial.site, now.kind)] = np.min([
            self.near[:, [self.anchors[s].held_by[0]]] + 1 + away for s in sites], axis=0)

    def structure(self, x: np.ndarray, there: np.ndarray) -> Atoms:
        """The atoms that exist, the constraints of the slab kept."""
        index = np.flatnonzero(there)
        out = self.full[index]
        out.set_positions(x[index], apply_constraint=False)
        return out

    def is_clear(self, site: int) -> bool:
        """Whether the molecule filed under ``site``, where its atoms are now, is as far
        from everything as the contact scale asks."""
        molecule = self.molecules[site]
        body = self.kinds[molecule.kind].fragment
        sites = self.sites_of(molecule.kind, molecule.place)
        x = self.x[self.slot(site, molecule.kind)]
        center, _, held_at = self.frame(molecule.kind, molecule.place)
        now = x[list(body.binding)].mean(axis=0)
        return bool(self.around.fits(
            body, (x - now)[None], now, self.x, self._without(sites), self.bonds_away[sites],
            self.scale * (1.0 - 1e-9),
            held_at=None if held_at is None else held_at + center - now)[0])


def _with_slots(slab, species: tuple, count: int):
    """A copy of ``slab`` with ``count`` times a fragment of each species behind it."""
    from ase import Atoms
    full = slab.copy()
    full.calc = None
    attach_roles(full, None)
    constraints = full.constraints
    full.set_constraint()
    symbols = [s for one in species for s in one.fragment.get_chemical_symbols()] * count
    full += Atoms(symbols, np.zeros((len(symbols), 3)))
    full.set_constraint(constraints)
    return full


def _fragment_roles(one: GCMCSpecies) -> StructureRoles:
    """The roles of a fragment's own atoms, one group for each piece."""
    symbols = dict(enumerate(one.fragment.get_chemical_symbols()))
    if one.role is AtomRole.PRECURSOR and len(symbols) > 1:
        center = binding_indices(one.binding, len(symbols))[0]
        return molecule_roles(symbols, molecule_bonds(one.fragment), center)
    return StructureRoles.from_atoms({one.role: symbols}, groups={"": symbols})


def _free_name(name: str, groups: dict) -> str:
    """``name-1``, or the first number that no group has, nor the parts of one."""
    k = 1
    while any(g == f"{name}-{k}" or g.startswith(f"{name}-{k}-") for g in groups):
        k += 1
    return f"{name}-{k}"


def _roles(layer: SurfaceLayer, slab, index: np.ndarray) -> StructureRoles:
    """The roles of the final structure: those the slab had, the fragments with theirs,
    the groups still free as reactive, and the rest of it the solid."""
    from ase.constraints import FixAtoms
    before = read_roles(slab)
    table = dict.fromkeys(range(layer.n_slab), AtomRole.SUBSTRATE)
    groups: dict = {}
    if before is not None:
        table |= before.by_atom
        groups = {n: set(some) for n, some in before.groups
                  if before.by_atom[some[0]] is not _GROUP}
    ours: dict = {}
    for site, anchor in enumerate(layer.anchors):
        parent = anchor.parent
        if parent is None:
            continue
        if layer.taken[site]:                       # part of the solid from now on
            for some in groups.values():
                some.discard(parent)
            table[parent] = AtomRole.SUBSTRATE
        elif table[parent] in (AtomRole.SUBSTRATE, _GROUP):
            table[parent] = AtomRole.SUBSTRATE
            ours.setdefault(parent, {parent}).update(anchor.leaving)
    held = {i for some in groups.values() for i in some}
    for parent, some in ours.items():
        if some & held:
            continue
        table |= dict.fromkeys(some, _GROUP)
        groups[f"site-{parent}"] = some
    own = [_fragment_roles(one) for one in layer.species]
    for site in layer.held():
        kind = layer.molecules[site].kind
        start = layer.slot(site, kind).start
        table |= {start + i: role for i, role in own[kind].atoms}
        name = _free_name(layer.species[kind].name, groups)
        for part, some in own[kind].groups:
            groups[f"{name}-{part}" if part else name] = {start + i for i in some}
    new = {int(old): k for k, old in enumerate(index)}
    by_role: dict = {}
    for i, role in table.items():
        if i in new:
            by_role.setdefault(role, []).append(new[i])
    frozen = {int(i) for c in slab.constraints if isinstance(c, FixAtoms) for i in c.index}
    frozen |= set() if before is None else before.frozen
    return StructureRoles.from_atoms(
        by_role, groups={n: [new[i] for i in some if i in new] for n, some in groups.items()
                         if any(i in new for i in some)},
        frozen=[new[i] for i in frozen if i in new])


def _renumbered(given, anchor, x: np.ndarray, new: dict) -> Any:
    """A site's record for the final structure."""
    if isinstance(given, ReactiveGroup):
        return replace(given, parent=new[given.parent], terminal=new[given.terminal],
                       rest=tuple(new[i] for i in given.rest))
    site = anchor.site
    if anchor.parent is None:
        return site
    position = x[anchor.leaving[0]] if anchor.leaving else site.position
    return replace(site, atom=new[anchor.parent], position=np.array(position))


def final_surface(layer: SurfaceLayer, slab: Atoms, sites: Sequence) -> tuple:
    """``(atoms, open_sites)``: the structure with its roles, and the records of the
    free ones of ``sites``, those the layer was made with, numbered as in it."""
    index = np.flatnonzero(layer.there)
    new = {int(old): k for k, old in enumerate(index)}
    atoms = layer.structure(layer.x, layer.there)
    attach_roles(atoms, _roles(layer, slab, index))
    return atoms, tuple(_renumbered(sites[s], layer.anchors[s], layer.x, new)
                        for s in np.flatnonzero(~layer.taken).tolist())


def contacts_verdict(layer: SurfaceLayer, identifier: str) -> Verdict:
    """Whether every fragment is as far from everything as the contact scale asks."""
    crowded = sum(not layer.is_clear(s) for s in layer.held())
    return Verdict(
        identifier, Severity.WARN if crowded else Severity.PASS,
        "fragments nearer to something than the contact scale" if crowded
        else "every fragment is clear of the rest", float(crowded), "none",
        blind_to="strain and attraction: only distances are looked at")


def bound_verdict(layer: SurfaceLayer, identifier: str) -> Verdict:
    """Whether every fragment, after relaxation, is still bound at each of its sites."""
    loose = 0
    for site in layer.held():
        molecule = layer.molecules[site]
        this, x = layer.kinds[molecule.kind], layer.x[layer.slot(site, molecule.kind)]
        for s in layer.sites_of(molecule.kind, molecule.place):
            parent = layer.anchors[s].parent
            if parent is None:
                continue
            loose += all(np.linalg.norm(minimum_image(
                x[atom] - layer.x[parent], layer.cell, layer.pbc)) > BOND_SCALE * max(
                    covalent_distance(layer.full[parent].symbol, this.fragment.symbols[atom]),
                    this.species.bond_length_A or 0.0) for atom in this.fragment.binding)
    return Verdict(
        identifier, Severity.FAIL if loose else Severity.PASS,
        "fragments came off their sites" if loose else "every fragment is on its site",
        float(loose), "none loose", blind_to="bonds broken inside a fragment")


def bonds_verdict(layer: SurfaceLayer, slab: Atoms, identifier: str) -> Verdict:
    """Whether relaxation left the bonds as they were meant: within each fragment, and of
    the inhibitors ``slab`` came with, none broken and none made."""
    index = np.flatnonzero(layer.there)
    symbols = [layer.full[int(i)].symbol for i in index]
    found = {tuple(sorted((int(index[i]), int(index[j])))) for i, j in bond_pairs(
        layer.x[index], symbols, layer.cell, layer.pbc)}
    changed = []

    def compare(name, atoms, meant, allowed=frozenset()):
        if {b for b in found if atoms & set(b) and not allowed & set(b)} ^ meant:
            changed.append(name)
    for site in layer.held():
        molecule = layer.molecules[site]
        slot, this = layer.slot(site, molecule.kind), layer.kinds[molecule.kind]
        parents = {i for s in layer.sites_of(molecule.kind, molecule.place)
                   for i in layer.anchors[s].held_by}
        compare(this.species.name, set(range(slot.start, slot.stop)),
                {tuple(sorted((slot.start + i, slot.start + j)))
                 for i, j in molecule_bonds(this.species.fragment)}, parents)
    roles = read_roles(slab)
    if roles is not None:
        before = {tuple(sorted(map(int, b))) for b in bond_pairs(
            slab.get_positions(), slab.get_chemical_symbols(), layer.cell, layer.pbc)}
        for name, some in roles.groups_of(AtomRole.INHIBITOR).items():
            if layer.there[list(some)].all():
                compare(name, set(some), {b for b in before if set(some) & set(b)})
    return Verdict(
        identifier, Severity.FAIL if changed else Severity.PASS,
        "molecules on the surface came apart or reacted" if changed
        else "every molecule kept its bonds", float(len(changed)), "none changed",
        ", ".join(sorted(set(changed))[:6]),
        blind_to="bonds of the solid, and changes that a longer relaxation would bring")
