"""Structures as the viewer shows and edits them, without the viewer.

    load_structure_payload    one frame of a file as plain data for JSON
    apply_structure_edit      one change of an ASE ``Atoms`` and its roles
    edit_payload              the same on plain data, and what it looks like then
    save_structure            back into a file, with everything the edit left alone
    path_below                a path a page gave, held inside the folder that is served
    replace_text              a file replaced in one step

A structure on its way through the viewer is an ``Atoms`` whose array
:data:`ORIGIN` says which atom of the file each one was, -1 for an added one.
So a save starts from the file again and keeps what the viewer never saw: tags,
charges, constraints, the other frames.  Energy and forces are kept only while no
atom moved, came or left.

The roles may be incomplete here: an atom without one is shown as
:data:`UNASSIGNED`.  A file keeps roles of all atoms or of none
(:func:`srxnkit.graphs.roles.attach_roles`), and :func:`save_structure` says so.
"""

from __future__ import annotations

import io
import os
import time
from collections.abc import Mapping, Sequence
from functools import lru_cache
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np

from ..graphs.bonds import covalent_distance, covalent_radius, molecule_bonds
from ..graphs.contacts import CONTACT_SCALE, contact_distance, contact_radius
from ..graphs.elements import HYDROGEN_BOND_ELEMENTS
from ..graphs.roles import (
    AtomRole,
    StructureRoles,
    attach_roles,
    infer_roles,
    read_roles,
)
from ..numerics import minimum_image, neighbors_within

if TYPE_CHECKING:
    from ase import Atoms

__all__ = [
    "EDITS",
    "ORIGIN",
    "STRUCTURE_SUFFIXES",
    "UNASSIGNED",
    "RequestError",
    "apply_structure_edit",
    "atoms_from_payload",
    "close_contacts",
    "edit_payload",
    "file_version",
    "frame_count",
    "load_structure_payload",
    "path_below",
    "read_frames",
    "replace_text",
    "save_structure",
    "structure_payload",
]

#: the role shown for an atom that has none
UNASSIGNED = "UNASSIGNED"
#: the array of an ``Atoms`` that says which atom of its file each one was
ORIGIN = "studio_origin"
#: the files taken for structures
STRUCTURE_SUFFIXES = (".extxyz", ".xyz", ".cif")
#: atoms nearer than this times the sum of their covalent radii are too close even for
#: a bond; triple bonds, metal nitrides among them, have 0.7 and more
OVERLAP_SCALE = 0.65
#: how many files have their number of frames remembered
MANY_FILES = 8192
#: seconds a file that another program has open is waited for
REPLACE_PATIENCE_S = 2.0
#: what :func:`apply_structure_edit` can do
EDITS = ("add_atom", "move_atoms", "delete_atoms", "assign_role", "infer_roles")


class RequestError(Exception):
    """A request that is not answered, with the HTTP status that says why."""

    def __init__(self, status: HTTPStatus, message: str):
        super().__init__(message)
        self.status = status


def path_below(root: Path, relative: str) -> Path:
    """``relative``, a path with ``/`` below ``root``, with its links followed.  One that
    is absolute, goes up, or ends outside is a :class:`RequestError` 403."""
    refused = RequestError(HTTPStatus.FORBIDDEN, f"{relative!r} is not below the folder")
    if not isinstance(relative, str) or not relative or "\0" in relative:
        raise RequestError(HTTPStatus.BAD_REQUEST, "a path is needed")
    # before the disk is asked: a name such as //host/share makes Windows log in there,
    # and one with a colon is a drive or a hidden stream of a file
    parts = relative.replace("\\", "/").split("/")
    if parts[0] == "" or ".." in parts or (os.name == "nt" and ":" in relative):
        raise refused
    root = root.resolve()
    try:
        path = (root / relative).resolve()
    except (OSError, RuntimeError):                      # a circle of links
        raise refused from None
    if not path.is_relative_to(root):
        raise refused
    return path


def _numbers(value: Any, what: str) -> np.ndarray:
    """Three finite numbers."""
    try:
        x = np.asarray(value, float)
    except (TypeError, ValueError):
        raise ValueError(f"{what} is three numbers, not {value!r}") from None
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError(f"{what} is three finite numbers, not {value!r}")
    return x


def _atom(value: Any, n_atoms: int) -> int:
    """One atom of ``n_atoms``."""
    whole = isinstance(value, (int, np.integer)) and not isinstance(value, bool)
    if not whole or not 0 <= value < n_atoms:
        raise ValueError(f"there is no atom {value!r}: they are numbered 0 to {n_atoms - 1}")
    return int(value)


def _role(value: Any) -> AtomRole | None:
    """A role by its name, in any case; ``None`` for :data:`UNASSIGNED`."""
    if value is None or str(value).upper() == UNASSIGNED:
        return None
    try:
        return AtomRole(str(value).lower())
    except ValueError:
        raise ValueError(f"no role {value!r}: one of "
                         f"{', '.join([*map(str, AtomRole), UNASSIGNED])}") from None


def _group(edit: Mapping) -> str | None:
    """The name of the group an edit puts atoms into, if any."""
    return str(edit["group"]) if edit.get("group") else None


def _chosen(edit: Mapping, atoms: Atoms, roles: StructureRoles) -> list:
    """The atoms an edit names: ``indices``, those of a ``role``, or of a ``group``
    (these two only where the edit does not set them)."""
    n = len(atoms)
    if "indices" in edit:
        if not isinstance(edit["indices"], (list, tuple, range)):
            raise ValueError("indices is a list of atoms")
        some = {_atom(i, n) for i in edit["indices"]}
    elif edit["action"] == "assign_role":
        raise ValueError("assign_role needs indices")
    elif "group" in edit:
        some = set(dict(roles.groups).get(str(edit["group"]), ()))
    elif "role" in edit:
        role = _role(edit["role"])
        some = set(roles.of(role)) if role else set(range(n)) - set(roles.by_atom)
    else:
        raise ValueError(f"{edit['action']} needs indices, a role or a group")
    if not some:
        raise ValueError("no atom is selected")
    return sorted(some)


def _with_role(roles: StructureRoles, some: Sequence[int], role: AtomRole | None,
               group: str | None = None) -> StructureRoles:
    """``roles`` with the atoms ``some`` given ``role``, and put into ``group``.

    A group that is given its new role as a whole stays one.  Atoms that are only
    part of one leave it when their role becomes another than that of the rest.
    """
    chosen, table = set(some), dict(roles.by_atom)
    for i in chosen:
        table.pop(i, None)
        if role is not None:
            table[i] = role
    if group is not None and role is None:
        raise ValueError("atoms without a role are in no group")
    groups = {}
    for name, members in roles.groups:
        inside = chosen & set(members)
        left = [i for i in members if i not in inside]
        if inside and (group is not None or role is None
                       or (left and table[left[0]] is not role)):
            members = left
        if members:
            groups[name] = list(members)
    if group is not None:
        groups[group] = sorted({*groups.get(group, ()), *chosen})
    by_role: dict = {}
    for i, r in table.items():
        by_role.setdefault(r, []).append(i)
    return StructureRoles.from_atoms(by_role, groups=groups, frozen=roles.frozen)


def _add_atom(atoms: Atoms, roles: StructureRoles, edit: Mapping) -> tuple:
    from ase import Atoms as Structure
    from ase.data import atomic_numbers
    symbol = str(edit.get("symbol"))
    if symbol not in atomic_numbers or symbol == "X":
        raise ValueError(f"no element {symbol!r}")
    if edit.get("relative_to") is not None:
        near = _atom(edit["relative_to"], len(atoms))
        x = atoms.positions[near] + _numbers(edit.get("offset_A", (0, 0, 0)), "offset_A")
    else:
        x = _numbers(edit.get("position_A"), "position_A")
    if len(atoms) and np.linalg.norm(atoms.positions - x, axis=1).min() < 0.01:
        raise ValueError("there is an atom at that place already")
    role, group = _role(edit.get("role")), _group(edit)
    new = Structure([symbol], [x])
    if ORIGIN in atoms.arrays:
        new.new_array(ORIGIN, np.array([-1]))
    atoms.extend(new)
    return atoms, _with_role(roles, [len(atoms) - 1], role, group)


def _move_atoms(atoms: Atoms, roles: StructureRoles, edit: Mapping) -> tuple:
    some = _chosen(edit, atoms, roles)
    if ("delta_A" in edit) == ("position_A" in edit):
        raise ValueError("move_atoms needs either delta_A or position_A")
    if "delta_A" in edit:
        shift = _numbers(edit["delta_A"], "delta_A")
    else:
        middle = atoms.positions[some].mean(axis=0)
        shift = _numbers(edit["position_A"], "position_A") - middle
    # not set_positions, which would hold back the atoms under a constraint
    atoms.positions[some] += shift
    return atoms, roles


def _delete_atoms(atoms: Atoms, roles: StructureRoles, edit: Mapping) -> tuple:
    gone = set(_chosen(edit, atoms, roles))
    kept = [i for i in range(len(atoms)) if i not in gone]
    if not kept:
        raise ValueError("a structure has at least one atom: not all can be deleted")
    return atoms[kept], roles.renumbered({old: new for new, old in enumerate(kept)})


def _assign_role(atoms: Atoms, roles: StructureRoles, edit: Mapping) -> tuple:
    some = _chosen(edit, atoms, roles)
    return atoms, _with_role(roles, some, _role(edit.get("role")), _group(edit))


def _infer_roles(atoms: Atoms, roles: StructureRoles, edit: Mapping) -> tuple:
    solid = edit.get("substrate")
    if solid is not None:
        solid = [_atom(i, len(atoms)) for i in solid]
    return atoms, infer_roles(atoms, substrate=solid)


def apply_structure_edit(atoms: Atoms, roles: StructureRoles | None,
                         edit: Mapping) -> tuple[Atoms, StructureRoles]:
    """``(atoms, roles)`` after one change; what is given stays as it is.

    ``edit["action"]`` is one of :data:`EDITS`:

    ``add_atom``      ``symbol``, and ``position_A`` or ``relative_to`` (an atom) with
                      ``offset_A``; ``role``, ``group``.  The new atom is the last.
    ``move_atoms``    by ``delta_A``, or with their middle to ``position_A``
    ``delete_atoms``  the atoms left are numbered from zero again, in the roles too
    ``assign_role``   ``indices``, ``role``, ``group``
    ``infer_roles``   a guess for every atom (:func:`srxnkit.graphs.roles.infer_roles`);
                      ``substrate``, the atoms of the solid, when they are known

    To move or delete, atoms are named by ``indices``, or all those of a ``role`` or a
    ``group``.  A request that makes no sense is a ``ValueError``.
    """
    action = edit.get("action")
    if action not in EDITS:
        raise ValueError(f"no edit {action!r}: one of {', '.join(EDITS)}")
    does = {"add_atom": _add_atom, "move_atoms": _move_atoms, "delete_atoms": _delete_atoms,
            "assign_role": _assign_role, "infer_roles": _infer_roles}[action]
    return does(atoms.copy(), roles or StructureRoles.from_atoms({}), edit)


def close_contacts(atoms: Atoms, bonds: set | None = None) -> list:
    """``[(i, j, distance_A, least_A), ...]``, the worst first: atoms nearer than
    :func:`srxnkit.graphs.contacts.contact_distance`, periodic images included.  Between
    an H on N, O or F and another of these it is that of a hydrogen bond.  Atoms that are
    bonded, or bonded to one common atom, may be as near as :data:`OVERLAP_SCALE` says."""
    if len(atoms) < 2:
        return []
    symbols = atoms.get_chemical_symbols()
    bonds = molecule_bonds(atoms) if bonds is None else bonds
    near: dict = {i: set() for i in range(len(atoms))}
    for i, j in bonds:
        near[i].add(j)
        near[j].add(i)
    radius = np.array([contact_radius(s) for s in symbols])
    x, cell = atoms.get_positions(), atoms.get_cell()[:]
    pbc = atoms.get_pbc() & (np.linalg.norm(cell, axis=1) > 1e-9)
    first, second, shift = neighbors_within(x, 2 * CONTACT_SCALE * radius.max(),
                                            cell=cell if pbc.any() else None, pbc=pbc)
    d = np.linalg.norm(x[second] - x[first] + shift, axis=1)
    candidates = np.flatnonzero((first != second)
                                & (d < CONTACT_SCALE * (radius[first] + radius[second])))

    def hydrogen_bond(h, other):
        return (symbols[h] == "H" and symbols[other] in HYDROGEN_BOND_ELEMENTS
                and any(symbols[k] in HYDROGEN_BOND_ELEMENTS for k in near[h]))

    found: dict = {}
    for k in candidates:
        i, j = sorted((int(first[k]), int(second[k])))
        if j in near[i] or near[i] & near[j]:
            least = OVERLAP_SCALE * covalent_distance(symbols[i], symbols[j])
        else:
            least = contact_distance(symbols[i], symbols[j], hydrogen_bond=(
                hydrogen_bond(i, j) or hydrogen_bond(j, i)))
        if d[k] < least and d[k] < found.get((i, j), (np.inf,))[0]:
            found[i, j] = (float(d[k]), least)
    return sorted(((i, j, *v) for (i, j), v in found.items()), key=lambda c: c[2] - c[3])


def _finite(value: Any) -> float | None:
    try:
        return float(value) if np.isfinite(float(value)) else None
    except (TypeError, ValueError):           # none, or no number
        return None


@lru_cache(maxsize=4)
def _energies_and_forces(path: Path, version: str) -> tuple:
    """:func:`_energy_and_force` of every frame, as two lists."""
    record = [_energy_and_force(a) for a in _frames(path, version)]
    return [e for e, _ in record], [f for _, f in record]


def _energy_and_force(atoms: Atoms) -> tuple:
    """``(energy_eV, fmax)`` that a file gave ``atoms``, each ``None`` where it did not;
    the largest force is over the atoms that may move.  The bands and saddles of srxnkit
    have the energy in ``info["energy_eV"]``."""
    results = getattr(atoms.calc, "results", {})
    energy = results.get("energy", atoms.info.get("energy_eV"))
    forces = results.get("forces")
    if forces is not None and len(forces):
        forces = np.array(forces, float)
        for constraint in atoms.constraints:
            constraint.adjust_forces(atoms, forces)
        forces = np.linalg.norm(forces, axis=1).max()
    return _finite(energy), _finite(forces)


def structure_payload(atoms: Atoms, roles: StructureRoles | None) -> dict:
    """``atoms`` as plain data for JSON: elements, places, cell, what each atom is for,
    bonds and contacts that are too close.  ``bond_shifts_A`` is what to add to the second
    atom of a bond to get the image that is bonded."""
    x, cell, pbc = atoms.get_positions(), atoms.get_cell()[:], atoms.get_pbc()
    if not np.isfinite(x).all():
        raise ValueError("a position is not finite")
    symbols = atoms.get_chemical_symbols()
    bonds = molecule_bonds(atoms)
    pairs = np.array(sorted(bonds), int).reshape(-1, 2)
    periodic = pbc & (np.linalg.norm(cell, axis=1) > 1e-9)
    apart = x[pairs[:, 1]] - x[pairs[:, 0]]
    shifts = minimum_image(apart, cell, periodic) - apart if len(pairs) else apart
    roles = roles or StructureRoles.from_atoms({})
    origin = atoms.arrays.get(ORIGIN, np.full(len(atoms), -1))
    return {
        "symbols": symbols, "positions_A": x.tolist(), "cell_A": cell.tolist(),
        "pbc": [bool(p) for p in pbc], "origin": [int(i) for i in origin],
        "radii_A": {s: covalent_radius(s) for s in sorted(set(symbols))},
        "roles": [str(roles.by_atom.get(i, UNASSIGNED)) for i in range(len(atoms))],
        "groups": {name: list(some) for name, some in roles.groups},
        "frozen": sorted(roles.frozen),
        "bonds": pairs.tolist(), "bond_shifts_A": np.round(shifts, 9).tolist(),
        "contacts": [dict(atoms=[i, j], distance_A=d, least_A=least)
                     for i, j, d, least in close_contacts(atoms, bonds)]}


def atoms_from_payload(payload: Mapping) -> tuple[Atoms, StructureRoles]:
    """The inverse of :func:`structure_payload`: ``(atoms, roles)``; bonds and contacts
    are not read, they follow from the rest."""
    from ase import Atoms as Structure
    from ase.data import atomic_numbers
    try:
        symbols, x = [str(s) for s in payload["symbols"]], np.array(payload["positions_A"], float)
        named = list(payload.get("roles") or [UNASSIGNED] * len(symbols))
        origin = np.array(payload.get("origin") or [-1] * len(symbols), int)
        cell = np.array(payload.get("cell_A") or np.zeros((3, 3)), float)
        pbc = [bool(p) for p in payload.get("pbc") or (False,) * 3]
        groups = {str(n): list(g) for n, g in (payload.get("groups") or {}).items()}
        frozen = list(payload.get("frozen") or ())
    except (KeyError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError(f"no structure: {error!r}") from None
    n = len(symbols)
    unknown = sorted({s for s in symbols if s not in atomic_numbers})
    if unknown:
        raise ValueError(f"no element {', '.join(unknown)}")
    if not n or x.shape != (n, 3) or len(named) != n or origin.shape != (n,):
        raise ValueError("symbols, positions_A, roles and origin have one entry for each atom")
    if not np.isfinite(x).all() or cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError("positions and the 3 x 3 cell are finite numbers")
    by_role: dict = {}
    for i, name in enumerate(named):
        role = _role(name)
        if role is not None:
            by_role.setdefault(role, []).append(i)
    for i in (*frozen, *(i for some in groups.values() for i in some)):
        _atom(i, n)
    atoms = Structure(symbols, x, cell=cell, pbc=pbc)
    atoms.new_array(ORIGIN, origin)
    return atoms, StructureRoles.from_atoms(by_role, groups=groups, frozen=frozen)


def edit_payload(payload: Mapping, edit: Mapping) -> dict:
    """:func:`apply_structure_edit` on plain data; bonds and contacts are found anew."""
    return structure_payload(*apply_structure_edit(*atoms_from_payload(payload), edit))


def file_version(path: str | Path) -> str:
    """What changes when the file does: its time and size, as text (the time has more
    digits than a number of JavaScript)."""
    stat = Path(path).stat()
    return f"{stat.st_mtime_ns}-{stat.st_size}"


@lru_cache(maxsize=4)
def _frames(path: Path, version: str) -> list:
    """All frames of a file; read again only when ``version`` is another."""
    from ase.io import read
    form = "cif" if path.suffix.lower() == ".cif" else "extxyz"
    return read(path, index=":", format=form)


def _all_frames(path: Path) -> list:
    """Every frame as it was read: not to be changed."""
    try:
        return _frames(path, file_version(path))
    except Exception as error:                # each format fails in its own way
        raise ValueError(f"{path.name} cannot be read: {error}") from error


def read_frames(path: str | Path) -> list:
    """A copy of every frame of a structure file, with its ``info`` and constraints and
    without its calculator."""
    return [atoms.copy() for atoms in _all_frames(Path(path))]


def _read_frame(path: Path, frame: int) -> tuple:
    """``(atoms, frames)``: a copy of one frame, its calculator with it, and all."""
    frames = _all_frames(path)
    if isinstance(frame, bool) or not isinstance(frame, int) or not 0 <= frame < len(frames):
        raise ValueError(f"no frame {frame!r}: {path.name} has {len(frames)}")
    atoms = frames[frame].copy()
    atoms.calc = frames[frame].calc
    return atoms, frames


def load_structure_payload(path: str | Path, frame: int = 0) -> dict:
    """One frame of a structure file as :func:`structure_payload`, with ``frame``,
    ``n_frames``, the energy and the largest force of every frame, and ``version``
    (:func:`file_version`).  Roles that do not fit the atoms are left out, and
    ``roles_problem`` says why."""
    path = Path(path)
    atoms, frames = _read_frame(path, frame)
    problem = ""
    try:
        roles = read_roles(atoms)
    except (TypeError, ValueError) as error:
        roles, problem = None, str(error)
    atoms.set_array(ORIGIN, np.arange(len(atoms)), int, ())
    version = file_version(path)
    energies, forces = _energies_and_forces(path, version)
    return {**structure_payload(atoms, roles), "frame": frame, "n_frames": len(frames),
            "energies_eV": energies, "fmax_eV_A": forces, "version": version,
            "roles_problem": problem}


def _blocks(text: str) -> list:
    """The frames of an extxyz file as they stand, each with its line ends."""
    lines = text.splitlines(keepends=True)
    blocks, at = [], 0
    while at < len(lines) and lines[at].strip():
        try:
            end = at + int(lines[at]) + 2
        except ValueError:
            raise ValueError(f"line {at + 1} is no number of atoms") from None
        if end > len(lines) or end < at + 2:
            raise ValueError("the last frame is cut off")
        blocks.append("".join(lines[at:end]))
        at = end
    if any(line.strip() for line in lines[at:]):
        raise ValueError(f"line {at + 1} is no number of atoms")
    return blocks


def frame_count(path: str | Path) -> int | None:
    """How many frames an xyz file has, without reading their atoms as numbers;
    ``None`` for another format or a file that is not whole."""
    path = Path(path)
    if path.suffix.lower() == ".cif":
        return None
    try:
        return _count(path, file_version(path))
    except OSError:
        return None


@lru_cache(maxsize=MANY_FILES)
def _count(path: Path, version: str) -> int | None:
    """The number of whole frames ``path`` had when it was of ``version``."""
    count = 0
    try:
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                if not line.strip():
                    break
                n = int(line)
                if n < 0 or sum(1 for _ in zip(range(n + 1), lines)) < n + 1:
                    return None
                count += 1
    except (OSError, ValueError):
        return None
    return count


def _edited(source: Atoms, atoms: Atoms, roles: StructureRoles) -> Atoms:
    """``source`` with the atoms, places and roles of the edited ``atoms``."""
    origin = atoms.arrays[ORIGIN]
    kept = [int(i) for i in origin if i >= 0]
    n = len(kept)
    if (kept != sorted(set(kept)) or (origin[n:] >= 0).any()
            or (kept and kept[-1] >= len(source))
            or [source[i].symbol for i in kept] != atoms.get_chemical_symbols()[:n]):
        raise ValueError("this is no edit of the frame in the file: load it again")
    x = atoms.get_positions()
    if n == len(source) == len(atoms) and np.abs(x - source.positions).max() < 1e-7:
        out = source                                    # only roles changed
    else:
        out = source[kept]
        if len(atoms) > n:
            out.extend(atoms[n:])
        out.arrays.pop(ORIGIN, None)
        out.positions[:] = x
        out.calc = None
        out.info = dict(source.info)
        for stale in ("energy", "energy_eV", "free_energy", "stress", "virial"):
            out.info.pop(stale, None)
        for stale in ("forces", "energies", "stresses"):
            out.arrays.pop(stale, None)
    if roles.atoms:
        bare = [i for i in range(len(out)) if i not in roles.by_atom]
        if bare:
            raise ValueError(f"{len(bare)} atoms have no role, {bare[:6]} among them: a file "
                             "keeps roles of all atoms or of none")
        return attach_roles(out, roles)
    return attach_roles(out, None)


def replace_text(path: Path, text: str) -> None:
    """Replace ``path`` in one step: a reader sees the old file or the new one.  Windows
    refuses while another program has the file open, as a virus scanner does for a moment:
    it is tried for :data:`REPLACE_PATIENCE_S`."""
    temporary = path.with_name(f".{path.stem}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="") as file:
            file.write(text)
        if path.exists():
            temporary.chmod(path.stat().st_mode & 0o777)
        until = time.monotonic() + REPLACE_PATIENCE_S
        while True:
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if time.monotonic() > until:
                    raise
                time.sleep(0.02)
    finally:
        temporary.unlink(missing_ok=True)


def save_structure(source: str | Path, frame: int, atoms: Atoms,
                   roles: StructureRoles | None, target: str | Path | None = None) -> Path:
    """Write the edited ``atoms`` with ``roles`` in place of ``frame`` of ``source``, into
    ``target`` (default: ``source`` itself), an ``.extxyz`` file; its path.

    ``atoms`` carry :data:`ORIGIN`, as :func:`atoms_from_payload` gives them.  The other
    frames of an extxyz file are copied as they stand, letter by letter.
    """
    from ase.io import write
    source = Path(source)
    target = source if target is None else Path(target)
    if target.suffix.lower() != ".extxyz":
        raise ValueError(f"{target.name}: only an .extxyz file keeps roles, cell and frames; "
                         "save as one")
    before, frames = _read_frame(source, frame)
    new = _edited(before, atoms, roles or StructureRoles.from_atoms({}))
    text = io.StringIO()
    if source.suffix.lower() == ".cif":
        write(text, [new if k == frame else a for k, a in enumerate(frames)], format="extxyz")
        replace_text(target, text.getvalue())
        return target
    write(text, new, format="extxyz")
    with source.open(encoding="utf-8", newline="") as file:
        blocks = _blocks(file.read())
    if len(blocks) != len(frames):
        raise ValueError(f"{source.name}: {len(blocks)} frames by their lines, "
                         f"{len(frames)} read")
    blocks[frame] = text.getvalue()
    replace_text(target, "".join(blocks))
    return target
