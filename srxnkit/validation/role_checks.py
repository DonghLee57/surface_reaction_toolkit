"""Did the atoms that should not react keep their bonds.

Plain data: bonds as pairs, and what each atom is there for by name, as
:class:`srxnkit.graphs.roles.StructureRoles` or a mapping.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from .verdicts import Severity, Verdict

if TYPE_CHECKING:
    from typing import Any

__all__ = ["inhibitor_intact", "role_integrity"]

#: what keeps its bonds in a reaction, by name
KEEPS_ITS_BONDS = ("substrate", "inhibitor", "spectator")


def _pairs(bonds) -> set:
    return {(min(int(i), int(j)), max(int(i), int(j))) for i, j in bonds}


def role_integrity(roles: Any, before: Iterable, after: Iterable, *,
                   symbols: Mapping | list | None = None,
                   protected: Iterable = KEEPS_ITS_BONDS,
                   verdict_id: str = "roles.integrity") -> Verdict:
    """``FAIL`` when a bond of a ``protected`` atom was broken or formed from
    ``before`` to ``after``, a relaxation or a reaction; the bonds are named.

    ``roles`` -- a :class:`~srxnkit.graphs.roles.StructureRoles`, or ``{atom:
    role}``; ``symbols`` -- elements by atom, for the names.
    """
    table = getattr(roles, "by_atom", roles)
    wanted = {str(getattr(r, "value", r)) for r in protected}
    kept = {i for i, r in table.items() if str(getattr(r, "value", r)) in wanted}
    what = " and ".join(sorted(wanted))
    if not kept:
        return Verdict(verdict_id, Severity.INFO, f"no atom is {what}", None,
                       "an atom that should keep its bonds",
                       blind_to="everything: nothing was checked")
    before, after = _pairs(before), _pairs(after)

    def named(bonds):
        def name(i):
            return f"{'' if symbols is None else symbols[i]}{i}"
        return ", ".join(f"{name(i)}-{name(j)}" for i, j in sorted(bonds))

    broken = {b for b in before - after if kept & set(b)}
    formed = {b for b in after - before if kept & set(b)}
    return Verdict(
        verdict_id, Severity.FAIL if broken or formed else Severity.PASS,
        f"{what} keep their bonds" if not broken | formed else
        f"{what} changed bonds", float(len(broken) + len(formed)),
        "no bond broken or formed",
        "; ".join(f"{word}: {named(some)}" for word, some in
                  (("broken", broken), ("formed", formed)) if some),
        interpretation="" if not broken | formed else
        "What was to stay out of the reaction took part in it: the structure is another "
        "product, or its atoms were given the wrong roles.",
        blind_to="a change of place or shape that keeps every bond")


def inhibitor_intact(roles: Any, before: Iterable, after: Iterable, *,
                     symbols: Mapping | list | None = None) -> Verdict:
    """:func:`role_integrity` of the inhibitor alone."""
    return role_integrity(roles, before, after, symbols=symbols, protected=("inhibitor",),
                          verdict_id="roles.inhibitor_intact")
