"""Files for other programs, from what the layers below computed.  Nothing here computes an energy.

    msdep_handoff   steps with their energies, modes and checks, and the room of surface
                    species, as one JSON file for a kinetics code
    event_catalog   the trusted transitions of a :class:`~srxnkit.networks.TransitionStore` as
                    such a file
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..loading import on_demand

if TYPE_CHECKING:
    from . import event_catalog, msdep_handoff
    from .event_catalog import write_event_catalog
    from .msdep_handoff import build_handoff, validate_handoff, write_handoff

__getattr__, __dir__ = on_demand(__name__, {
    "msdep_handoff": ("build_handoff", "validate_handoff", "write_handoff"),
    "event_catalog": ("write_event_catalog",)})

__all__ = ["build_handoff", "event_catalog", "msdep_handoff", "validate_handoff",
           "write_event_catalog", "write_handoff"]
