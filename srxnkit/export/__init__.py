"""Files for other programs, from what the layers below computed.

    msdep_handoff   steps with their energies, modes and checks, and the room of surface
                    species, as one JSON file for a kinetics code
    transition_store  the transitions that searches found, in a folder that only grows
    measured_transition  one transition computed, with or without a guessed saddle, as such a
                    record
    event_catalog   the trusted ones of a store as such a file
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..loading import on_demand

if TYPE_CHECKING:
    from . import event_catalog, measured_transition, msdep_handoff, transition_store
    from .event_catalog import write_event_catalog
    from .measured_transition import (
        measure_approach,
        measure_network,
        measure_transition,
    )
    from .msdep_handoff import build_handoff, validate_handoff, write_handoff
    from .transition_store import TransitionStore

__getattr__, __dir__ = on_demand(__name__, {
    "msdep_handoff": ("build_handoff", "validate_handoff", "write_handoff"),
    "measured_transition": ("measure_approach", "measure_network", "measure_transition"),
    "event_catalog": ("write_event_catalog",),
    "transition_store": ("TransitionStore",)})

__all__ = ["TransitionStore", "build_handoff", "event_catalog",
           "measure_approach", "measure_network", "measure_transition", "measured_transition", "msdep_handoff",
           "transition_store", "validate_handoff", "write_event_catalog", "write_handoff"]
