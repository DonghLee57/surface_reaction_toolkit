"""Files for other programs, from what the layers below computed.

    msdep_handoff   steps with their energies, modes and checks, and the room of surface
                    species, as one JSON file for a kinetics code
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..loading import on_demand

if TYPE_CHECKING:
    from . import msdep_handoff
    from .msdep_handoff import build_handoff, validate_handoff, write_handoff

__getattr__, __dir__ = on_demand(__name__, {
    "msdep_handoff": ("build_handoff", "validate_handoff", "write_handoff")})

__all__ = ["build_handoff", "msdep_handoff", "validate_handoff", "write_handoff"]
