"""Minimum energy paths between two minima: the nudged elastic band with a
climbing image, freezing and growing strings, connected paths through
intermediates.

    saddle_from_band  from a band to the saddle that joins its ends: bands
                      refined where a bond jumps, searches restarted when
                      they stall, descents carried past shelves
"""

from __future__ import annotations

from . import saddle_from_band

__all__ = ["saddle_from_band"]
