"""Can a result be trusted: the checks on minima, saddles, paths and vibrational
modes, and the record of how each number was made.

    verdicts           the answer of a check: its severity, what it measured and
                       what it does not see; the report a result carries
    transition_checks  is it a minimum, a first-order saddle, the right one: the
                       order of a stationary point, what it connects, a band's
                       shape
    modes              vibrational modes from a Hessian measured by finite
                       displacement, partial or full; participation, overlap
    mode_reduction     the displacements a symmetric structure needs, and the
                       Hessian columns rebuilt from them
    mode_checks        the verdicts on a completed set of modes
    provenance         code version, settings and inputs that produced a number
    records            file names and JSON records that keep their history
"""

from __future__ import annotations

from . import (
    mode_checks,
    mode_reduction,
    modes,
    provenance,
    records,
    transition_checks,
    verdicts,
)

__all__ = ["mode_checks", "mode_reduction", "modes", "provenance", "records",
           "transition_checks", "verdicts"]
