"""What a result is judged by, gathered apart from it.

    verdicts     a check's answer, its severity and what it is blind to; the
                 report a result carries
    transitions  is it a minimum, a first-order saddle, the right one: the
                 order of a stationary point, its connection, a band's shape
    modes        vibrational modes from a Hessian measured by finite
                 displacement, partial or full; participation, overlap
    reduction    the displacements a symmetric structure needs, and the
                 Hessian columns rebuilt from them
    mode_checks  the verdicts on a completed set of modes
    provenance   the record of what produced a number
    files        file names and JSON records that keep their history
"""

from __future__ import annotations

from . import files, mode_checks, modes, provenance, reduction, transitions, verdicts

__all__ = ["files", "mode_checks", "modes", "provenance", "reduction",
           "transitions", "verdicts"]
