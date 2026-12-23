"""Paths between minima: bands, strings and the connection database.

Pure, like :mod:`srxnkit.saddles`: every path takes an *objective* -- a
function of a flat coordinate vector ``x`` (A) returning ``(energy eV,
forces eV/A)`` -- and never an atoms object, a calculator or a file.

    neb        the nudged elastic band with the improved tangent and a
               climbing image, and the energy profile along it
    strings    freezing- and growing-string paths grown from both
               endpoints: a start for the band that bends into the valley
               as it is built
    connection the database of minima and saddles between two endpoints,
               the next pair to join (missing-connection Dijkstra) and the
               chain with the lowest highest saddle

The minimizers, saddle searches and result records they build on are
:mod:`srxnkit.saddles`; judgments about the results -- does a saddle connect
the endpoints, did the band resolve its maximum -- are
:mod:`srxnkit.evidence.transitions`.
"""

from __future__ import annotations

from . import connection, neb, strings
from .connection import ConnectedPath, ConnectionGraph
from .neb import (
    NEBSettings,
    band_maxima,
    energy_profile,
    nudged_elastic_band,
    spline_maximum,
)
from .strings import StringSettings, string_path

__all__ = [
    "ConnectedPath",
    "ConnectionGraph",
    "NEBSettings",
    "StringSettings",
    "band_maxima",
    "connection",
    "energy_profile",
    "neb",
    "nudged_elastic_band",
    "spline_maximum",
    "string_path",
    "strings",
]
