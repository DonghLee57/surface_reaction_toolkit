"""Paths between minima: bands, strings and the connection database.

Pure, like :mod:`srxnkit.saddles`: every path takes an *objective* -- a
function of a flat coordinate vector ``x`` (A) returning ``(energy eV,
forces eV/A)`` -- and never an atoms object, a calculator or a file.  Where a
band starts needs no objective, only symbols, positions and bonds.

    ligand_motion  the images between two ends, with ligands going around their
               metal instead of through it; the numbering of the ends
               (ligand_numbering), the ways a ligand may take (ligand_ways) and
               what images do to the atoms (image_checks) are beside it
    neb        the nudged elastic band with the improved tangent and a
               climbing image, and the energy profile along it
    strings    freezing- and growing-string paths grown from both
               endpoints: a start for the band that bends into the valley
               as it is built
    connection the database of minima and saddles between two endpoints,
               the next pair to join (missing-connection Dijkstra) and the
               chain with the lowest highest saddle
    saddle_from_band  from a band to the saddle that joins its ends: bands
               refined where a bond jumps, searches restarted when they
               stall, descents carried past shelves

The minimizers, saddle searches and result records they build on are
:mod:`srxnkit.saddles`; judgments about the results -- does a saddle connect
the endpoints, did the band resolve its maximum -- are
:mod:`srxnkit.validation.transition_checks`.
"""

from __future__ import annotations

from . import connection, ligand_motion, neb, saddle_from_band, strings
from .connection import ConnectedPath, ConnectionGraph
from .ligand_motion import ImageReport, image_report, ligand_images, match_ligands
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
    "ImageReport",
    "NEBSettings",
    "StringSettings",
    "band_maxima",
    "connection",
    "energy_profile",
    "image_report",
    "ligand_images",
    "ligand_motion",
    "match_ligands",
    "neb",
    "nudged_elastic_band",
    "saddle_from_band",
    "spline_maximum",
    "string_path",
    "strings",
]
