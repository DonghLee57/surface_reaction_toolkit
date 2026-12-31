"""Surface states: a slab cut from its crystal, the places a molecule binds on
it, the molecule placed there in every symmetry-distinct arrangement, and the
relaxed states read back.

    slabs              :func:`generate_slabs`: every distinct termination of a
                       plane of a crystal, its composition, symmetry, polarity
    sites              one record for a place something binds, made from any
                       of the three kinds below
    adsorption_sites   top, bridge and hollow sites of any slab, grouped into
                       orbits by the slab's layer operations
    dangling_bonds     missing bonds of a covalent surface, the directions
                       they point, their orbits, and capping atoms along them
    functional_groups  reactive groups of a surface (silanols, amines, ...),
                       their clearance and density
    placement          the sites of a slab; a molecule placed on one along the
                       site's direction, moved clear of the surface
    orientations       binding atom, tilt, azimuth, spin; the site's own
                       operations; one start per distinct arrangement
    starts             every distinct conformer, binding atom and orientation
                       on one site of every orbit
    approach           :func:`approach_profile`: whether a species comes to the
                       surface without a barrier
    candidates         :func:`adsorption_candidates`: those starts before
                       anything is relaxed, named by where they point, with
                       how many arrangements of the cell each stands for
    diffusion          :func:`diffusion_moves`: the distinct hops and exchanges
                       between sites, with their number of equivalent ways
    dissociated        :func:`dissociated_candidates`: a molecule adsorbed in
                       pieces, every distinct placement with its multiplicity
    bidentate          :func:`bidentate_candidates`: a molecule held by two of
                       its atoms, on every pair of sites they reach
    coverage           :func:`coverage_candidates`: several adsorbates in one
                       cell, every distinct arrangement with its multiplicity
    blocking           :func:`evaluate_precursor_blocking`: which of the sites
                       left a precursor can still reach
    steric_fit         does a rigid molecule fit on a site beside what is there
    sterics            the room a molecule takes (its shadow, how near two of them
                       come) and the room a place has (buried volume, open angle)
    site_statistics    :func:`site_spacing`: density and spacing of sites
    coordination       :func:`coordination_numbers`: of atoms and sites, plain
                       and generalized
    slab_size          :func:`scan_slab_size`, :func:`smallest_converged`: how
                       thick and wide a slab must be for a converged
                       adsorption energy, the vacuum against the cutoff
    relaxation         :func:`relax_candidates`: candidates relaxed to true
                       minima (:mod:`srxnkit.atoms`), read back and merged
                       when one minimum
    readback           a relaxed adsorbate's contacts, its geometry on the
                       site it ended on, and whether it repeats a state
    figures            :func:`plot_sites`, :func:`plot_candidates`,
                       :func:`plot_structures` (matplotlib, the ``plot`` extra)

ASE is imported lazily and is needed only to call these.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..loading import on_demand

if TYPE_CHECKING:
    from . import (
        adsorption_sites,
        approach,
        bidentate,
        blocking,
        candidates,
        coordination,
        coverage,
        dangling_bonds,
        diffusion,
        dissociated,
        figures,
        functional_groups,
        orientations,
        placement,
        readback,
        relaxation,
        site_statistics,
        sites,
        slab_size,
        slabs,
        starts,
        steric_fit,
        sterics,
    )
    from .adsorption_sites import AdsorptionSite, find_adsorption_sites, site_orbits
    from .approach import ApproachProfile, approach_profile
    from .bidentate import (
        BidentateCandidate,
        BidentateCandidates,
        bidentate_candidates,
        donor_pairs,
        place_bidentate,
    )
    from .blocking import (
        BlockingReport,
        SiteBlockingStatus,
        evaluate_precursor_blocking,
    )
    from .candidates import (
        AdsorptionCandidate,
        AdsorptionCandidates,
        adsorption_candidates,
        write_candidates,
    )
    from .coordination import CoordinationNumbers, coordination_numbers
    from .coverage import CoverageCandidate, CoverageCandidates, coverage_candidates
    from .dangling_bonds import DanglingBond, find_dangling_bonds, passivate
    from .diffusion import DiffusionMove, diffusion_moves
    from .dissociated import (
        DissociatedCandidate,
        DissociatedCandidates,
        dissociated_candidates,
    )
    from .figures import plot_candidates, plot_sites, plot_structures
    from .functional_groups import ReactiveGroup, find_groups, find_ligands
    from .placement import nearest_site, place_molecule, slab_sites
    from .relaxation import (
        CandidateSet,
        RelaxedCandidate,
        relax_candidates,
        write_relaxed,
    )
    from .site_statistics import SiteSpacing, site_spacing
    from .sites import Site, as_site, as_sites
    from .slab_size import (
        carry_adsorbate,
        scan_slab_size,
        smallest_converged,
        vacuum_gap,
    )
    from .slabs import SlabTermination, generate_slabs
    from .sterics import (
        ApproachConeResult,
        BuriedVolumeResult,
        ExclusionRadiusMetrics,
        FootprintMetrics,
        adsorption_footprint,
        approach_solid_angle,
        buried_volume,
        exposed_atoms,
        mean_projected_area,
        pairwise_exclusion_radius,
    )

__getattr__, __dir__ = on_demand(__name__, {
    "adsorption_sites": ("AdsorptionSite", "find_adsorption_sites", "site_orbits"),
    "approach": ("ApproachProfile", "approach_profile"),
    "bidentate": ("BidentateCandidate", "BidentateCandidates", "bidentate_candidates",
                  "donor_pairs", "place_bidentate"),
    "blocking": ("BlockingReport", "SiteBlockingStatus", "evaluate_precursor_blocking"),
    "candidates": ("AdsorptionCandidate", "AdsorptionCandidates",
                   "adsorption_candidates", "write_candidates"),
    "coordination": ("CoordinationNumbers", "coordination_numbers"),
    "coverage": ("CoverageCandidate", "CoverageCandidates", "coverage_candidates"),
    "dangling_bonds": ("DanglingBond", "find_dangling_bonds", "passivate"),
    "diffusion": ("DiffusionMove", "diffusion_moves"),
    "dissociated": ("DissociatedCandidate", "DissociatedCandidates",
                    "dissociated_candidates"),
    "figures": ("plot_candidates", "plot_sites", "plot_structures"),
    "functional_groups": ("ReactiveGroup", "find_groups", "find_ligands"),
    "orientations": (),
    "placement": ("nearest_site", "place_molecule", "slab_sites"),
    "readback": (),
    "relaxation": ("CandidateSet", "RelaxedCandidate", "relax_candidates", "write_relaxed"),
    "site_statistics": ("SiteSpacing", "site_spacing"),
    "sites": ("Site", "as_site", "as_sites"),
    "slab_size": ("carry_adsorbate", "scan_slab_size", "smallest_converged",
                  "vacuum_gap"),
    "slabs": ("SlabTermination", "generate_slabs"),
    "starts": (),
    "steric_fit": (),
    "sterics": ("ApproachConeResult", "BuriedVolumeResult", "ExclusionRadiusMetrics", "FootprintMetrics", "adsorption_footprint", "approach_solid_angle", "buried_volume", "exposed_atoms", "mean_projected_area", "pairwise_exclusion_radius"),
})

__all__ = [
    "AdsorptionCandidate",
    "AdsorptionCandidates",
    "AdsorptionSite",
    "ApproachConeResult",
    "ApproachProfile",
    "BidentateCandidate",
    "BidentateCandidates",
    "BlockingReport",
    "BuriedVolumeResult",
    "CandidateSet",
    "CoordinationNumbers",
    "CoverageCandidate",
    "CoverageCandidates",
    "DanglingBond",
    "DiffusionMove",
    "DissociatedCandidate",
    "DissociatedCandidates",
    "ExclusionRadiusMetrics",
    "FootprintMetrics",
    "ReactiveGroup",
    "RelaxedCandidate",
    "Site",
    "SiteBlockingStatus",
    "SiteSpacing",
    "SlabTermination",
    "adsorption_candidates",
    "adsorption_footprint",
    "adsorption_sites",
    "approach",
    "approach_profile",
    "approach_solid_angle",
    "as_site",
    "as_sites",
    "bidentate",
    "bidentate_candidates",
    "blocking",
    "buried_volume",
    "candidates",
    "carry_adsorbate",
    "coordination",
    "coordination_numbers",
    "coverage",
    "coverage_candidates",
    "dangling_bonds",
    "diffusion",
    "diffusion_moves",
    "dissociated",
    "dissociated_candidates",
    "donor_pairs",
    "evaluate_precursor_blocking",
    "exposed_atoms",
    "figures",
    "find_adsorption_sites",
    "find_dangling_bonds",
    "find_groups",
    "find_ligands",
    "functional_groups",
    "generate_slabs",
    "mean_projected_area",
    "nearest_site",
    "orientations",
    "pairwise_exclusion_radius",
    "passivate",
    "place_bidentate",
    "place_molecule",
    "placement",
    "plot_candidates",
    "plot_sites",
    "plot_structures",
    "readback",
    "relax_candidates",
    "relaxation",
    "scan_slab_size",
    "site_orbits",
    "site_spacing",
    "site_statistics",
    "sites",
    "slab_sites",
    "slab_size",
    "slabs",
    "smallest_converged",
    "starts",
    "steric_fit",
    "sterics",
    "vacuum_gap",
    "write_candidates",
    "write_relaxed",
]
