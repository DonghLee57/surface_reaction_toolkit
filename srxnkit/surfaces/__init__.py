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
    candidates         :func:`adsorption_candidates`: those starts before
                       anything is relaxed, named by where they point, with
                       how many arrangements of the cell each stands for
    dissociated        :func:`dissociated_candidates`: a molecule adsorbed in
                       pieces, every distinct placement with its multiplicity
    bidentate          :func:`bidentate_candidates`: a molecule held by two of
                       its atoms, on every pair of sites they reach
    coverage           :func:`coverage_candidates`: several adsorbates in one
                       cell, every distinct arrangement with its multiplicity
    gcmc               :func:`run_off_lattice_gcmc`: how many molecules of an
                       inhibitor find room at a chemical potential
    kmc                :func:`run_off_lattice_kmc`: how fast molecules cover it,
                       at rates the caller gives
    gcmc_moves         the surface, its sites and the molecules on them, for both
    deposition         :func:`run_deposition_cycles`: pulse after pulse, with what
                       has grown after each cycle; :func:`selectivity`
    blocking           :func:`evaluate_precursor_blocking`: which of the sites
                       left a precursor can still reach
    steric_fit         does a rigid molecule fit on a site beside what is there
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
        bidentate,
        blocking,
        candidates,
        coordination,
        coverage,
        dangling_bonds,
        deposition,
        dissociated,
        figures,
        functional_groups,
        gcmc,
        gcmc_moves,
        kmc,
        orientations,
        placement,
        readback,
        relaxation,
        sites,
        slab_size,
        slabs,
        starts,
        steric_fit,
    )
    from .adsorption_sites import AdsorptionSite, find_adsorption_sites, site_orbits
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
    from .deposition import (
        CycleMetrics,
        DepositionResult,
        DepositionSettings,
        PulseSpec,
        run_deposition_cycles,
        selectivity,
    )
    from .dissociated import (
        DissociatedCandidate,
        DissociatedCandidates,
        dissociated_candidates,
    )
    from .figures import plot_candidates, plot_sites, plot_structures
    from .functional_groups import ReactiveGroup, find_groups, find_ligands
    from .gcmc import (
        GCMCResult,
        GCMCSettings,
        GCMCSpecies,
        SpeciesCoverage,
        run_off_lattice_gcmc,
    )
    from .kmc import KMCResult, KMCSettings, KMCState, run_off_lattice_kmc
    from .placement import nearest_site, place_molecule, slab_sites
    from .relaxation import (
        CandidateSet,
        RelaxedCandidate,
        relax_candidates,
        write_relaxed,
    )
    from .sites import Site, as_site, as_sites
    from .slab_size import (
        carry_adsorbate,
        scan_slab_size,
        smallest_converged,
        vacuum_gap,
    )
    from .slabs import SlabTermination, generate_slabs

__getattr__, __dir__ = on_demand(__name__, {
    "adsorption_sites": ("AdsorptionSite", "find_adsorption_sites", "site_orbits"),
    "bidentate": ("BidentateCandidate", "BidentateCandidates", "bidentate_candidates",
                  "donor_pairs", "place_bidentate"),
    "blocking": ("BlockingReport", "SiteBlockingStatus", "evaluate_precursor_blocking"),
    "candidates": ("AdsorptionCandidate", "AdsorptionCandidates",
                   "adsorption_candidates", "write_candidates"),
    "coordination": ("CoordinationNumbers", "coordination_numbers"),
    "coverage": ("CoverageCandidate", "CoverageCandidates", "coverage_candidates"),
    "dangling_bonds": ("DanglingBond", "find_dangling_bonds", "passivate"),
    "deposition": ("CycleMetrics", "DepositionResult", "DepositionSettings", "PulseSpec",
                   "run_deposition_cycles", "selectivity"),
    "dissociated": ("DissociatedCandidate", "DissociatedCandidates",
                    "dissociated_candidates"),
    "figures": ("plot_candidates", "plot_sites", "plot_structures"),
    "functional_groups": ("ReactiveGroup", "find_groups", "find_ligands"),
    "gcmc": ("GCMCResult", "GCMCSettings", "GCMCSpecies", "SpeciesCoverage",
             "run_off_lattice_gcmc"),
    "gcmc_moves": (),
    "kmc": ("KMCResult", "KMCSettings", "KMCState", "run_off_lattice_kmc"),
    "orientations": (),
    "placement": ("nearest_site", "place_molecule", "slab_sites"),
    "readback": (),
    "relaxation": ("CandidateSet", "RelaxedCandidate", "relax_candidates", "write_relaxed"),
    "sites": ("Site", "as_site", "as_sites"),
    "slab_size": ("carry_adsorbate", "scan_slab_size", "smallest_converged",
                  "vacuum_gap"),
    "slabs": ("SlabTermination", "generate_slabs"),
    "starts": (),
    "steric_fit": (),
})

__all__ = [
    "AdsorptionCandidate",
    "AdsorptionCandidates",
    "AdsorptionSite",
    "BidentateCandidate",
    "BidentateCandidates",
    "BlockingReport",
    "CandidateSet",
    "CoordinationNumbers",
    "CoverageCandidate",
    "CoverageCandidates",
    "CycleMetrics",
    "DanglingBond",
    "DepositionResult",
    "DepositionSettings",
    "DissociatedCandidate",
    "DissociatedCandidates",
    "GCMCResult",
    "GCMCSettings",
    "GCMCSpecies",
    "KMCResult",
    "KMCSettings",
    "KMCState",
    "PulseSpec",
    "ReactiveGroup",
    "RelaxedCandidate",
    "Site",
    "SiteBlockingStatus",
    "SlabTermination",
    "SpeciesCoverage",
    "adsorption_candidates",
    "adsorption_sites",
    "as_site",
    "as_sites",
    "bidentate",
    "bidentate_candidates",
    "blocking",
    "candidates",
    "carry_adsorbate",
    "coordination",
    "coordination_numbers",
    "coverage",
    "coverage_candidates",
    "dangling_bonds",
    "deposition",
    "dissociated",
    "dissociated_candidates",
    "donor_pairs",
    "evaluate_precursor_blocking",
    "figures",
    "find_adsorption_sites",
    "find_dangling_bonds",
    "find_groups",
    "find_ligands",
    "functional_groups",
    "gcmc",
    "gcmc_moves",
    "generate_slabs",
    "kmc",
    "nearest_site",
    "orientations",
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
    "run_deposition_cycles",
    "run_off_lattice_gcmc",
    "run_off_lattice_kmc",
    "scan_slab_size",
    "selectivity",
    "site_orbits",
    "sites",
    "slab_sites",
    "slab_size",
    "slabs",
    "smallest_converged",
    "starts",
    "steric_fit",
    "vacuum_gap",
    "write_candidates",
    "write_relaxed",
]
