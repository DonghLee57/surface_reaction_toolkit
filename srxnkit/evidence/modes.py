"""Vibrational modes from a Hessian measured by finite displacement.

Two calculations, one algorithm.  Displace each of a chosen set of atoms by
``+-delta`` along each Cartesian direction, measure the forces on the system,
and assemble

    H[i,j] = -(F_i(+delta_j) - F_i(-delta_j)) / (2 delta)     [eV/A^2]
    D      = H / sqrt(m_i m_j)                                [eV/(amu A^2)]

whose eigenvalues are ``omega^2`` and whose eigenvectors are the modes.  Which
atoms are displaced is the whole difference between the two:

**FHVA** -- every atom.  The full Hessian.  Three of its modes are rigid
translations and (for an isolated molecule) three more are rotations, all at
zero energy; a slab's near-zero modes are where its sliding and drift live.

**PHVA** -- a subset.  The rest are held fixed, and the partial Hessian is the
restricted block.  All ``3 n_active`` modes are genuine vibrations, because the
frozen environment supplies the restoring force that translation would
otherwise have no cost against.  This is the right calculation for an adsorbate
or a defect on a substrate that is common to every state being compared, and it
costs ``2 x 3 x n_active + 1`` force evaluations instead of ``6 N + 1``.

**What PHVA gives up, and how it is measured.**  Restricting the Hessian
assumes the frozen atoms neither move in the mode nor change its curvature.
Neither is exactly true, and three quantities here say how far off it is:

* ``participation`` ``P_j`` -- the fraction of a mode's energy on atom ``j``.
  A Si-H stretch puts ~0.97 on the hydrogen, so freezing the slab costs almost
  nothing; a frustrated translation spread over twenty atoms is a mode PHVA
  cannot represent.
* ``inverse_participation_ratio`` and ``n_effective = 1/IPR`` -- how many atoms
  a mode actually moves.  PHVA raises IPR by construction, since the energy has
  fewer atoms to live on.
* :func:`mac_matrix` and :func:`match_modes` -- the Modal Assurance Criterion
  pairs a PHVA mode with its FHVA counterpart by **overlap, not by frequency
  order**, which is the only reliable way across two different truncations.  A
  mode that PHVA represents badly gets a low MAC and says so.

**Conventions, fixed here because they are what a port gets wrong.**  An
eigenvector is stored **mass-weighted and unit-norm** (``e``, the convention
``P_j`` and MAC are defined in, and the one phonopy writes); the Cartesian
displacements are ``u = e / sqrt(m)``, available from
:meth:`VibrationalModes.cartesian`.  Both are derivable from either, but only
if the stored one is named -- multiplying a mass-weighted vector by
``sqrt(m)`` a second time in the belief that it is Cartesian leaves ``P_j``
wrong by a factor of the mass per component, which for hydrogen on silicon is
28.

**Reporting.**  Diagonalising the dynamical matrix gives one set of modes, and
that set is what comes back -- :meth:`VibrationalModes.energies`, with a
selectable ``scale`` (``"eV"``, the library's unit; ``"meV"``; ``"THz"``, which
is what phonopy and most vibrational codes print) and a selectable
representation of an imaginary mode (``"negative"``, the default and the usual
convention; ``"complex"``; ``"magnitude"``).

The *stored* form, :attr:`VibrationalModes.energies_eV`, is complex, because that
is the one representation in which no arithmetic can lose the distinction: a
negative energy survives ``abs()`` as a real one.  Every other form is derived
from it on request.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..numerics import minimum_image
from ..numerics.units import MEV, THZ_EV, mode_energy_eV
from .verdicts import Severity, Verdict

__all__ = [
    "CART",
    "DEFAULT_DELTA_A",
    "IMAGINARY_FORMS",
    "SCALES",
    "DisplacementPlan",
    "ModeMatch",
    "VibrationalModes",
    "displacement_plan",
    "harmonic_state_energies",
    "hessian_from_forces",
    "inverse_participation_ratio",
    "mac_matrix",
    "match_modes",
    "minimum_image_distances",
    "modes_from_hessian",
    "participation",
    "perpendicular_widths",
    "region_above_height",
    "region_of_elements",
    "region_within_radius",
    "zero_point_energy_eV",
]

CART = ("x", "y", "z")

#: Scales a mode energy may be reported in.  eV is what the rest of the library
#: works in; THz is what phonopy and most vibrational codes print, so it is the
#: one to choose when a result has to line up with output from elsewhere.
SCALES = {"eV": 1.0, "meV": 1.0 / MEV, "THz": 1.0 / THZ_EV}

#: How an imaginary mode may be written.  ``negative`` is the usual convention
#: and the default; ``complex`` is ASE's, and the only form an absolute value
#: cannot flatten; ``magnitude`` discards the distinction and is for plotting.
IMAGINARY_FORMS = ("negative", "complex", "magnitude")

#: Displacement amplitude in angstrom.  Small enough that the third derivative
#: does not bias the second, large enough that the force difference clears the
#: engine's own noise -- and a **discretization choice**, so it belongs in
#: ``conv`` and is worth scanning, not trusting.
DEFAULT_DELTA_A = 0.01

#: Below this a displacement is smaller than the force noise of most engines;
#: above it the harmonic approximation to the force difference is the thing
#: being measured rather than the curvature.
DELTA_RANGE_A = (1.0e-4, 0.1)

#: A mode this soft is a translation, a rotation or a frustrated one, not a
#: vibration whose harmonic entropy means anything.  Reported, never removed.
SOFT_MODE_MEV = 5.0

#: An eigenvalue within this fraction of the largest is zero to the precision of
#: the measurement, and its sign carries no information.
#:
#: Not machine epsilon: that covers only the eigensolver, and a finite-difference
#: Hessian divides its force noise by ``2 delta``, so its near-null eigenvalues
#: sit orders of magnitude higher.  Measured on a relaxed Cu(111) slab, the three
#: rigid translations came out at ``-3e-12`` to ``-6e-12`` against a largest
#: eigenvalue of 11.5 -- about ``5e-13`` relative, and 25x above
#: ``eps * scale * n``.  The sum rule does not bound them either: it was
#: satisfied to ``1e-14`` on the same matrix, because the true near-null
#: eigenvectors are slightly rotated from the exact translations.
#:
#: ``1e-9`` of a solid's top eigenvalue is about 0.01 meV, or 0.06 cm^-1: six
#: orders below the softest real vibration in that slab (7.5 meV) and three
#: above the observed noise.  Nothing physical is that soft, so no real mode can
#: hide under it.
ZERO_MODE_RELATIVE = 1.0e-9


# ---------------------------------------------------------------------------
# the displacement design


@dataclass(frozen=True)
class DisplacementPlan:
    """Which atoms are displaced, by how much, and in what order.

    ``active`` is the PHVA region; all atoms means FHVA.  It is part of the
    result and not merely an input, because two states may only be compared if
    they froze the same atoms -- a substrate that cancels between them has to
    be the same substrate.
    """

    active: tuple
    delta_A: float
    natoms: int

    @property
    def n_active(self) -> int:
        return len(self.active)

    @property
    def n_modes(self) -> int:
        return 3 * self.n_active

    @property
    def full(self) -> bool:
        """True for FHVA: every atom is displaced."""
        return self.n_active == self.natoms

    @property
    def kind(self) -> str:
        return "FHVA" if self.full else "PHVA"

    @property
    def steps(self) -> tuple:
        """``(atom, cart, sign)`` in the order the forces are expected."""
        return tuple((a, c, s) for a in self.active
                     for c in range(3) for s in (+1, -1))

    @property
    def n_force_evaluations(self) -> int:
        """Displacements plus the one undisplaced reference."""
        return 1 + 2 * self.n_modes

    def displaced(self, positions, step) -> np.ndarray:
        """``positions`` with one atom moved by ``sign * delta`` along ``cart``."""
        atom, cart, sign = step
        if atom not in self.active:
            raise ValueError(f"atom {atom} is not in the active region")
        out = np.asarray(positions, float).reshape(-1, 3).copy()
        if out.shape[0] != self.natoms:
            raise ValueError(f"expected {self.natoms} positions, got {out.shape[0]}")
        out[atom, cart] += sign * self.delta_A
        return out

    def label(self, step) -> str:
        atom, cart, sign = step
        return f"{atom}{CART[cart]}{'+' if sign > 0 else '-'}"


def displacement_plan(natoms: int, active=None,
                      delta_A: float = DEFAULT_DELTA_A) -> DisplacementPlan:
    """The plan for a full (``active=None``) or partial Hessian."""
    n = int(natoms)
    if n < 1:
        raise ValueError(f"natoms = {n}")
    if not DELTA_RANGE_A[0] <= float(delta_A) <= DELTA_RANGE_A[1]:
        raise ValueError(
            f"displacement {delta_A:g} A is outside {DELTA_RANGE_A} A. Below "
            "that range the force difference is engine noise; above it the "
            "anharmonicity is what is being measured.")
    if active is None:
        idx = tuple(range(n))
    else:
        idx = tuple(sorted({int(i) for i in active}))
        if not idx:
            raise ValueError("the active region is empty")
        bad = [i for i in idx if i < 0 or i >= n]
        if bad:
            raise ValueError(f"active indices out of range for {n} atoms: {bad}")
    return DisplacementPlan(active=idx, delta_A=float(delta_A), natoms=n)


# ---------------------------------------------------------------------------
# the Hessian


def hessian_from_forces(plan: DisplacementPlan, forces: dict) -> dict:
    """Central-difference Hessian over the active region, in eV/A^2.

    ``forces`` maps each of ``plan.steps`` to the forces on **every** atom in
    eV/A.  Only the active rows enter the partial Hessian; the forces on the
    frozen atoms are measured all the same and are what
    ``frozen_coupling_eV_per_A2`` is computed from -- the force a mode exerts on
    the region PHVA is holding still, which is the approximation's own error
    term and is otherwise invisible.

    The asymmetry of the raw matrix is returned **before** it is symmetrized.
    ``H`` is a second derivative and is symmetric exactly; what is measured is
    not, and by how much is the only estimate of the finite-difference error
    that costs nothing to obtain.  Symmetrizing silently discards it.
    """
    steps = plan.steps
    missing = [plan.label(s) for s in steps if s not in forces]
    if missing:
        raise ValueError(f"no forces for {len(missing)} displacement(s): "
                         f"{missing[:6]}{'...' if len(missing) > 6 else ''}")
    active = np.asarray(plan.active, int)
    nd = plan.n_modes
    raw = np.zeros((nd, nd))
    frozen = np.zeros(nd)
    mask = np.ones(plan.natoms, bool)
    mask[active] = False

    for j, (atom, cart, sign) in enumerate(steps[::2]):
        fp = np.asarray(forces[(atom, cart, +1)], float).reshape(-1, 3)
        fm = np.asarray(forces[(atom, cart, -1)], float).reshape(-1, 3)
        if fp.shape[0] != plan.natoms or fm.shape[0] != plan.natoms:
            raise ValueError(f"forces for {plan.label((atom, cart, +1))} cover "
                             f"{fp.shape[0]} atoms, expected {plan.natoms}")
        df = (fp - fm) / (2.0 * plan.delta_A)
        raw[:, j] = -df[active].ravel()
        frozen[j] = float(np.abs(df[mask]).max()) if mask.any() else 0.0

    asym = float(np.abs(raw - raw.T).max()) if nd > 1 else 0.0
    sym = 0.5 * (raw + raw.T)
    return dict(hessian_eV_per_A2=sym,
                raw_eV_per_A2=raw,
                asymmetry_eV_per_A2=asym,
                frozen_coupling_eV_per_A2=float(frozen.max()),
                diagonal_eV_per_A2=float(np.abs(np.diag(raw)).max()),
                # translational invariance: for a full Hessian every column sums
                # to zero, and the whole matrix sums to zero. For a partial one
                # neither holds, and what is left is the coupling to the frozen
                # region rather than an error.
                sum_rule_eV_per_A2=float(np.abs(sym.sum(axis=0)).max()),
                total_sum_eV_per_A2=float(abs(sym.sum())))


# ---------------------------------------------------------------------------
# the modes


@dataclass
class VibrationalModes:
    """``3 n_active`` modes: energies in eV, eigenvectors mass-weighted.

    ``energies_eV`` is complex, and an imaginary entry is an imaginary mode --
    a direction in which the structure is a maximum, so it is not a minimum.
    Every mode is here; none has been filtered out.
    """

    energies_eV: np.ndarray                  # complex, (n_modes,)
    vectors: np.ndarray                      # (n_modes, n_active, 3), mass-weighted
    plan: DisplacementPlan
    masses_amu: np.ndarray                   # (n_active,)
    hessian: dict | None = None
    #: eigenvalues with ``|lambda|`` below this are set to exactly zero instead
    #: of being classified by their sign, which at that size is round-off
    eigenvalue_tolerance: float = 0.0
    n_numerical_zero: int = 0

    # -- basics ------------------------------------------------------------
    @property
    def n_modes(self) -> int:
        return int(self.energies_eV.size)

    @property
    def real_mask(self) -> np.ndarray:
        return np.abs(self.energies_eV.imag) <= 0.0

    @property
    def real_energies_eV(self) -> np.ndarray:
        """The real mode energies, in the order they came out."""
        return self.energies_eV[self.real_mask].real

    @property
    def imaginary_energies_eV(self) -> np.ndarray:
        """Magnitudes of the imaginary ones -- empty for a minimum."""
        return np.abs(self.energies_eV[~self.real_mask].imag)

    def energies(self, scale: str = "eV", imaginary: str = "negative"):
        """Every mode energy, in ``scale``, with imaginary modes as ``imaginary``.

        One accessor, because the dynamical matrix has one eigen-decomposition.
        The modes come back in its own order, ascending in ``omega^2``, so with
        the default notation an imaginary mode sorts below zero and the stiffest
        sorts last.

        ``scale`` is one of :data:`SCALES` and ``imaginary`` one of
        :data:`IMAGINARY_FORMS`.  The default -- eV, negative for imaginary -- is
        the convention the field uses; ``imaginary="complex"`` is ASE's, and is
        what to pass to anything that distinguishes by type rather than by sign.
        """
        if scale not in SCALES:
            raise ValueError(f"scale must be one of {sorted(SCALES)}, "
                             f"got {scale!r}")
        if imaginary not in IMAGINARY_FORMS:
            raise ValueError(f"imaginary must be one of {list(IMAGINARY_FORMS)}, "
                             f"got {imaginary!r}")
        f = SCALES[scale]
        if imaginary == "complex":
            return self.energies_eV * f
        magnitude = np.abs(self.energies_eV) * f
        if imaginary == "magnitude":
            return magnitude
        return np.where(self.energies_eV.imag != 0.0, -magnitude, magnitude)

    def cartesian(self) -> np.ndarray:
        """Displacement eigenvectors ``u = e / sqrt(m)``, not normalized.

        What an animation of the mode moves, and what makes the amplitude ratio
        of a hydrogen to its heavy neighbor the mass ratio rather than its
        square root.
        """
        return self.vectors / np.sqrt(self.masses_amu)[None, :, None]

    def padded_vectors(self) -> np.ndarray:
        """``(n_modes, natoms, 3)``, zero on the atoms that were frozen.

        Zero is the **model's** amplitude there, which is what MAC should see:
        an FHVA mode that lives on frozen atoms genuinely fails to overlap this
        one, and that is the comparison working rather than failing.  It is not
        a measured zero -- see :meth:`participation_full`.
        """
        out = np.zeros((self.n_modes, self.plan.natoms, 3))
        out[:, np.asarray(self.plan.active, int), :] = self.vectors
        return out

    # -- localization ------------------------------------------------------
    def participation(self) -> np.ndarray:
        """``P_j`` over the **active** atoms, ``(n_modes, n_active)``."""
        return np.array([participation(v) for v in self.vectors])

    def participation_full(self) -> np.ndarray:
        """``P_j`` over every atom, ``nan`` where the atom was never displaced.

        Not zero.  A frozen atom's share of a mode's energy was not measured,
        and this library's rule is that an unmeasured quantity is ``None``
        rather than a number that reads as a result.  PHVA's own documentation
        of the point is that ``P_j = 0`` there is "by construction, not a
        physical zero" -- so it is not written as one.
        """
        out = np.full((self.n_modes, self.plan.natoms), np.nan)
        out[:, np.asarray(self.plan.active, int)] = self.participation()
        return out

    def inverse_participation_ratio(self) -> np.ndarray:
        return np.array([inverse_participation_ratio(p)
                         for p in self.participation()])

    def n_effective(self) -> np.ndarray:
        """``1 / IPR``: how many atoms the mode actually moves."""
        ipr = self.inverse_participation_ratio()
        return np.where(ipr > 0.0, 1.0 / np.where(ipr > 0.0, ipr, 1.0), np.inf)

    def collective_ratio(self) -> np.ndarray:
        """``mean|u| / max|u|`` per mode, over the active atoms.

        Near 1 every atom moves together -- a rigid drift of the whole cell,
        which is what an imaginary mode of an FHVA slab usually is.  Near
        ``1/n`` the mode is local.  A ratio, so it is a hint about *which*
        artifact, never the judgment: what decides whether a mode matters is
        what it is worth in energy.
        """
        u = np.abs(self.cartesian()).reshape(self.n_modes, -1)
        mx = u.max(axis=1)
        return np.where(mx > 0.0, u.mean(axis=1) / np.where(mx > 0.0, mx, 1.0), 0.0)


def modes_from_hessian(hessian, masses_amu, plan: DisplacementPlan,
                       hessian_info: dict | None = None) -> VibrationalModes:
    """Diagonalise ``D = H / sqrt(m_i m_j)`` and return every mode.

    ``masses_amu`` is one mass per **active** atom, in the order of
    ``plan.active``.
    """
    h = np.asarray(hessian, float)
    m = np.asarray(masses_amu, float).ravel()
    if m.size != plan.n_active:
        raise ValueError(f"{m.size} masses for {plan.n_active} active atoms")
    if np.any(m <= 0.0):
        raise ValueError("every mass must be positive: omega = sqrt(k/m)")
    if h.shape != (plan.n_modes, plan.n_modes):
        raise ValueError(f"Hessian is {h.shape}, expected "
                         f"{(plan.n_modes, plan.n_modes)}")
    mv = np.repeat(m, 3)
    d = h / np.sqrt(np.outer(mv, mv))
    lam, vec = np.linalg.eigh(0.5 * (d + d.T))

    # A mode that is zero by symmetry -- a rigid translation -- comes out of
    # `eigh` at the solver's own resolution, and which side of zero it lands on
    # is round-off. Classifying by sign alone therefore turns half the acoustic
    # modes of a perfect crystal into imaginary ones "of magnitude 0.0 meV",
    # which reads as an instability and is arithmetic. The bound below is the
    # standard backward-error estimate for a symmetric eigenproblem, so what it
    # absorbs is only what the solver could not resolve; a genuine soft mode is
    # orders of magnitude above it, and the count is reported either way.
    scale = float(np.abs(lam).max()) if lam.size else 0.0
    tol = float(np.finfo(float).eps) * max(scale, 1.0) * max(lam.size, 1)
    # Round-off in the eigensolver is not what keeps a zero mode off zero: the
    # forces a finite difference subtracts carry their own noise, and dividing by
    # `2 delta` multiplies it. So the floor is relative to the spectrum -- see
    # ZERO_MODE_RELATIVE for the measurement that sets it. It applies to a
    # partial Hessian too, since the same noise is there; what a partial Hessian
    # does not have is any *reason* for an eigenvalue to be zero, so in practice
    # nothing of its own falls under the floor.
    tol = max(tol, ZERO_MODE_RELATIVE * scale)
    energies = np.zeros(lam.size, complex)
    n_zeroed = 0
    for i, x in enumerate(lam):
        x = float(x)
        if abs(x) <= tol:
            energies[i] = 0.0
            n_zeroed += 1
        elif x < 0.0:
            energies[i] = complex(0.0, mode_energy_eV(-x))
        else:
            energies[i] = complex(mode_energy_eV(x), 0.0)

    vectors = np.empty((lam.size, plan.n_active, 3))
    for i in range(lam.size):
        v = vec[:, i].reshape(plan.n_active, 3)
        nrm = float(np.linalg.norm(v))
        vectors[i] = v / nrm if nrm > 0.0 else v
    return VibrationalModes(energies_eV=energies, vectors=vectors, plan=plan,
                            masses_amu=m, hessian=hessian_info,
                            eigenvalue_tolerance=tol, n_numerical_zero=n_zeroed)


# ---------------------------------------------------------------------------
# localization and mode matching -- standalone, on mass-weighted vectors


def participation(vector) -> np.ndarray:
    """``P_j = sum_alpha |e_{j,alpha}|^2``, normalized to sum to 1.

    The fraction of the mode's harmonic energy carried by each atom.  Defined
    on the **mass-weighted** eigenvector: that is what makes it an energy
    share, and why a Si-H stretch puts 0.97 of it on the hydrogen rather than
    the 0.03 its displacement-squared share would suggest.
    """
    v = np.asarray(vector, float).reshape(-1, 3)
    p = np.einsum("ja,ja->j", v, v)
    total = float(p.sum())
    return p / total if total > 0.0 else p


def inverse_participation_ratio(p_j) -> float:
    """``IPR = sum_j P_j^2``, in ``[1/n, 1]``.  ``1/IPR`` atoms participate."""
    p = np.asarray(p_j, float)
    return float(np.einsum("j,j->", p, p))


def mac_matrix(a, b) -> np.ndarray:
    """Modal Assurance Criterion, ``|<e_i, e_j>|^2 / (|e_i|^2 |e_j|^2)``.

    ``a`` and ``b`` are mode sets of the same dimension -- pad a partial one
    with :meth:`VibrationalModes.padded_vectors` first.  Matching by overlap
    rather than by frequency order is the point: two Hessian truncations do not
    order their modes the same way, and pairing the ``n``-th of one with the
    ``n``-th of the other is how a comparison comes to compare different modes.
    """
    x = np.asarray(a, float).reshape(len(a), -1)
    y = np.asarray(b, float).reshape(len(b), -1)
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"mode sets have different dimensions: {x.shape[1]} "
                         f"and {y.shape[1]}. Pad the partial one to the full "
                         "atom count before comparing.")
    na = np.einsum("id,id->i", x, x)
    nb = np.einsum("jd,jd->j", y, y)
    denom = np.outer(na, nb)
    mac = np.where(denom > 0.0, (x @ y.T) ** 2 / np.where(denom > 0.0, denom, 1.0),
                   0.0)
    return np.clip(mac, 0.0, 1.0)


@dataclass
class ModeMatch:
    """One partial-Hessian mode and the full-Hessian mode it corresponds to."""

    partial_index: int
    full_index: int
    mac: float
    partial_energy_eV: complex
    full_energy_eV: complex
    partial_n_effective: float
    full_n_effective: float
    ambiguous: bool

    @property
    def delta_meV(self) -> float:
        """Signed difference of the magnitudes, in meV."""
        return float((abs(self.partial_energy_eV) - abs(self.full_energy_eV))
                     / MEV)


def match_modes(partial: VibrationalModes, full: VibrationalModes) -> list:
    """Pair every mode of ``partial`` with its best-overlapping mode of ``full``.

    Greedy by MAC and therefore not a bijection: when two partial modes claim
    the same full mode, both are flagged ``ambiguous`` rather than one being
    reassigned, because which of them is the counterpart is not something the
    overlap alone decides.
    """
    if partial.plan.natoms != full.plan.natoms:
        raise ValueError(
            f"{partial.plan.natoms} atoms against {full.plan.natoms}: the two "
            "calculations are not of the same system, so their modes are not "
            "comparable.")
    mac = mac_matrix(partial.padded_vectors(), full.padded_vectors())
    best = np.argmax(mac, axis=1)
    counts = np.bincount(best, minlength=full.n_modes)
    pn, fn = partial.n_effective(), full.n_effective()
    out = []
    for i, j in enumerate(best):
        out.append(ModeMatch(
            partial_index=int(i), full_index=int(j), mac=float(mac[i, j]),
            partial_energy_eV=complex(partial.energies_eV[i]),
            full_energy_eV=complex(full.energies_eV[j]),
            partial_n_effective=float(pn[i]), full_n_effective=float(fn[j]),
            ambiguous=bool(counts[j] > 1)))
    return out


# ---------------------------------------------------------------------------
# guards


#: A Hessian asymmetry worth this much in mode energy is worth knowing about.
#: Judged in meV, not in eV/A^2, because the former is what enters a free
#: energy and the latter is a number whose size depends on the stiffness.
ASYMMETRY_MEV = 1.0

#: How well a partial mode must overlap its full counterpart before the partial
#: Hessian is representing it rather than inventing it.
MAC_GOOD = 0.6



# ---------------------------------------------------------------------------
# choosing the region: which atoms a partial Hessian displaces


def perpendicular_widths(cell) -> np.ndarray:
    """The three distances between opposite faces of a cell, in A.

    Not the lattice-vector lengths: for a sheared cell those overstate how far
    apart the periodic images are, which is the direction in which a
    minimum-image distance quietly stops being the shortest one.
    """
    a = np.asarray(cell, float).reshape(3, 3)
    v = abs(float(np.linalg.det(a)))
    out = np.empty(3)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        out[i] = v / float(np.linalg.norm(np.cross(a[j], a[k])))
    return out


def minimum_image_distances(positions, cell, centers,
                            periodic: bool = True) -> np.ndarray:
    """Distance from every atom to its nearest of ``centers``, in A."""
    x = np.asarray(positions, float).reshape(-1, 3)
    idx = np.asarray(list(centers), int)
    if idx.size == 0:
        raise ValueError("no center atoms given")
    d = x[:, None, :] - x[idx][None, :, :]
    if periodic:
        d = minimum_image(d, np.asarray(cell, float).reshape(3, 3), (True, True, True))
    return np.linalg.norm(d, axis=2).min(axis=1)


def region_within_radius(positions, cell, centers, radius_A,
                         periodic: bool = True) -> tuple:
    """Every atom within ``radius_A`` of any center, the centers included.

    The PHVA region for an adsorbate or a defect: the thing itself plus the
    neighbors whose force constants it shares.  The minimum-image convention
    gives the shortest distance only while the cutoff stays under half the
    smallest perpendicular width, so that is checked rather than assumed -- a
    thin slab is the usual case where it fails, and it fails by selecting atoms
    that are not neighbors at all.
    """
    r = float(radius_A)
    if r <= 0.0:
        raise ValueError(f"radius {r:g} A must be positive")
    if periodic:
        w = perpendicular_widths(cell)
        if r > 0.5 * float(w.min()):
            raise ValueError(
                f"radius {r:g} A exceeds half the smallest perpendicular width "
                f"of the cell ({0.5 * w.min():.3f} A, widths "
                f"{np.round(w, 3).tolist()}). The minimum image is then not the "
                "nearest neighbor and the region would include atoms that are "
                "not neighbors; use a larger cell or a smaller radius.")
    d = minimum_image_distances(positions, cell, centers, periodic)
    return tuple(sorted({int(i) for i in np.where(d <= r)[0]}
                        | {int(i) for i in centers}))


def region_above_height(positions, offset_A, axis: int = 2) -> tuple:
    """Atoms at least ``offset_A`` above the lowest one along ``axis``.

    The other way a slab's PHVA region is drawn: freeze the bottom layers and
    let the surface move.  By height rather than by layer index, because a
    relaxed or reconstructed surface has no exact layers to count.
    """
    x = np.asarray(positions, float).reshape(-1, 3)
    if float(offset_A) < 0.0:
        raise ValueError(f"offset {offset_A:g} A must not be negative")
    lo = float(x[:, axis].min())
    return tuple(int(i) for i in np.where(x[:, axis] >= lo + float(offset_A))[0])


def region_of_elements(symbols, elements) -> tuple:
    """Atoms of the named elements."""
    want = {str(e) for e in elements}
    return tuple(i for i, s in enumerate(symbols) if str(s) in want)


def zero_point_energy_eV(modes) -> float:
    """``(1/2) sum hbar omega`` over the real modes, in eV.

    The imaginary ones are left out because there is no zero-point energy of a
    direction the structure falls down; that they exist at all is a `FAIL` from
    :func:`~srxnkit.evidence.mode_checks.analyze_modes`, not something to average
    over.
    """
    return 0.5 * float(np.sum(modes.real_energies_eV))


def harmonic_state_energies(modes: VibrationalModes,
                            drop_zero_modes: int | None = None) -> dict:
    """Mode energies ready for a harmonic condensed-state free energy.

    A harmonic condensed-state free energy treats **every** energy it is given
    as a vibration, because an adsorbate or a defect has nothing that translates
    or rotates freely.  That is exactly true of a PHVA, whose frozen environment
    gives translation a restoring force, and false of an FHVA, whose three
    acoustic modes sit at zero -- and a harmonic entropy diverges as
    ``-k ln(h nu / kT)`` when ``nu -> 0``, so handing them over does not give a
    slightly wrong free energy but an arbitrarily large one.

    So this drops them, and only on instruction:

    * PHVA and ``drop_zero_modes=None`` -- nothing is dropped, which is correct.
    * FHVA and ``drop_zero_modes=None`` -- **refused**.  Whether it is 3 (a
      periodic cell, rigid translations) or 6 (an isolated cluster, translations
      and rotations) depends on a boundary condition this module cannot see, and
      a guess one too high discards a real vibration.

    What is dropped is checked to be soft and what is kept is checked to be
    real, so the count being wrong is visible rather than absorbed.

    A **gas molecule needs none of this**: ``GasMolecule`` counts the modes
    against the geometry it computes itself and discards its own translations
    and rotations.  Pass it :meth:`VibrationalModes.energies` directly.
    """
    if drop_zero_modes is None:
        if modes.plan.full:
            raise ValueError(
                "an FHVA has modes at zero energy and a harmonic free energy "
                "cannot take them -- its entropy diverges as the energy falls. "
                "Say how many to drop: 3 for a periodic cell (rigid "
                "translations), 6 for an isolated cluster (translations and "
                "rotations). A PHVA needs none dropped, and this is not one.")
        drop_zero_modes = 0
    n = int(drop_zero_modes)
    if n < 0 or n > modes.n_modes:
        raise ValueError(f"cannot drop {n} of {modes.n_modes} modes")

    order = np.argsort(np.abs(modes.energies_eV))
    dropped = [complex(modes.energies_eV[i]) for i in order[:n]]
    kept = [complex(modes.energies_eV[i]) for i in order[n:]]

    stiff = [abs(e) / MEV for e in dropped if abs(e) / MEV > SOFT_MODE_MEV]
    bad = [abs(e) / MEV for e in kept if e.imag]
    soft_kept = [abs(e) / MEV for e in kept
                 if not e.imag and abs(e) / MEV < SOFT_MODE_MEV]
    ok = not stiff and not bad and not soft_kept
    verdict = Verdict(
        "vib.harmonic_modes_prepared",
        Severity.PASS if ok else Severity.FAIL,
        "the modes dropped were the zero ones and the rest are real vibrations",
        float(len(dropped)),
        f"{n} dropped, all below {SOFT_MODE_MEV:g} meV and none kept below it",
        f"dropped {[round(abs(e) / MEV, 3) for e in dropped]} meV, kept "
        f"{len(kept)} modes from {round(min((abs(e) / MEV for e in kept), default=0.0), 2)} "
        f"to {round(max((abs(e) / MEV for e in kept), default=0.0), 1)} meV",
        interpretation=None if ok else
        (("A mode stiff enough to be a real vibration is being discarded as a "
          f"translation ({[round(s, 2) for s in stiff]} meV). " if stiff else "")
         + ("An imaginary mode is among the ones kept, so the structure is a "
            "saddle and its harmonic free energy is not defined. " if bad else "")
         + ("A mode at or near zero is still among the ones kept "
            f"({[round(s, 3) for s in soft_kept]} meV), and a harmonic entropy "
            "diverges as -k ln(h nu / kT) when nu -> 0: too few were dropped, "
            "so the free energy is not merely inaccurate but unbounded. "
            if soft_kept else "")
         + "Check the number of zero modes the boundary conditions require, and "
           "that the structure is relaxed."))
    return dict(energies_eV=[complex(e) if e.imag else float(e.real) for e in kept],
                dropped_eV=dropped, verdict=verdict)
