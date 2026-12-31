"""Machine-learned potentials by name, and a barrier taken from a fast one to an accurate one.

    load_umlip       "sevennet:7net-omni", "mace:medium", "chgnet", "mattersim:<model>", "emt" or
                     "<module>:<callable>" as an ASE calculator, with a record of what it is
    refine_barrier_with_calculator
                     a step found with one calculator, its minima and saddle converged again and
                     verified with another, the two barriers side by side
    spin_coverage    whether the electrons of radicals are beyond a calculator

None of the packages of these potentials is needed until one is asked for.  The calculator
carries its record (:data:`~srxnkit.numerics.MODEL_RECORD`), so that every artifact made with
it says which model gave the numbers, and one on a graphics card is kept in a single process
(:func:`~srxnkit.numerics.calculator_workers`).
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..numerics import MODEL_RECORD, calculator_workers
from ..saddles import EigenvectorFollowingSettings, FollowingSettings
from ..saddles.curvature import finite_difference_hessian
from ..validation.provenance import calculator_record
from ..validation.transition_checks import IMAGINARY_FLOOR_MEV, saddle_above_ends
from ..validation.verdicts import GuardReport, Severity, Verdict
from .artifact_types import PathArtifact, RefinedPathArtifact, SaddleArtifact
from .artifacts import artifact_record, search_setup, write_artifact
from .band_search import restarted_saddle_search
from .objective import AtomsObjective, largest_displacement
from .relaxation import relax_to_minimum
from .saddle_search import barriers, saddle_record

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from ase import Atoms
    from ase.calculators.calculator import Calculator

__all__ = ["MLIPHandle", "load_umlip", "refine_barrier_with_calculator", "spin_coverage"]

#: the training set whose energies a SevenNet of several gives when none is named
SEVENNET_MODAL = "mpa"
#: shorter names of MACE models
MACE_NAMES = {"mp-0b3": "medium-0b3", "mpa-0": "medium-mpa-0"}
#: the largest force a refined saddle is left with, eV/A
REFINED_FMAX = 0.03


@dataclass(frozen=True)
class MLIPHandle:
    """A calculator and what it is.  ``dispersion`` -- the functional whose D3 correction is
    added, or ``None``; ``spin_polarized`` -- whether its energies know unpaired electrons;
    ``provenance`` -- all of it and the version of the package, as plain values."""

    calculator: Any
    backend: str
    model: str | None
    device: str
    dispersion: str | None = None
    spin_polarized: bool = False
    provenance: dict = field(default_factory=dict)

    def workers(self, n_workers: int) -> int:
        """``n_workers``, or 1 with a warning when the calculator cannot be in several
        processes, as on a graphics card."""
        return calculator_workers(self.calculator, n_workers)


def _module(name: str, package: str, purpose: str):
    """The module ``name``, or an ``ImportError`` that says what to install."""
    try:
        return importlib.import_module(name)
    except ImportError as err:
        raise ImportError(f"{purpose} needs the package {package!r}, which cannot be imported "
                          f"({err}): pip install {package}") from err


def _torch_device(device: str) -> str:
    """``"auto"`` as CUDA where PyTorch has it, the processor otherwise."""
    if device != "auto":
        return device
    return "cuda" if importlib.import_module("torch").cuda.is_available() else "cpu"


def _sevennet(model, device, kwargs):
    of = "a SevenNet potential"
    calculators = _module("sevenn.calculator", "sevenn", of)
    model = model or "7net-0"
    names = _module("sevenn.util", "sevenn", of).get_available_pretrained_models()
    if model not in names:                      # "7net-nano" is the latest of its versions
        model = max((n for n in names if n.startswith(f"{model}-")), default=model)
    if any(part in model for part in ("omni", "ompa")):
        kwargs.setdefault("modal", SEVENNET_MODAL)
    device = _torch_device(device)
    return calculators.SevenNetCalculator(model, device=device, **kwargs), model, device


def _mace(model, device, kwargs):
    calculators = _module("mace.calculators", "mace-torch", "a MACE potential")
    model = MACE_NAMES.get(model, model) or "medium"
    kwargs.setdefault("default_dtype", "float64")
    device = _torch_device(device)
    return calculators.mace_mp(model=model, device=device, **kwargs), model, device


def _chgnet(model, device, kwargs):
    of = "the CHGNet potential"
    calculators = _module("chgnet.model.dynamics", "chgnet", of)
    if model is not None:
        kwargs["model"] = _module("chgnet.model.model", "chgnet", of).CHGNet.load(
            model_name=model)
    device = _torch_device(device)
    return calculators.CHGNetCalculator(use_device=device, **kwargs), model, device


def _mattersim(model, device, kwargs):
    calculators = _module("mattersim.forcefield", "mattersim", "a MatterSim potential")
    if model is not None:
        kwargs["load_path"] = model
    device = _torch_device(device)
    return calculators.MatterSimCalculator(device=device, **kwargs), model, device


def _emt(model, device, kwargs):
    if model is not None or device not in ("auto", "cpu"):
        raise ValueError("ASE's EMT has one model and runs on the processor")
    return importlib.import_module("ase.calculators.emt").EMT(**kwargs), None, "cpu"


#: backend: how it is made, and the module whose version is recorded
BACKENDS = {"sevennet": (_sevennet, "sevenn"), "mace": (_mace, "mace"),
            "chgnet": (_chgnet, "chgnet"), "mattersim": (_mattersim, "mattersim"),
            "emt": (_emt, "ase")}


def _custom(module: str, name: str, device: str, kwargs: dict) -> tuple:
    """What ``name`` in ``module`` returns; it is given ``device`` if it takes one."""
    make: Any = _module(module, module.partition(".")[0], f"the calculator {module}:{name}")
    for part in name.split("."):
        make = getattr(make, part, None)
    if not callable(make):
        raise TypeError(f"{module} has nothing callable named {name!r}")
    if device != "auto":
        takes = inspect.signature(make).parameters
        if "device" not in takes and not any(p.kind is p.VAR_KEYWORD for p in takes.values()):
            raise ValueError(f"{module}:{name} takes no device")
        kwargs = {**kwargs, "device": device}
    made = make(**kwargs)
    return made, name, device if device != "auto" else str(getattr(made, "device", "cpu"))


def _with_dispersion(calculator, functional: str, device: str):
    """``calculator`` and D3 with Becke-Johnson damping for ``functional``."""
    d3 = _module("torch_dftd.torch_dftd3_calculator", "torch-dftd", "a dispersion correction")
    mixing = importlib.import_module("ase.calculators.mixing")
    return mixing.SumCalculator([calculator, d3.TorchDFTD3Calculator(
        xc=functional, damping="bj", device=device)])


def load_umlip(spec: str, *, device: str = "auto", dispersion: str | None = None,
               spin_polarized: bool = False, **kwargs: Any) -> MLIPHandle:
    """The calculator ``spec`` names, ``"<backend>:<model>"`` or ``"<module>:<callable>"``.

    ``"sevennet:7net-omni"`` (``modal=`` says of which training set, ``"mpa"`` when it has
    several and none is given), ``"mace:medium"``, ``"small"``, ``"mp-0b3"`` or a file
    (``default_dtype=`` is ``"float64"``), ``"chgnet"``, ``"mattersim:<file or name>"``,
    ``"emt"``; anything else before the colon is a module to import.  A backend without a
    model takes the package's own, and ``"7net-nano"`` the latest version of it.
    ``device="auto"`` is CUDA where there is one.  ``dispersion`` -- a functional, ``"pbe"``,
    whose D3(BJ) correction is added (``torch-dftd``); not for a model trained with one.
    ``spin_polarized`` -- say so of a calculator whose energies know unpaired electrons;
    none of the backends' do.  ``kwargs`` go to the calculator.

    A package that is not there is named in the ``ImportError``.  A model that is not on this
    machine is downloaded by its package.
    """
    backend, _, model = spec.partition(":")
    given = dict(kwargs)
    if backend in BACKENDS:
        make, package = BACKENDS[backend]
        calculator, name, used = make(model or None, device, given)
    elif model:
        package = backend.partition(".")[0]
        calculator, name, used = _custom(backend, model, device, given)
    else:
        raise ValueError(f"no potential {spec!r}: one of {', '.join(BACKENDS)}, or "
                         "'<module>:<callable>'")
    if dispersion is not None:
        calculator = _with_dispersion(calculator, dispersion, used)
    version = getattr(importlib.import_module(package), "__version__", None)
    plain = {k: v if isinstance(v, (str, int, float, bool, type(None))) else repr(v)
             for k, v in given.items() if k != "model"}
    record = dict(spec=spec, backend=backend, model=name, device=used, dispersion=dispersion,
                  spin_polarized=bool(spin_polarized), package=package,
                  version=version, settings=plain)
    setattr(calculator, MODEL_RECORD, record)
    return MLIPHandle(calculator, backend, name, used, dispersion, bool(spin_polarized),
                      dict(record))


def spin_coverage(calculator: Calculator | MLIPHandle, open_shell: Iterable[str]) -> Verdict:
    """``mlip.spin_coverage``: whether ``calculator`` knows the unpaired electrons of the
    steps or molecules named in ``open_shell`` -- radicals, or O2, a triplet.  ``FAIL`` when
    it has none to give, ``INFO`` when it does not say (only one from :func:`load_umlip`
    does)."""
    steps = list(open_shell)
    record = getattr(getattr(calculator, "calculator", calculator), MODEL_RECORD, None) or {}
    known = record.get("spin_polarized")
    severity = (Severity.PASS if known or not steps else
                Severity.INFO if known is None else Severity.FAIL)
    said = {True: "with spin", False: "without spin", None: "that does not say"}[known]
    return Verdict(
        "mlip.spin_coverage", severity, "open shells are computed with spin",
        float(len(steps)), "0 open-shell steps without spin polarization",
        f"a calculator {said}: {', '.join(steps[:6])}{' ...' if len(steps) > 6 else ''}"
        if steps else "",
        interpretation="" if severity is Severity.PASS else
        "Without spin an energy of separated radicals, or of O2, is that of no electronic "
        "state: the bond energy it gives can be wrong by more than 1 eV.  Compute these "
        "steps with a spin-polarized calculator.",
        blind_to="" if known else "spin polarization and radical open-shell electronic states")


def _starting_hessian(hessian, fast, objective, saddle, delta_A) -> tuple:
    """``(matrix or None, force calls of the fast calculator)``."""
    if hessian is not None:
        size = objective.x0().size
        hessian = np.asarray(hessian, float)
        if hessian.shape != (size, size):
            raise ValueError(f"the Hessian is over the {size} active coordinates, not "
                             f"{hessian.shape}")
        return hessian, 0
    if fast is None:
        return None, 0
    return finite_difference_hessian(AtomsObjective(saddle, fast, objective.active),
                                     objective.x0(), delta_A)


def _step_of(step: Mapping, initial, final) -> tuple:
    """The saddle, its two minima and what the fast calculator said of their energies."""
    images = step.get("images") or [None, None]
    ends = [images[0] if initial is None else initial, images[-1] if final is None else final]
    if any(e is None for e in ends):
        raise ValueError("the step has no images: give its minima, initial and final")
    before = {f"{name}_barrier_eV": step.get(f"{name}_barrier_eV")
              for name in ("initial", "final")}
    return step["atoms"], ends, before


def _shift(before: dict, after: dict, moved_A: float, tag: str) -> Verdict:
    change = [after[k] - before[k] for k in after if before.get(k) is not None]
    return Verdict(
        "transition.fidelity_shift", Severity.INFO,
        "the barrier of the fast calculator beside the refined one",
        max(change, key=abs) if change else None, "recorded, not judged",
        f"{tag}: " + "; ".join(
            f"{k.split('_')[0]} {'?' if before.get(k) is None else format(before[k], '.3f')}"
            f" -> {after[k]:.3f} eV" for k in after) + f"; the saddle moved {moved_A:.2f} A",
        blind_to="another saddle, lower for the accurate calculator, that the fast one "
                 "never led to")


def refine_barrier_with_calculator(
        step: PathArtifact | SaddleArtifact, calculator: Calculator | MLIPHandle, *,
        fast_calculator: Calculator | MLIPHandle | None = None,
        initial: Atoms | None = None, final: Atoms | None = None,
        initial_hessian: np.ndarray | None = None, active: Iterable[int] | None = None,
        rigid: str = "auto", settings: EigenvectorFollowingSettings | None = None,
        relax_settings: FollowingSettings = FollowingSettings(),
        identity: str = "positions", open_shell: bool = False, delta_A: float = 0.01,
        floor_meV: float = IMAGINARY_FLOOR_MEV,
        descent_settings: FollowingSettings | None = None, workdir: str | Path | None = None,
        tag: str = "refined") -> RefinedPathArtifact:
    """A step found with a fast calculator, converged again with ``calculator``.

    ``step`` is what :func:`~.search.minimum_energy_path` or :func:`~.search.find_saddle`
    returned, or a dict with its ``atoms`` (the saddle) and ``images``; ``initial`` and
    ``final`` replace the first and last of these.  Both minima are relaxed.  The saddle is
    followed from where it was (:func:`~srxnkit.saddles.eigenvector_following`, to
    ``settings.fmax``, by default 0.03 eV/A).  The Hessian it begins with is
    ``initial_hessian``, over the active coordinates, or that of ``fast_calculator`` at its
    saddle: neither costs a call of the accurate one, which computes its own only where that
    one misleads the search.  Without either it computes one at the start.  A search that runs
    out of steps begins again.  Then the imaginary modes are counted and both descents
    compared with the minima, by ``identity`` (:func:`~.verify.same_minimum`):
    ``"bond_graph"`` where the two calculators may prefer different conformers.
    ``descent_settings`` are those of :class:`~.path_settings.MinimumPathSettings`.
    ``open_shell`` -- the step makes radicals: :func:`spin_coverage` is among the verdicts.

    Returns the artifact of a path without a band: ``images`` are the minimum, the saddle and
    the minimum, ``start_images`` the same before.  ``comparison`` holds the barriers of both
    calculators, the difference, how far the saddle moved, and the force calls of each part.
    """
    calculator = getattr(calculator, "calculator", calculator)
    fast = getattr(fast_calculator, "calculator", fast_calculator)
    settings = settings or EigenvectorFollowingSettings(fmax=REFINED_FMAX)
    start, ends, before = _step_of(step, initial, final)
    report = GuardReport(f"{tag} refined step")
    minima, calls = {}, {}
    for name, atoms in zip(("initial", "final"), ends):
        run = relax_to_minimum(atoms, calculator, active=active, rigid=rigid,
                               settings=relax_settings, verify=False, tag=f"{tag} {name}")
        report.absorb(run, name)
        minima[name], calls[name] = run, run["force_calls"]
    objective, kind, counted = search_setup(start, calculator, active, rigid)
    hessian, calls["fast_hessian"] = _starting_hessian(
        initial_hessian, fast, objective, start, delta_A)
    mode = (step.get("saddle") or {}).get("mode")
    x0 = objective.x0()
    saddle = restarted_saddle_search(
        "eigenvector", counted, x0, None if mode is None or np.size(mode) != x0.size
        else np.ravel(mode), settings, kind, 0, hessian)
    calls["saddle"] = saddle.force_calls
    energies = {name: run["energy_eV"] for name, run in minima.items()}
    record, verification, descent, frames = saddle_record(
        objective, saddle, kind, report, verify=True, descend=True,
        endpoints={name: run["atoms"] for name, run in minima.items()}, delta_A=delta_A,
        floor_meV=floor_meV, tag=tag, settings_fmax=settings.fmax, identity=identity,
        endpoint_energies=energies, descent_settings=descent_settings)
    after = barriers(record["energy_eV"], energies)
    moved = largest_displacement(x0, objective.x_of(frames["saddle"]))
    report.add(_shift(before, after, moved, tag))
    report.add(saddle_above_ends(dict(initial=after["initial_barrier_eV"],
                                      final=after["final_barrier_eV"]), tag))
    if open_shell:
        report.add(spin_coverage(calculator, [tag]))
    said = step.get("provenance") or {}
    comparison = dict(
        fast=dict(before, **({k: said[k] for k in ("calculator", "model") if k in said}
                             or calculator_record(fast))),
        refined=dict(after, **calculator_record(calculator)),
        change_eV={k.removesuffix("_eV"): None if before[k] is None else after[k] - before[k]
                   for k in after},
        saddle_moved_A=float(moved), force_calls=calls)
    images = [minima["initial"]["atoms"], frames["saddle"], minima["final"]["atoms"]]
    artifact = artifact_record(
        "transition_state", tag, objective, kind,
        dict(method="eigenvector", settings=asdict(settings), identity=identity,
             relax_settings=asdict(relax_settings),
             descent_settings=None if descent_settings is None else asdict(descent_settings),
             delta_A=delta_A, floor_meV=floor_meV,
             open_shell=open_shell, hessian="given" if initial_hessian is not None else
             "own" if fast is None else "fast calculator"), report,
        method="eigenvector", settings=asdict(settings), saddle=record,
        endpoint_energies_eV=energies, **after, verification=verification, descent=descent,
        band=None, comparison=comparison)
    artifact = write_artifact(artifact, workdir, tag, {**frames, "images": images})
    artifact.update(atoms=frames["saddle"], images=images, resolved_images=None,
                    start_images=[ends[0].copy(), start.copy(), ends[1].copy()])
    return artifact
