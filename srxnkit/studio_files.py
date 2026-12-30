"""What a step of a workflow is given beside its parameters: :class:`StepFiles`, to read and
write with, and :func:`loaded_calculator`, the calculators it may use."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from .studio_workflow import check_calculator
from .validation.verdicts import GuardReport

if TYPE_CHECKING:
    from ase import Atoms

    from .atoms import MLIPHandle

__all__ = ["StepFiles", "loaded_calculator"]


class StepFiles(Protocol):
    """What a task is given beside its parameters."""

    report: GuardReport
    #: what :func:`srxnkit.atoms.load_umlip` says of each calculator used
    potentials: list
    #: what each step before kept for a later one, ``{number of the step: (task, record)}``
    kept: dict
    #: the number of this step, and the folder of the results
    step: int
    out: Path

    def say(self, text: str) -> None:
        """A line of the log."""

    def structure(self, value: str) -> Atoms:
        """The one structure ``value`` names."""

    def structures(self, value: str) -> list:
        """Every frame of what ``value`` names."""

    def output(self, name: str, atoms: Atoms | list) -> str:
        """Write a structure, or the frames of a list, for the steps after; its path below
        :attr:`out`."""

    def rows(self, rows: Sequence[Mapping]) -> None:
        """Rows of the main table."""

    def data(self, name: str) -> Path:
        """Where the data file ``name`` goes."""


def loaded_calculator(files: StepFiles, spec: str, device: str) -> MLIPHandle:
    """The calculator ``spec`` names, once more held to the ones allowed."""
    from .atoms import load_umlip
    check_calculator(spec)
    files.say(f"loading {spec}")
    handle = load_umlip(spec, device="auto" if spec == "emt" else device)
    files.potentials.append(handle.provenance)
    return handle
