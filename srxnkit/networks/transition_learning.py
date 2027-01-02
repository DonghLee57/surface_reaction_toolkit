"""Transitions computed in rounds, each chosen by what was learned from the rounds before.

:func:`learn_transitions` measures some steps, keeps every record in a store, learns the barrier
and the place of the saddle from the trusted ones, and chooses the next steps with them.  How a
step is measured and how the next are chosen are functions that are passed in, so the same loop
runs searches, or reads records computed before to compare two ways of choosing.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..atoms.transition_features import saddle_place
from ..surrogate.barrier_model import BarrierModel, error_measures

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from .transition_store import TransitionStore

__all__ = ["LearnedTransitions", "TransitionModel", "choose_steps", "learn_transitions"]

#: a barrier model needs as many
_FEWEST = 3


class TransitionModel:
    """The barrier of a step, and where its saddle is, learned from steps with trusted saddles.

    Each step is a mapping with ``x``, its descriptors, and ``dE``, its reaction energy; those it
    learns from also have ``Ea`` and ``place``, as :func:`~srxnkit.atoms.saddle_place` gives it.
    """

    def __init__(self, known: Sequence[Mapping]) -> None:
        x, dE = _inputs(known)
        self.barrier = BarrierModel().fit(x, dE, [k["Ea"] for k in known])
        self.place = [BarrierModel().fit(x, dE, [k["place"][i] for k in known]) for i in (0, 1)]

    def barriers(self, steps: Sequence[Mapping]) -> tuple[np.ndarray, np.ndarray]:
        """The barriers and their standard deviations."""
        return self.barrier.predict(*_inputs(steps))

    def places(self, steps: Sequence[Mapping]) -> list[tuple[float, float]]:
        """``(progress, lift_A)`` of each saddle, for :func:`~srxnkit.atoms.guessed_saddle`."""
        return list(zip(*(m.predict(*_inputs(steps))[0].tolist() for m in self.place),
                        strict=True))


def _inputs(steps: Sequence[Mapping]) -> tuple[np.ndarray, list]:
    return np.array([s["x"] for s in steps]), [s["dE"] for s in steps]


def choose_steps(value: ArrayLike, sd: ArrayLike, count: int, *,
                 deviations: float = 1.0) -> list[int]:
    """The numbers of ``count`` steps: half of them where the model knows least, half where the barrier
    may be lowest, by its lower confidence bound ``value - deviations * sd``."""
    value, sd = np.asarray(value, float), np.asarray(sd, float)
    unsure = [int(i) for i in np.argsort(-sd)[: count // 2]]
    low = [int(i) for i in np.argsort(value - deviations * sd) if i not in unsure]
    return sorted(unsure + low[: count - len(unsure)])


@dataclass(frozen=True)
class LearnedTransitions:
    """What :func:`learn_transitions` came to."""

    #: of the last round; ``None`` with fewer than three trusted steps
    model: TransitionModel | None
    #: the steps with trusted saddles, with ``Ea`` and ``place``
    known: list[dict]
    #: for each round the steps computed, trusted and known, the force calls so far, and the
    #: error on the held-out steps
    rounds: list[dict]
    #: how many searches failed, by reason
    failures: dict[str, int]


def learn_transitions(steps: Sequence[Mapping], measure: Callable[[tuple], tuple[dict, dict]],
                      store: TransitionStore, *, first: int, rounds: int,
                      held: Sequence[Mapping] = (),
                      choose: Callable[[np.ndarray, np.ndarray, int], Iterable[int]] = choose_steps,
                      run: Callable = map) -> LearnedTransitions:
    """Measure ``steps`` in ``rounds`` rounds, the ``first`` ones in the order they are in.

    ``steps`` -- mappings with ``x`` and ``dE``, and whatever ``measure`` needs.  ``measure`` takes
    ``(step, place)`` and returns ``(record, structures)``, as
    :func:`~.measured_transition.measure_transition` does; ``place`` is where the model expects the saddle,
    ``None`` in the first round.  ``choose`` takes the predicted barriers of the steps that are
    left, their standard deviations and a count, and returns numbers of steps.  ``held`` -- steps with a known
    ``Ea`` that are only predicted, for the report.  ``run`` -- ``map``, or that of a pool of processes.
    """
    now, left = list(steps[:first]), list(steps[first:])
    places: list = [None] * len(now)
    known, log, failures, calls, model = [], [], Counter(), 0, None
    for number in range(rounds):
        good = 0
        found = run(measure, list(zip(now, places, strict=True)))
        for step, (record, structures) in zip(now, found, strict=True):
            store.add(record, structures)
            calls += record.get("force_calls") or 0
            if not record["trusted"]:
                failures[record["failure"]] += 1
                continue
            good += 1
            known.append({**step, "Ea": record["Ea_fwd_eV"], "place": saddle_place(
                structures["initial"], structures["saddle"], structures["final"])})
        model = TransitionModel(known) if len(known) >= _FEWEST else None
        log.append(dict(round=number, computed=len(now), trusted=good, known=len(known),
                        force_calls=calls, **_error(model, held)))
        if not left:
            break
        count = int(np.ceil(len(left) / max(1, rounds - 1 - number)))
        if model is None:
            pick, places = list(range(min(count, len(left)))), [None] * min(count, len(left))
        else:
            pick = list(choose(*model.barriers(left), count))
            places = model.places([left[i] for i in pick])
        now = [left[i] for i in pick]
        left = [step for i, step in enumerate(left) if i not in set(pick)]
    return LearnedTransitions(model, known, log, dict(failures))


def _error(model: TransitionModel | None, held: Sequence[Mapping]) -> dict:
    if model is None or not held:
        return dict(held_out_mae_eV=None, within_2sd=None)
    seen = error_measures([s["Ea"] for s in held], *model.barriers(held))
    return dict(held_out_mae_eV=seen["mae"], within_2sd=seen["within_2sd"])
