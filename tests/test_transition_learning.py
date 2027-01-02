"""Rounds of transitions, each chosen by what the ones before taught."""

import numpy as np
import pytest
from ase import Atoms

from srxnkit.networks import TransitionStore, choose_steps, learn_transitions


def ends(progress):
    return {k: Atoms("Cu", [[x, 0, h]]) for k, x, h in (
        ("initial", 0.0, 0.0), ("saddle", 2 * progress, 0.1), ("final", 2.0, 0.0))}


def searched(job):
    """A record as a search gives it; the barrier and the place of the saddle follow ``x``."""
    step, place = job
    good = step["number"] not in step["fails"]
    step["asked"].append((step["number"], place))
    return (dict(calculator="toy", slab="s", initial="a", final="a", channel="diffusion",
                 mechanism_detail="hop", sites=str(step["number"]), trusted=good,
                 failure=None if good else "barrierless", force_calls=10,
                 Ea_fwd_eV=0.5 + 0.2 * step["x"][0]), ends(0.5 + 0.1 * step["x"][0]))


def steps(fails=()):
    asked = []
    return [dict(number=i, x=[np.sin(i)], dE=0.1 * np.cos(i), fails=fails, asked=asked)
            for i in range(16)], asked


def test_every_step_is_measured_once_and_the_model_places_the_later_saddles(tmp_path):
    todo, asked = steps(fails=(1, 7))
    held = [dict(x=[v], dE=0.0, Ea=0.5 + 0.2 * v) for v in (-0.5, 0.5)]
    store = TransitionStore(tmp_path)
    found = learn_transitions(todo, searched, store, first=6, rounds=3, held=held)
    assert sorted(n for n, _ in asked) == list(range(16)) and len(store.records()) == 16
    assert [n for n, place in asked if place is None] == list(range(6))
    assert all(place[0] == pytest.approx(0.5 + 0.1 * np.sin(n), abs=0.02)
               for n, place in asked if place)
    assert found.failures == {"barrierless": 2} and len(found.known) == 14
    assert [(r["computed"], r["force_calls"]) for r in found.rounds] == [(6, 60), (5, 110), (5, 160)]
    assert found.rounds[-1]["held_out_mae_eV"] < 0.02


def test_rounds_go_on_in_order_until_there_is_enough_to_learn_from(tmp_path):
    todo, asked = steps(fails=range(8))
    found = learn_transitions(todo, searched, TransitionStore(tmp_path), first=4, rounds=4)
    assert [n for n, _ in asked[:8]] == list(range(8))
    assert found.model is not None and found.rounds[1]["known"] == 0
    assert found.rounds[-1]["held_out_mae_eV"] is None
    lost = learn_transitions(todo[:8], searched, TransitionStore(tmp_path), first=4, rounds=2)
    assert lost.model is None and lost.known == []


def test_steps_are_chosen_by_uncertainty_and_by_the_lower_bound():
    value, sd = [0.1, 0.5, 0.3, 0.9], [0.01, 0.3, 0.02, 0.4]
    assert choose_steps(value, sd, 2, deviations=0.0) == [0, 3]
    assert choose_steps(value, sd, 2, deviations=2.0) == [1, 3]
    assert choose_steps(value, sd, 9) == [0, 1, 2, 3]
