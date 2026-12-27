"""Layer groups and adsorption sites against the textbook facets.

Group orders: p3m1 (fcc(111), hcp(0001)) 6, p4mm (fcc(100)) 8, p2mm (fcc(110),
bcc(110)) 4, and the 3D group of fcc 48.  Site sets: the four (111) sites with
fcc and hcp told apart by the layer beneath, the four-fold hollow on (100),
the short and long bridges on (110), and the pseudo-three-fold hollow pair
on bcc(110).
"""

import numpy as np
import pytest
from every_case import every

pytest.importorskip("ase")
from ase.build import (
    add_adsorbate,
    bcc110,
    fcc100,
    fcc110,
    fcc111,
    hcp0001,
)

from srxnkit.surfaces.adsorption_sites import find_adsorption_sites
from srxnkit.symmetry import (
    from_atoms,
    layer_operations,
    orbits,
    stabilizer,
)


def _slab(builder, size=(1, 1, 4), **kw):
    return builder(kw.pop("symbol", "Pt"), size, vacuum=7.0, **kw)


@every("builder,kw,order", [
    (fcc111, dict(a=3.92), 6), (fcc100, dict(a=3.92), 8), (fcc110, dict(a=3.92), 4),
    (bcc110, dict(symbol="Fe"), 4), (hcp0001, dict(symbol="Ru"), 6),
])
def test_layer_group_orders(builder, kw, order):
    assert len(layer_operations(*from_atoms(_slab(builder, **kw)))) == order


def test_an_adsorbate_reduces_the_group_to_its_site_symmetry():
    slab = _slab(fcc111, (3, 3, 4), a=3.92)
    add_adsorbate(slab, "H", 0.9, "fcc")
    ops = layer_operations(*from_atoms(slab))
    assert len(ops) == 6 and ops[0].is_identity
    h = len(slab) - 1
    assert len(stabilizer(ops, h)) == 6
    # the 9 top-layer atoms split into orbits around the H: 3 + 3 + 3
    labels = orbits(ops, len(slab))
    top = np.flatnonzero(slab.positions[:, 2] > slab.positions[:-1, 2].max() - 0.1)
    top = top[top != h]
    assert sorted(np.unique(labels[top], return_counts=True)[1]) == [3, 3, 3]


@every("builder,kw,expected", [
    (fcc111, dict(a=3.92), {("top1", 1), ("bridge2", 3), ("hollow3-L2", 1),
                            ("hollow3-L1", 1)}),
    (fcc100, dict(a=3.92), {("top1", 1), ("bridge2", 2), ("hollow4-L1", 1)}),
    (fcc110, dict(a=3.92), {("top1", 1), ("bridge2-2.77A", 1), ("bridge2-3.92A", 1),
                            ("hollow4-L1", 1)}),
    (bcc110, dict(symbol="Fe"), {("top1", 1), ("bridge2-2.87A", 1),
                                 ("bridge2-2.49A", 2), ("hollow3", 2)}),
])
def test_site_sets_of_the_low_index_facets(builder, kw, expected):
    x, cell, z = from_atoms(_slab(builder, **kw))
    sites = find_adsorption_sites(x, cell, z, operations=layer_operations(x, cell, z))
    assert {(s.label, s.multiplicity) for s in sites} == expected
    # one label per orbit: a set of pairs would hide two orbits named alike
    assert len({s.orbit for s in sites}) == len({s.label for s in sites})


def test_sites_do_not_depend_on_round_off():
    """A slab read back from a file differs by ~1e-9 A; that once added two
    spurious sites from sliver triangles along the replicated net's edge."""
    slab = fcc111("Pt", size=(2, 2, 3), a=3.92, vacuum=7.0)
    clean = find_adsorption_sites(slab.positions, slab.cell, slab.numbers)
    for seed in range(3):
        noisy = slab.positions + np.random.default_rng(seed).normal(
            scale=1e-8, size=slab.positions.shape)
        sites = find_adsorption_sites(noisy, slab.cell, slab.numbers)
        assert sorted(s.label for s in sites) == sorted(s.label for s in clean)
