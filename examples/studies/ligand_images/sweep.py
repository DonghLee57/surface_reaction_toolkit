"""How often each numbering and way to make images gives a sound start.

    python examples/studies/ligand_images/sweep.py MOLECULE [--count 12] [--seed 100]

Each trial turns the molecule about a random axis by 30 to 180 degrees, moves
every atom by noise of 0.05 A (so that the ends are not copies) and numbers
the second end at random within its graph.  The cases of ``cases.py`` were
looked at while the method was written; these were not.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from cases import Case, molecule, shuffled, turned
from compare import compared


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("molecule")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()
    atoms, bonds = molecule(args.molecule)
    sound: dict = {}
    began = time.time()
    for seed in range(args.seed, args.seed + args.count):
        rng = np.random.default_rng(seed)
        axis, angle = rng.normal(size=3), rng.uniform(30, 180)
        final = turned(atoms, axis, angle)
        final.positions += rng.normal(scale=0.05, size=final.positions.shape)
        final, bonds_final = shuffled(final, bonds, seed)
        done = compared(Case(f"{args.molecule} {seed}", "", atoms, final, bonds, bonds_final),
                        skip_torn=True)
        for r in done["results"]:
            sound.setdefault((r["numbering"], r["images"]), []).append(r["sound"])
            if (r["numbering"], r["images"]) == ("by path", "ligands") and not r["sound"]:
                print(f"{args.molecule} seed {seed}, turned {angle:.0f}: contact"
                      f" {r['contact']:.2f}, metal {r['through_metal']:.2f},"
                      f" squeeze {r['squeeze']:.2f}")
    for (numbering, images), v in sound.items():
        print(f"{args.molecule:16} {numbering:12} {images:9} {sum(v):3} of {len(v)}")
    print(f"{args.molecule}: {(time.time() - began) / args.count:.1f} s a trial")


if __name__ == "__main__":
    main()
