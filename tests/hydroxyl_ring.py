"""A toy hydroxylated surface as a bare graph, and molecules that react on it or
alone, shared by the tests of `reactions` and `networks`."""

from collections import Counter

from srxnkit.graphs.elements import STANDARD_VALENCE
from srxnkit.reactions import Molecule, NetworkState

N_RING = 4
AL, O, H = range(4), range(4, 8), range(8, 12)
FRAMEWORK = set(AL) | set(O)


def ring_surface():
    symbols = {**{i: "Al" for i in AL}, **{i: "O" for i in O}, **{i: "H" for i in H}}
    bonds = [(i, (i + 1) % N_RING) for i in AL]
    bonds += [(i, i + 4) for i in AL] + [(i + 4, i + 8) for i in AL]
    return NetworkState.from_graph(symbols, bonds)


def ring_operations():
    """The dihedral group of the ring as permutations of the 12 atoms."""
    perms = []
    for k in range(N_RING):
        for mirror in (False, True):
            m = [((-i if mirror else i) + k) % N_RING for i in range(N_RING)]
            perms.append(m + [x + 4 for x in m] + [x + 8 for x in m])
    return perms


def tma():
    symbols = {0: "Al", 1: "C", 2: "C", 3: "C"}
    bonds = [(0, 1), (0, 2), (0, 3)]
    n = 4
    for c in (1, 2, 3):
        for _ in range(3):
            symbols[n] = "H"
            bonds.append((c, n))
            n += 1
    return Molecule.from_graph({"symbols": symbols, "bonds": bonds}, center=0)


def ticl4():
    return Molecule.from_graph({"symbols": {0: "Ti", 1: "Cl", 2: "Cl", 3: "Cl", 4: "Cl"},
                                "bonds": [(0, k) for k in range(1, 5)]}, center=0)


def methylimido_chloride():
    """Cl-Mo=N-CH3: the imido N has two bonds (Mo, C), one short of three."""
    symbols = {0: "Mo", 1: "N", 2: "C", 3: "H", 4: "H", 5: "H", 6: "Cl"}
    bonds = [(0, 1), (1, 2), (2, 3), (2, 4), (2, 5), (0, 6)]
    return Molecule.from_graph({"symbols": symbols, "bonds": bonds}, center=0)


def ether():
    """Dimethyl ether, CH3-O-CH3."""
    symbols = {0: "O", 1: "C", 2: "C", **{k: "H" for k in range(3, 9)}}
    bonds = [(0, 1), (0, 2)] + [(1, k) for k in (3, 4, 5)] + [(2, k) for k in (6, 7, 8)]
    return Molecule.from_graph({"symbols": symbols, "bonds": bonds}, center=0)


def graph(symbols, bonds, center=0, bare=()):
    """A Molecule from ``symbols`` (a list) and heavy-atom bonds; hydrogens
    fill every C, N, O to its valence except the atoms in ``bare``."""
    sym = dict(enumerate(symbols))
    deg = Counter()
    for i, j in bonds:
        deg[i] += 1
        deg[j] += 1
    bonds, n = list(bonds), len(sym)
    for i, s in list(sym.items()):
        if s not in ("C", "N", "O") or i in bare:
            continue
        for _ in range(STANDARD_VALENCE[s] - deg[i]):
            sym[n] = "H"
            bonds.append((i, n))
            n += 1
    return Molecule.from_graph({"symbols": sym, "bonds": bonds}, center)


def mo_amido_imido():
    """Cl2Mo(NMe2)(=NtBu): Mo 0; amide N 1 (C 2, 3); imido N 4 (C 5, methyls
    6-8).  The imido N has two bonds, short of three: free, it is on Mo."""
    return graph(["Mo", "N", "C", "C", "N", "C", "C", "C", "C", "Cl", "Cl"],
                 [(0, 1), (1, 2), (1, 3), (0, 4), (4, 5), (5, 6), (5, 7), (5, 8),
                  (0, 9), (0, 10)], bare=(4,))


def ethyl_acetate():
    """CH3-C(=O)-O-CH2-CH3: acyl C 0 (methyl), carbonyl C 1, carbonyl O 2,
    ester O 3, CH2 4, CH3 5; the carbonyl O and C bare (their pi bond)."""
    return graph(["C", "C", "O", "O", "C", "C"],
                 [(0, 1), (1, 2), (1, 3), (3, 4), (4, 5)], bare=(1, 2))
