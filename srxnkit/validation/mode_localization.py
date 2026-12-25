"""How many atoms a mode moves, and how alike two modes are: measures of
mass-weighted vectors, whatever Hessian they came from."""

from __future__ import annotations

import numpy as np

__all__ = ["inverse_participation_ratio", "mac_matrix", "participation"]


def participation(vector: np.ndarray) -> np.ndarray:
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


def inverse_participation_ratio(p_j: np.ndarray) -> float:
    """``IPR = sum_j P_j^2``, in ``[1/n, 1]``.  ``1/IPR`` atoms participate."""
    p = np.asarray(p_j, float)
    return float(np.einsum("j,j->", p, p))


def mac_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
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
