# EMerge is an open source Python based FEM EM simulation module.
# Copyright (C) 2025  Robert Fennis.

# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU General Public License
# as published by the Free Software Foundation; either version 2
# of the License, or (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program; if not, see
# <https://www.gnu.org/licenses/>.

# Last Cleanup: 2026-03-XX
from .microwave_data import MWField
import numpy as np
from loguru import logger
from emr.adaptive_mesh import compute_error_single


def print_sparam_matrix(pre: str, S: np.ndarray):
    """
    Print an N x N complex S-parameter matrix in dB∠deg format.
    Magnitude in dB rounded to 2 decimals, phase in degrees with 1 decimal.
    """
    S = np.asarray(S)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError("S must be a square (N x N) complex matrix")

    N = S.shape[0]
    logger.debug(pre + "S-parameter matrix (dB ∠ deg):")

    for i in range(N):
        row_str = []
        for j in range(N):
            mag_db = 20 * np.log10(np.abs(S[i, j]) + np.finfo(float).eps)
            phase_deg = np.degrees(np.angle(S[i, j]))
            row_str.append(f"{mag_db:6.2f} dB ∠ {phase_deg:6.1f}°")
        logger.debug(" | ".join(row_str))


def compute_convergence(Sold: np.ndarray, Snew: np.ndarray) -> float:
    """
    Return a single scalar: max |Snew - Sold|.
    Works for shapes (N,N) or (..., N, N); reduces over all axes.
    """

    Sold = np.asarray(Sold)
    Snew = np.asarray(Snew)
    print_sparam_matrix("Old:", Sold)
    print_sparam_matrix("New", Snew)
    if Sold.shape != Snew.shape:
        raise ValueError("Sold and Snew must have identical shapes")
    # amp_conv = float(np.abs(np.abs(Snew) - np.abs(Sold)).max())
    mag_conv = float(np.abs(np.abs(Snew) - np.abs(Sold)).max())
    amp_conv = float(np.abs(Snew - Sold).max())
    phase_conv = (
        float(np.abs(np.angle(Sold / Snew)).max()) * 180 / np.pi
    )
    return amp_conv, mag_conv, phase_conv


def compute_error_estimate(
    field: MWField, pec_tris: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Top level function to compute the EM error of a field solution.

    Args:
        field (MWField): The MWField object to analyse
        pec_tris (list[int]): A list of triangles that ought to be considered PEC (non-neighbouring.)

    Returns:
        np.ndarray, np.ndarray: The error estimate in an (Ntet,) float array and the tetrahedral size value.
    """
    mesh = field.mesh

    nodes = mesh.nodes
    tris = mesh.tris
    tets = mesh.tets
    edges = mesh.edges
    centers = mesh.centers

    As = mesh.areas
    tet_to_edge = mesh.tet_to_edge
    tet_to_tri = mesh.tet_to_tri
    tri_centers = mesh.tri_centers
    tri_to_tet = mesh.tri_to_tet
    tet_to_field = field.basis.tet_to_field
    dofcodes3d = field.basis.dofcodes3d  # NEW: needed for generic DOF dispatch
    er = field._der
    ur = field._dur

    Ls = mesh.edge_lengths

    pec_tris = np.sort(np.unique(np.array(pec_tris))).astype(np.int64)

    errors = []
    for key in field._fields.keys():
        excitation = field._fields[key]
        error, sizes = compute_error_single(
            nodes,
            tets,
            tris,
            edges,
            centers,
            excitation,
            Ls,
            As,
            tet_to_edge,
            tet_to_tri,
            tri_centers,
            tri_to_tet,
            tet_to_field,
            er,
            ur,
            pec_tris,
            field.k0,
            dofcodes3d,
        )
        errors.append(error)

    error = np.max(np.array(errors), axis=0)
    return error, sizes


# [Written by Claude]
def compute_error_per_excitation(field: MWField, pec_tris: list[int]) -> tuple[list, np.ndarray]:
    """The residual error indicator of every excitation of a field solution.

    Returns:
        (keys, errors): the excitation keys and an (n_excitations, n_tets) array.
    """
    mesh = field.mesh
    pec_tris = np.sort(np.unique(np.array(pec_tris))).astype(np.int64)
    keys, errors = [], []
    for key, excitation in field._fields.items():
        error, _ = compute_error_single(
            mesh.nodes, mesh.tets, mesh.tris, mesh.edges, mesh.centers, excitation, mesh.edge_lengths, mesh.areas,
            mesh.tet_to_edge, mesh.tet_to_tri, mesh.tri_centers, mesh.tri_to_tet, field.basis.tet_to_field,
            field._der, field._dur, pec_tris, field.k0, field.basis.dofcodes3d,
        )
        keys.append(key)
        errors.append(np.asarray(error))
    return keys, np.array(errors)


# [Written by Claude]
def combine_indicators(errors: np.ndarray, keys: list, mode: str = "goal", targets=None) -> np.ndarray:
    """Combine the per-excitation indicators of one frequency into one refinement indicator per tet.

    "max": the largest indicator of any excitation (the field is poor somewhere, whatever it is used for).

    "goal": goal oriented, for the S-parameters. With the solution of port i as the adjoint of S_ij (reciprocity),
    the error of S_ij is bounded by Σ_K η_K(E_j)·η_K(E_i), the local residual of the excited field times the local
    error of the adjoint field. The indicator is √(Σ_(i,j) η_i·η_j) over the target pairs, so it scales like η
    (as the refinement assumes). All pairs by default (= Σ_i η_i); targets=[(2, 1)] adapts for S21 only: then a
    region only matters if both port 1 and port 2 fields have error there.

    Args:
        errors: (n_excitations, n_tets)
        keys: The excitation key (port number) of every row
        mode: "goal" or "max"
        targets: Optional list of (i, j) port pairs.
    """
    if mode == "max":
        return np.max(errors, axis=0)
    if mode != "goal":
        raise ValueError(f"Unknown error indicator {mode!r}, use 'goal' or 'max'.")
    if targets is None:
        return np.sum(errors, axis=0)
    row = {k: n for n, k in enumerate(keys)}
    total = np.zeros(errors.shape[1])
    used = 0
    for i, j in targets:
        if i in row and j in row:
            total += errors[row[i]] * errors[row[j]]
            used += 1
    if used == 0:
        logger.warning(f"None of the target S-parameters {targets} has both ports excited; using all ports.")
        return np.sum(errors, axis=0)
    return np.sqrt(total)