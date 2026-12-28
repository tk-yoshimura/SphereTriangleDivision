"""Compact JSON serialization for the OctantMesh from octant_mesh.py.

An orbit of lattice indices under a verified axis-permutation subgroup is
stored only once. The N-dependent lattice indices, face connectivity and
exact axis corners are regenerated on load.

Default tolerance=0 makes serialization numerically lossless (float64 JSON
round-trip). A positive tolerance explicitly allows symmetrization within
that maximum Euclidean vertex displacement divided by the sphere radius.

Dependencies: NumPy and octant_mesh.py.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import permutations
import json
import os
from pathlib import Path
import tempfile
from typing import Literal

import numpy as np

from octant_mesh import (
    OctantMesh,
    _AxisOrbitLayout,
    _axis_orbits,
    _lattice_index,
    make_octant_mesh,
    validate_mesh,
)

Symmetry = Literal["auto", "s3", "c3", "xy", "xz", "yz", "none"]
SCHEMA = "octant-mesh-coordinates/v1"

_ID = (0, 1, 2)
_GROUPS = {
    "s3": tuple(permutations(range(3))),
    "c3": (_ID, (1, 2, 0), (2, 0, 1)),
    "xy": (_ID, (1, 0, 2)),
    "xz": (_ID, (2, 1, 0)),
    "yz": (_ID, (0, 2, 1)),
    "none": (_ID,),
}


@dataclass(frozen=True)
class SaveInfo:
    path: Path
    n: int
    radius: float
    symmetry: str
    total_vertices: int
    stored_vertices: int
    omitted_fixed_corners: bool
    max_relative_error: float  # max Euclidean displacement / radius
    tolerance: float

    @property
    def omitted_vertices(self) -> int:
        return self.total_vertices - self.stored_vertices

    @property
    def reduction_fraction(self) -> float:
        return self.omitted_vertices / self.total_vertices

    @property
    def max_absolute_error(self) -> float:
        return self.radius * self.max_relative_error


def _corner_mask(ijk: np.ndarray, n: int) -> np.ndarray:
    return (ijk == n).any(axis=1)


def _corner_xyz(ijk: np.ndarray, n: int, radius: float) -> np.ndarray:
    return (ijk == n).astype(float)*radius


def _symmetric_representatives(xyz: np.ndarray, n: int, radius: float,
                               layout: _AxisOrbitLayout) -> np.ndarray:
    """Group average in each representative frame; then restore unit norm.

    A stabilizer may interchange equal lattice indices. Force those Cartesian
    components to be identical (not merely close) before normalization.
    """
    rep = layout.average_representatives(xyz / radius)
    q = layout.indices
    for row, index in enumerate(q):
        stabilizer = [p for p in layout.permutations if np.array_equal(index[p], index)]
        remaining = set(range(3))
        while remaining:
            axis = min(remaining)
            orbit = sorted({int(p[axis]) for p in stabilizer})
            if len(orbit) > 1:
                rep[row, orbit] = rep[row, orbit].mean()
            remaining.difference_update(orbit)
    rep[q == 0] = 0.0
    rep /= np.linalg.norm(rep, axis=1, keepdims=True)
    rep *= radius
    # Corner values are known analytically and should not need storage.
    corners = _corner_mask(q, n)
    rep[corners] = _corner_xyz(q[corners], n, radius)
    return rep


def _check_tolerance(tolerance: float) -> float:
    if isinstance(tolerance, (bool, np.bool_)):
        raise ValueError("tolerance must be a finite nonnegative number")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tolerance must be a finite nonnegative number")
    return tol


@dataclass(frozen=True)
class _Candidate:
    symmetry: str
    coordinates: np.ndarray
    omit_corners: bool
    error: float


def _prepare_candidate(template: OctantMesh, xyz: np.ndarray, symmetry: str,
                       tolerance: float) -> _Candidate | None:
    layout = _axis_orbits(template.ijk, template.n, _GROUPS[symmetry])
    q = layout.indices
    exact = layout.is_exact(xyz)
    if exact:
        rep = xyz[layout.representatives].copy()
    elif tolerance > 0:
        rep = _symmetric_representatives(xyz, template.n, template.radius, layout)
    else:
        return None
    rebuilt = layout.expand(rep)
    if not layout.is_exact(rebuilt):
        raise RuntimeError("internal error: reconstruction is not exactly equivariant")
    # Under exact mode, compare elementwise: do not let norm underflow turn a
    # non-zero difference into an apparent exact match.
    if tolerance == 0:
        if not np.array_equal(rebuilt, xyz):
            return None
        error = 0.0
    else:
        error = float(np.max(np.linalg.norm((rebuilt-xyz)/template.radius, axis=1)))
        if error > tolerance:
            return None
    try:
        validate_mesh(replace(template, vertices=rebuilt))
    except ValueError:
        return None
    corner_reps = _corner_mask(q, template.n)
    omit_corners = np.array_equal(rep[corner_reps],
                                  _corner_xyz(q[corner_reps], template.n, template.radius))
    stored = rep[~corner_reps] if omit_corners else rep
    return _Candidate(symmetry, stored, bool(omit_corners), error)


def save_mesh_json(path: str | os.PathLike, mesh: OctantMesh, *,
                   symmetry: Symmetry = "auto", tolerance: float = 0.0,
                   overwrite: bool = False, indent: int | None = 2) -> SaveInfo:
    """Save compact representative vertex coordinates as UTF-8 JSON.

    symmetry:
        auto  -- choose the strongest eligible group (fewest stored vertices).
        s3    -- all six permutations of x,y,z; require this symmetry.
        c3    -- cyclic axis permutations only.
        xy/xz/yz -- interchange the specified pair of axes.
        none  -- no axis-permutation compression.

    tolerance:
        Maximum allowed Euclidean displacement of a reconstructed vertex,
        divided by radius. Zero is exact numeric reconstruction; e.g. 1e-6
        explicitly allows symmetrization by up to one part per million of R.
        No valid group at the requested tolerance raises ValueError, except
        auto, which falls back to a weaker group (ultimately none).

    The file stores n, radius, symmetry and representative coordinate rows,
    not the lattice indices or the faces. Exact axis corners are also omitted.
    Custom input ordering is canonicalized using lattice indices; output faces
    are always regenerated in the order of make_octant_mesh.

    overwrite=False prevents accidental replacement of an existing file.
    """
    validate_mesh(mesh)
    if not isinstance(symmetry, str) or symmetry.lower() not in (*_GROUPS, "auto"):
        raise ValueError("symmetry must be auto, s3, c3, xy, xz, yz, or none")
    symmetry = symmetry.lower()
    tol = _check_tolerance(tolerance)
    target = Path(path)
    if target.exists() and not overwrite:
        raise FileExistsError(target)

    # A user may supply a valid reordered mesh: canonicalize by ijk, not
    # floating point coordinates, before inferring any symmetry.
    template = make_octant_mesh(mesh.n, mesh.radius, initial="radial")
    xyz = np.empty((len(template.ijk), 3), dtype=float)
    xyz[_lattice_index(mesh.n, mesh.ijk)] = np.asarray(mesh.vertices, dtype=float)
    template = replace(template, initialization=str(mesh.initialization))

    if symmetry == "auto":
        candidate = _prepare_candidate(template, xyz, "s3", tol)
        if candidate is None:
            candidate = _prepare_candidate(template, xyz, "c3", tol)
        if candidate is None:
            possibles = [_prepare_candidate(template, xyz, g, tol)
                         for g in ("xy", "xz", "yz")]
            candidate = min((c for c in possibles if c is not None),
                            key=lambda c: (len(c.coordinates), c.error), default=None)
        if candidate is None:
            candidate = _prepare_candidate(template, xyz, "none", tol)
    else:
        candidate = _prepare_candidate(template, xyz, symmetry, tol)
    if candidate is None:
        raise ValueError(f"Cannot reproduce a valid {symmetry} mesh within "
                         f"tolerance={tol:g}; use auto, none, or an explicitly larger tolerance.")

    info = SaveInfo(target, int(mesh.n), float(mesh.radius), candidate.symmetry,
                    len(xyz), len(candidate.coordinates), candidate.omit_corners,
                    candidate.error, tol)
    payload = {
        "schema": SCHEMA,
        "n": info.n,
        "radius": info.radius,
        "symmetry": info.symmetry,
        "omit_fixed_corners": info.omitted_fixed_corners,
        "initialization": template.initialization,
        "vertex_count": info.total_vertices,
        "representative_count": info.stored_vertices,
        "tolerance_relative_to_radius": info.tolerance,
        "max_relative_reconstruction_error": info.max_relative_error,
        "coordinates": candidate.coordinates.tolist(),
    }
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False,
                            indent=indent) + "\n"
    if not overwrite:
        with target.open("x", encoding="utf-8") as file:
            file.write(serialized)
    else:
        # Write a complete temporary file first; replace atomically.
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                    dir=target.parent, prefix=f".{target.name}.", suffix=".tmp",
                    delete=False) as file:
                temporary = Path(file.name)
                file.write(serialized)
            os.replace(temporary, target)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    return info


def load_mesh_json(path: str | os.PathLike) -> OctantMesh:
    """Read a compact v1 JSON file and regenerate all vertices and faces.

    The reconstructed mesh uses physical Cartesian coordinates and the
    standard (i,j,k) ordering of octant_mesh.make_octant_mesh. Geometry,
    exact advertised symmetry, and mesh connectivity are checked.
    """
    with Path(path).open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError(f"Expected JSON schema {SCHEMA!r}")

    n = data.get("n")
    radius = data.get("radius")
    symmetry = data.get("symmetry")
    omit = data.get("omit_fixed_corners")
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    if isinstance(radius, bool) or not isinstance(radius, (int, float)) or not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    if not isinstance(symmetry, str) or symmetry not in _GROUPS:
        raise ValueError("invalid symmetry subgroup")
    if type(omit) is not bool:
        raise ValueError("omit_fixed_corners must be a boolean")
    tol = _check_tolerance(data.get("tolerance_relative_to_radius", 0.0))
    error = _check_tolerance(data.get("max_relative_reconstruction_error", 0.0))
    if error > tol:
        raise ValueError("recorded reconstruction error exceeds tolerance")

    template = make_octant_mesh(n, float(radius), initial="radial")
    layout = _axis_orbits(template.ijk, n, _GROUPS[symmetry])
    q = layout.indices
    corner_reps = _corner_mask(q, n)
    stored_rows = ~corner_reps if omit else np.ones(len(q), dtype=bool)
    expected = int(stored_rows.sum())
    if data.get("vertex_count") != len(template.ijk) or data.get("representative_count") != expected:
        raise ValueError("vertex or representative count is inconsistent with n and symmetry")
    raw = data.get("coordinates")
    if not isinstance(raw, list) or len(raw) != expected:
        raise ValueError("wrong number of representative coordinates")
    if any(not isinstance(row, list) or len(row) != 3 or
           any(type(x) not in (int, float) for x in row) for row in raw):
        raise ValueError("each representative must have exactly three numeric coordinates")
    stored = np.asarray(raw, dtype=float).reshape(expected, 3)
    if not np.isfinite(stored).all():
        raise ValueError("nonfinite coordinates")
    rep = np.empty((len(q), 3), dtype=float)
    if omit:
        rep[corner_reps] = _corner_xyz(q[corner_reps], n, float(radius))
    rep[stored_rows] = stored
    xyz = layout.expand(rep)
    if not layout.is_exact(xyz):
        raise ValueError("stored representatives violate the declared symmetry")
    saved_initialization = data.get("initialization", "")
    if not isinstance(saved_initialization, str):
        raise ValueError("initialization metadata must be a string")
    mesh = replace(template, vertices=xyz, initialization=saved_initialization)
    validate_mesh(mesh)
    return mesh


# Convenient aliases for code that already imports a mesh I/O module.
save_mesh = save_mesh_json
load_mesh = load_mesh_json
