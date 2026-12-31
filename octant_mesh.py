"""Area-variance minimization of a triangular mesh of the spherical octant.

All optimization is carried out on the unit sphere. Public vertex coordinates
and reported triangle areas use the physical radius given to make_octant_mesh.
Dependencies: NumPy. Matplotlib is needed only for plotting.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class OctantMesh:
    n: int
    radius: float
    vertices: Array  # (V, 3), physical coordinates
    faces: Array     # (N², 3), consistently outward oriented
    ijk: Array       # (V, 3), nonnegative indices with sum N
    initialization: str = ""

    @property
    def areas(self) -> Array:
        return face_areas(self.vertices, self.faces)


@dataclass(frozen=True)
class Iteration:
    iteration: int
    objective: float    # 0.5 * sum((N² * (unit_area - mean(unit_area)))²)
    variance: float     # physical planar area variance
    cv: float           # standard deviation / mean (dimensionless)
    scaled_gradient: float
    alpha: float = 0.0
    damping: float = 0.0
    relative_step: float = 0.0


@dataclass(frozen=True)
class OptimizationResult:
    initial_mesh: OctantMesh
    mesh: OctantMesh
    history: tuple[Iteration, ...]
    converged: bool
    message: str

    @property
    def n_iter(self) -> int:
        return len(self.history) - 1


def _row_unit(x: Array) -> Array:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _lattice_index(n: int, ijk: Array) -> Array:
    coordinates = np.asarray(ijk, dtype=np.int64)
    i, j = coordinates[..., 0], coordinates[..., 1]
    return i * (n + 1) - i * (i - 1) // 2 + j


@dataclass(frozen=True)
class _AxisOrbitLayout:
    """Axis-permutation orbits of a valid lattice in its current vertex order."""

    representatives: Array
    indices: Array
    slots: Array
    inverse: Array
    maps: Array
    permutations: Array
    inverse_permutations: Array

    def expand(self, coordinates: Array) -> Array:
        return np.take_along_axis(coordinates[self.slots], self.inverse, axis=1)

    def is_exact(self, vertices: Array) -> bool:
        return all(
            np.array_equal(vertices[ids], vertices[:, axes])
            for ids, axes in zip(self.maps, self.permutations)
        )

    def average_representatives(self, vertices: Array) -> Array:
        aligned = [
            vertices[ids[self.representatives]][:, inverse]
            for ids, inverse in zip(self.maps, self.inverse_permutations)
        ]
        return np.mean(np.stack(aligned), axis=0)


def _axis_orbits(ijk: Array, n: int, permutations) -> _AxisOrbitLayout:
    axes = np.asarray(permutations, dtype=np.int64)
    inverse = np.argsort(axes, axis=1)
    actual = np.empty(len(ijk), dtype=np.int64)
    actual[_lattice_index(n, ijk)] = np.arange(len(ijk))
    canonical = np.stack([_lattice_index(n, ijk[:, p]) for p in axes])
    to_rep = canonical.argmin(axis=0)
    unique, slots = np.unique(canonical.min(axis=0), return_inverse=True)
    representatives = actual[unique]
    return _AxisOrbitLayout(
        representatives, ijk[representatives], slots, inverse[to_rep],
        actual[canonical], axes, inverse,
    )


def _octant_topology(n: int) -> tuple[Array, Array]:
    """Return canonical lattice indices and outward-oriented faces."""
    rows = np.arange(n + 1, dtype=np.int64)
    i = np.repeat(rows, n + 1 - rows)
    vertices = np.arange(len(i), dtype=np.int64)
    j = vertices - (i * (n + 1) - i * (i - 1) // 2)
    k = n - i - j
    next_row = vertices + n + 1 - i
    first = np.column_stack((vertices, next_row, vertices + 1))
    second = np.column_stack((next_row, next_row + 1, vertices + 1))
    faces = np.stack((first, second), axis=1)[np.column_stack((k >= 1, k >= 2))]
    return np.column_stack((i, j, k)), faces


def _polar_pair_terms(a: Array, b: Array, n: int) -> tuple[Array, Array, Array]:
    total = a + b
    tau = total / n
    tau_squared = tau * tau
    phi = (np.pi / 2) * np.divide(b, total, out=np.zeros_like(tau), where=total != 0)
    rho = tau * np.sqrt(2 - tau_squared)
    return rho * np.cos(phi), rho * np.sin(phi), 1 - tau_squared


def _polar_coordinates(ijk: Array, n: int) -> Array:
    """Evaluate the polar chart before normalization or symmetry averaging."""
    i, j, _ = ijk.T
    xyz = np.column_stack(_polar_pair_terms(i, j, n))
    xyz[ijk == 0] = 0.0
    return xyz


def _fix_rep_coordinates(raw: Array, q: Array) -> Array:
    """Project to the stabilizer and boundary subspace, then normalize."""
    p = np.array(raw, dtype=float, copy=True)
    allowed = q > 0
    p[~allowed] = 0.0
    fixed = np.all(~allowed | (q == q.max(axis=1, keepdims=True)), axis=1)
    for a, b in ((0, 1), (1, 2), (0, 2)):
        tied = ~fixed & allowed[:, a] & (q[:, a] == q[:, b])
        mean = (p[tied, a] + p[tied, b]) / 2
        p[tied, a] = mean
        p[tied, b] = mean
    # Corners, edge midpoints, and the center have fixed coordinates.
    p[fixed] = allowed[fixed] / np.sqrt(allowed[fixed].sum(axis=1, keepdims=True))
    p[~fixed] = _row_unit(p[~fixed])
    return p


def _polar_representatives(q: Array, n: int) -> Array:
    """Evaluate the symmetric Polar initializer at representative lattice indices."""
    i, j, k = q.T
    c_ij, s_ij, z_ij = _polar_pair_terms(i, j, n)
    c_jk, s_jk, z_jk = _polar_pair_terms(j, k, n)
    c_ki, s_ki, z_ki = _polar_pair_terms(k, i, n)
    # The common factor 1/3 cancels in spherical normalization.
    raw = np.column_stack((c_ij + z_jk + s_ki, s_ij + c_jk + z_ki, z_ij + s_jk + c_ki))
    return _fix_rep_coordinates(raw, q)


def _mesh_dimensions(n: int, radius: float) -> tuple[int, float]:
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    radius = float(radius)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    return int(n), radius


def make_octant_mesh(n: int, radius: float = 1.0) -> OctantMesh:
    """Construct the N²-face mesh using a single polar chart."""
    n, radius = _mesh_dimensions(n, radius)
    ijk, faces = _octant_topology(n)
    xyz = radius * _row_unit(_polar_coordinates(ijk, n))
    mesh = OctantMesh(n, radius, xyz, faces, ijk, "polar")
    validate_mesh(mesh)
    return mesh


def face_areas(vertices: Array, faces: Array) -> Array:
    """Euclidean planar triangle areas (not spherical excess)."""
    a, b, c = np.asarray(vertices)[np.asarray(faces)].transpose(1, 0, 2)
    return 0.5*np.linalg.norm(np.cross(b-a, c-a), axis=1)


def area_stats(mesh: OctantMesh) -> dict[str, float]:
    """Population statistics of the physical planar triangle areas."""
    a = mesh.areas
    mean = float(a.mean())
    std = float(a.std())
    return {"total_area": float(a.sum()), "mean": mean, "std": std,
            "variance": std**2, "cv": std/mean,
            "min": float(a.min()), "max": float(a.max())}


def _det_faces(p: Array, faces: Array) -> Array:
    a, b, c = p[faces].transpose(1, 0, 2)
    return np.einsum("ij,ij->i", a, np.cross(b, c))


def _boundary_sequences(ijk: Array) -> list[tuple[Array, Array]]:
    """For each edge, sort from one corner to the other by its lattice index."""
    sequences = []
    for axis in range(3):
        other = np.flatnonzero(np.arange(3) != axis)
        ids = np.flatnonzero(ijk[:,axis] == 0)
        ids = ids[np.argsort(ijk[ids,other[1]])]
        sequences.append((ids, other))
    return sequences


def _feasible(p: Array, faces: Array, ijk: Array,
              boundary: list[tuple[Array, Array]], det_floor: float) -> bool:
    if not np.isfinite(p).all():
        return False
    if np.any(p[ijk > 0] <= 0) or np.any(p[ijk == 0] != 0):
        return False
    if np.any(_det_faces(p, faces) <= det_floor):
        return False
    for ids, (a, b) in boundary:
        angle = np.arctan2(p[ids,b], p[ids,a])
        if np.any(np.diff(angle) <= 0):
            return False
    return True


def validate_mesh(mesh: OctantMesh, atol: float = 1e-10) -> None:
    """Raise ValueError if geometry, indexing or the generated topology is invalid."""
    n = mesh.n
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("invalid n")
    if not np.isfinite(mesh.radius) or mesh.radius <= 0:
        raise ValueError("invalid radius")
    p = np.asarray(mesh.vertices, dtype=float)/mesh.radius
    f, ijk = np.asarray(mesh.faces), np.asarray(mesh.ijk)
    v = (n+1)*(n+2)//2
    if p.shape != (v,3) or ijk.shape != (v,3) or f.shape != (n*n,3):
        raise ValueError("unexpected number or shape of vertices/faces")
    if not np.issubdtype(ijk.dtype, np.integer) or np.any(ijk < 0) or np.any(ijk.sum(axis=1) != n):
        raise ValueError("invalid lattice indices")
    vertex_ids = _lattice_index(n, ijk)
    if len(np.unique(vertex_ids)) != v:
        raise ValueError("duplicate lattice indices")
    if not np.issubdtype(f.dtype, np.integer) or np.any(f < 0) or np.any(f >= v):
        raise ValueError("invalid face indices")
    _, expected = _octant_topology(n)
    # Compare canonical face IDs independently of input vertex and face order.
    actual = np.sort(vertex_ids[f], axis=1)
    expected = np.sort(expected, axis=1)
    actual_order = np.lexsort(actual.T[::-1])
    expected_order = np.lexsort(expected.T[::-1])
    if not np.array_equal(actual[actual_order], expected[expected_order]):
        raise ValueError("unexpected mesh connectivity")
    if not np.allclose(np.linalg.norm(p,axis=1), 1, atol=atol, rtol=0):
        raise ValueError("vertices must lie on the sphere")
    if not _feasible(p, f, ijk, _boundary_sequences(ijk), 0.0):
        raise ValueError("invalid boundary order, octant constraint, or face orientation")


def _area_gradients(p: Array, faces: Array):
    a, b, c = p[faces].transpose(1, 0, 2)
    q = np.cross(b-a,c-a)
    length = np.linalg.norm(q,axis=1)
    if np.any(length <= 0):
        raise ValueError("degenerate triangle")
    normal = q/length[:,None]
    gradients = np.stack((np.cross(b-c,normal),
                          np.cross(c-a,normal),
                          np.cross(a-b,normal)),axis=1)*0.5
    return length*0.5, gradients


def _edges(f: Array) -> Array:
    return np.unique(np.sort(np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1),axis=0)


def _edge_lengths(p: Array, edges: Array) -> Array:
    h = np.full(len(p),np.inf)
    length = np.linalg.norm(p[edges[:,0]]-p[edges[:,1]],axis=1)
    np.minimum.at(h,edges[:,0],length)
    np.minimum.at(h,edges[:,1],length)
    return h


def plot_area_comparison(result: OptimizationResult, *, mode: Literal["3d","index"] = "3d",
                         cmap: str = "viridis", figsize=(11.5,5), elev=28., azim=45.):
    """Plot both meshes with exactly one shared physical face-area color scale.

    mode='3d' renders actual planar facets on the spherical octant.
    mode='index' draws the topological triangular index domain, not a projection
    of the physical sphere, so every face is visible without occlusion.
    Returns a Matplotlib Figure; it does not call show().
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import PolyCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    if mode not in ("3d","index"):
        raise ValueError("mode must be '3d' or 'index'")
    meshes = (result.initial_mesh,result.mesh)
    areas = [m.areas for m in meshes]
    lo, hi = min(a.min() for a in areas), max(a.max() for a in areas)
    if hi <= lo:
        shift = max(abs(lo)*1e-6, np.finfo(float).tiny)
        lo,hi = lo-shift,hi+shift
    norm = Normalize(vmin=lo,vmax=hi)
    color = plt.get_cmap(cmap)
    fig = plt.figure(figsize=figsize,layout="constrained")
    axes = []
    for i,(mesh,a) in enumerate(zip(meshes,areas)):
        ax = fig.add_subplot(1,2,i+1,projection="3d" if mode=="3d" else None)
        axes.append(ax)
        face_colors = color(norm(a))
        lw = max(0.05,min(0.4,5/mesh.n))
        if mode == "3d":
            poly = Poly3DCollection(mesh.vertices[mesh.faces],facecolors=face_colors,
                                    edgecolors=(0.15,0.15,0.15,0.65),linewidths=lw)
            ax.add_collection3d(poly)
            ax.set(xlim=(0,mesh.radius),ylim=(0,mesh.radius),zlim=(0,mesh.radius),
                   xlabel="x",ylabel="y")
            # Avoid colliding 1.0 labels where the x and y axes meet.
            ticks = np.linspace(0,mesh.radius,5)
            ax.set_xticks(ticks[:-1]); ax.set_yticks(ticks[:-1]); ax.set_zticks(ticks)
            ax.text2D(0.025,0.88,"z",transform=ax.transAxes,ha="center",va="center")
            ax.set_box_aspect((1,1,1))
            ax.view_init(elev=elev,azim=azim)
        else:
            i_idx,j_idx,k_idx = mesh.ijk.T/mesh.n
            xy = np.column_stack((j_idx+0.5*k_idx,np.sqrt(3)*0.5*k_idx))
            poly = PolyCollection(xy[mesh.faces],facecolors=face_colors,
                                  edgecolors=(0.15,0.15,0.15,0.6),linewidths=lw)
            ax.add_collection(poly)
            ax.set_aspect("equal")
            ax.set(xlim=(-0.04,1.04),ylim=(-0.04,0.91))
            ax.axis("off")
            ax.text(-0.005,-0.015,"x",ha="right",va="top")
            ax.text(1.005,-0.015,"y",ha="left",va="top")
            ax.text(0.5,np.sqrt(3)*0.5+0.015,"z",ha="center",va="bottom")
        title = "Initial" if i == 0 else "Optimized"
        ax.set_title(f"{title}  |  CV = {100*a.std()/a.mean():.3f}%",pad=10)
    mapper = ScalarMappable(norm=norm,cmap=color)
    mapper.set_array([])
    fig.colorbar(mapper,ax=axes,shrink=0.77,pad=0.05,label="Planar face area")
    return fig


def plot_convergence(result: OptimizationResult, *, figsize=(10,3.5)):
    """CV and physical objective history; visualizations use accepted iterates."""
    import matplotlib.pyplot as plt
    it = np.array([h.iteration for h in result.history])
    cv = np.array([h.cv for h in result.history])*100
    variance = np.array([h.variance for h in result.history])
    fig,axs = plt.subplots(1,2,figsize=figsize,layout="constrained")
    axs[0].plot(it,cv,"o-",ms=3)
    axs[0].set(xlabel="Accepted iteration",ylabel="Area CV (%)")
    axs[1].plot(it,variance,"o-",ms=3)
    axs[1].set(xlabel="Accepted iteration",ylabel="Area variance")
    for ax in axs:
        ax.grid(alpha=0.25)
    axs[1].ticklabel_format(axis="y",style="sci",scilimits=(-3,3))
    return fig
