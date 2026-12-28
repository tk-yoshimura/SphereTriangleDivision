"""Direct, symmetry-reduced approximations of the octant area equalizer."""

from dataclasses import dataclass
from itertools import permutations

import numpy as np

from sphere_division_algorithms import build_octant_triangle_keys, build_projected_positions
from sphere_geometry_util import normalize
from sphere_index_util import point_ij_array, triangle_vertex_array


@dataclass(frozen=True)
class SymmetricMatrixSystem:
    """Reduced Jacobian and residual at the initial mesh."""

    initial_positions: np.ndarray
    jacobian: np.ndarray
    residual: np.ndarray
    regularization_scale: float
    _point_ij: np.ndarray
    _basis: np.ndarray
    _columns: np.ndarray
    _edge_representatives: np.ndarray
    _edge_counts: np.ndarray
    _triangles: np.ndarray

    def solve(self, *, regularization=0.01, edge_regularization=0.0, order=1):
        """Return sphere-projected positions using one regularized QR factorization.

        Both weights are relative to the largest full Jacobian block-row norm.
        Order two adds a quadratic correction at the same initial mesh.
        """
        if not np.isfinite(regularization) or regularization <= 0:
            raise ValueError("regularization must be finite and positive.")
        if not np.isfinite(edge_regularization) or edge_regularization < 0:
            raise ValueError("edge_regularization must be finite and nonnegative.")
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2.")

        positions = self.initial_positions.copy()
        size = len(self.residual)
        if size == 0:
            return positions

        matrix_parts = [self.jacobian, regularization * self.regularization_scale * np.eye(size)]
        if edge_regularization > 0:
            matrix_parts.append(
                edge_regularization * self.regularization_scale * self._edge_difference_matrix()
            )
        q, r = np.linalg.qr(np.vstack(matrix_parts), mode="reduced")
        # The right-hand side has zeros for every regularization row.
        residual_rows = q[:size]
        coefficients = np.linalg.solve(r, -(residual_rows.T @ self.residual))
        if order == 2:
            linear_residual = self.residual + self.jacobian @ coefficients
            curvature, adjoint = self._quadratic_model(coefficients, linear_residual)
            rhs = residual_rows.T @ curvature + _solve_upper_triangular(r, adjoint, transpose=True)
            coefficients -= _solve_upper_triangular(r, rhs)

        displacements = self._expand(coefficients)
        point_indices = tuple(self._point_ij.T)
        positions[point_indices] = normalize(np.maximum(positions[point_indices] + displacements, 0))
        return positions

    def _expand(self, coefficients):
        # Unused local tangent columns have index -1 and read the appended zero.
        return np.einsum("vck,vk->vc", self._basis, np.append(coefficients, 0)[self._columns])

    def _quadratic_model(self, coefficients, left_vector):
        """Evaluate the quadratic term and its derivative transposed times a vector."""
        step = np.max(np.abs(coefficients))
        if step == 0:
            return np.zeros_like(coefficients), np.zeros_like(coefficients)

        triangles = self._triangles
        vertices = self.initial_positions[tuple(self._point_ij.T)][triangles]
        directions = self._expand(coefficients)[triangles]
        face_basis = self._basis[triangles]
        face_columns = self._columns[triangles]
        area_target = np.pi / (2 * len(triangles))
        face_curvature = _face_quadratic_residual(vertices, directions, area_target)
        projected = np.einsum("tvck,tvc->tvk", face_basis, face_curvature)
        active = face_columns >= 0
        curvature = np.zeros_like(coefficients)
        np.add.at(curvature, face_columns[active], projected[active])

        left_faces = self._expand(left_vector)[triangles]
        adjoint = np.zeros_like(coefficients)
        for vertex in range(3):
            for column in range(2):
                modes = face_columns[:, vertex, column]
                active = modes >= 0
                if not np.any(active):
                    continue
                direction = directions[active].copy()
                increment = step * face_basis[active, vertex, :, column]
                direction[:, vertex] += increment
                plus = _face_quadratic_residual(vertices[active], direction, area_target)
                direction[:, vertex] -= 2 * increment
                minus = _face_quadratic_residual(vertices[active], direction, area_target)
                # The centered difference is an exact polarization of a quadratic.
                derivative = np.einsum("tvc,tvc->t", left_faces[active], plus - minus) / (2 * step)
                np.add.at(adjoint, modes[active], derivative)
        return curvature, adjoint

    def _edge_difference_matrix(self):
        """Use one weighted edge per orbit to preserve the full edge penalty."""
        size = len(self.residual)
        edge_count = len(self._edge_counts)
        rows = np.zeros((edge_count, 3, size))
        weights = np.sqrt(self._edge_counts)
        for sign, endpoints in zip((1, -1), self._edge_representatives.T):
            edge_ids, local = np.nonzero(self._columns[endpoints] >= 0)
            vertices = endpoints[edge_ids]
            columns = self._columns[vertices, local]
            rows[edge_ids, :, columns] += (
                sign * weights[edge_ids, None] * self._basis[vertices, :, local]
            )
        return rows.reshape(edge_count * 3, size)


def build_symmetric_matrix_system(n):
    """Assemble the one-step area equalizer in axis-permutation coordinates."""
    initial_positions = build_projected_positions(n)
    point_ij = point_ij_array(n)
    point_ijk = np.column_stack((point_ij, n - point_ij.sum(axis=1)))
    point_indices = tuple(point_ij.T)
    points = initial_positions[point_indices]
    vertex_ids = np.full(initial_positions.shape[:2], -1)
    vertex_ids[point_indices] = np.arange(len(points))
    triangle_ij = triangle_vertex_array(build_octant_triangle_keys(n))
    triangles = vertex_ids[triangle_ij[..., 0], triangle_ij[..., 1]]
    basis, columns, size = _orbit_basis(point_ijk, points)

    vertex_residual, blocks, rows, cols = _tangent_jacobian(points, point_ijk > 0, triangles, n)
    row_norms_squared = np.bincount(rows, weights=np.sum(blocks**2, axis=(1, 2)), minlength=len(points))
    scale = np.sqrt(np.max(row_norms_squared))

    jacobian = np.zeros((size, size))
    residual = np.zeros(size)
    reduced_blocks = basis[rows].transpose(0, 2, 1) @ blocks @ basis[cols]
    row_columns, col_columns = np.broadcast_arrays(columns[rows, :, None], columns[cols, None, :])
    active = (row_columns >= 0) & (col_columns >= 0)
    np.add.at(jacobian, (row_columns[active], col_columns[active]), reduced_blocks[active])
    reduced_residual = np.einsum("vck,vc->vk", basis, vertex_residual)
    active = columns >= 0
    np.add.at(residual, columns[active], reduced_residual[active])

    edges = np.column_stack((rows[rows < cols], cols[rows < cols]))
    edge_representatives, edge_counts = _edge_orbits(edges, point_ijk, vertex_ids)
    return SymmetricMatrixSystem(
        initial_positions, jacobian, residual, scale, point_ij, basis, columns,
        edge_representatives, edge_counts, triangles,
    )


def _solve_upper_triangular(r, rhs, *, transpose=False):
    """Substitute in an existing QR factor, optionally transposed."""
    solution = np.empty_like(rhs)
    if transpose:
        for i in range(len(rhs)):
            solution[i] = (rhs[i] - r[:i, i] @ solution[:i]) / r[i, i]
    else:
        for i in range(len(rhs) - 1, -1, -1):
            solution[i] = (rhs[i] - r[i, i + 1:] @ solution[i + 1:]) / r[i, i]
    return solution


def _face_quadratic_residual(points, directions, area_target):
    """Coefficient of t**2 in the face residual along a tangent direction."""
    # Normalizing p + t*d gives the coefficient -p*|d|**2/2.
    second = -0.5 * np.sum(directions**2, axis=-1, keepdims=True) * points
    successor = [1, 2, 0]
    predecessor = [2, 0, 1]
    base_cross = np.cross(points[:, successor], points[:, predecessor])
    determinant = np.einsum("tc,tc->t", points[:, 0], base_cross[:, 0])
    determinant_1 = np.einsum("tvc,tvc->t", directions, base_cross)
    determinant_2 = (
        np.einsum("tvc,tvc->t", second, base_cross)
        + np.einsum("tvc,tvc->t", points, np.cross(directions[:, successor], directions[:, predecessor]))
    )
    denominator = 1 + np.einsum("tvc,tvc->t", points, points[:, successor])
    denominator_1 = (
        np.einsum("tvc,tvc->t", directions, points[:, successor] + points[:, predecessor])
    )
    denominator_2 = (
        np.einsum("tvc,tvc->t", second, points[:, successor] + points[:, predecessor])
        + np.einsum("tvc,tvc->t", directions, directions[:, successor])
    )
    sign = np.sign(determinant)
    number = denominator + 1j * np.abs(determinant)
    relative_1 = (denominator_1 + 1j * sign * determinant_1) / number
    relative_2 = (denominator_2 + 1j * sign * determinant_2) / number
    area_error = 2 * np.angle(number) - area_target
    area_1 = 2 * relative_1.imag
    area_2 = 2 * (relative_2 - 0.5 * relative_1**2).imag

    # Project the center sum onto the allowed coordinates before normalizing it.
    allowed = points > 0
    center_sum = points.sum(axis=1)[:, None, :] * allowed
    center_norm = np.linalg.norm(center_sum, axis=-1, keepdims=True)
    center = center_sum / center_norm
    sum_1 = directions.sum(axis=1)[:, None, :] * allowed / center_norm
    sum_2 = second.sum(axis=1)[:, None, :] * allowed / center_norm
    radial_1 = np.sum(center * sum_1, axis=-1, keepdims=True)
    radial_2 = np.sum(center * sum_2, axis=-1, keepdims=True) + 0.5 * (
        np.sum(sum_1**2, axis=-1, keepdims=True) - radial_1**2
    )
    center_1 = sum_1 - radial_1 * center
    center_2 = sum_2 - radial_1 * sum_1 + (radial_1**2 - radial_2) * center

    force = area_error[:, None, None] * center
    force_1 = area_1[:, None, None] * center + area_error[:, None, None] * center_1
    force_2 = (
        area_2[:, None, None] * center
        + area_1[:, None, None] * center_1
        + area_error[:, None, None] * center_2
    )
    # The radial terms along p vanish when the output is projected onto its initial tangent.
    projection_1 = np.sum(points * force_1 + directions * force, axis=-1, keepdims=True)
    return force_2 - directions * projection_1


def _orbit_basis(point_ijk, points):
    """Return the normalized expansion basis and column indices for each vertex."""
    order = np.argsort(point_ijk, axis=1, kind="stable")
    sorted_indices = np.take_along_axis(point_ijk, order, axis=1)
    keys, reps, orbit_ids, counts = np.unique(
        sorted_indices, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    orbit_ids = orbit_ids.ravel()
    orbit_basis = np.zeros((len(keys), 3, 2))
    orbit_columns = np.full((len(keys), 2), -1)
    size = 0
    for orbit, (indices, rep, count) in enumerate(zip(keys, reps, counts)):
        groups = indices[:, None] == np.unique(indices[indices > 0])
        dimension = groups.shape[1] - 1
        if dimension == 0:
            continue

        # Every allowed vector is constant within each group of equal indices.
        group_basis = groups / np.sqrt(groups.sum(axis=0))
        radial = group_basis.T @ points[rep, order[rep]]
        q, _ = np.linalg.qr(radial[:, None], mode="complete")
        orbit_basis[orbit, :, :dimension] = (group_basis @ q[:, 1:]) / np.sqrt(count)
        orbit_columns[orbit, :dimension] = np.arange(size, size + dimension)
        size += dimension

    inverse_order = np.argsort(order, axis=1)
    basis = np.take_along_axis(orbit_basis[orbit_ids], inverse_order[:, :, None], axis=1)
    return basis, orbit_columns[orbit_ids], size


def _tangent_jacobian(points, allowed, triangles, n):
    """Accumulate the Jacobian in sparse 3-by-3 ambient tangent blocks."""
    vertices = points[triangles]
    next_vertex = vertices[:, [1, 2, 0]]
    last_vertex = vertices[:, [2, 0, 1]]
    crosses = np.cross(next_vertex, last_vertex)
    determinant = np.einsum("tc,tc->t", vertices[:, 0], crosses[:, 0])
    denominator = 1 + np.einsum("tvc,tvc->t", vertices, next_vertex)
    area_error = 2 * np.arctan2(np.abs(determinant), denominator) - np.pi / (2 * n**2)
    area_gradients = (
        (2 * np.sign(determinant) / (denominator**2 + determinant**2))[:, None, None]
        * (denominator[:, None, None] * crosses
           - determinant[:, None, None] * (next_vertex + last_vertex))
    )

    center_masks = allowed[triangles]
    center_sums = vertices.sum(axis=1)[:, None, :] * center_masks
    center_norms = np.linalg.norm(center_sums, axis=-1)
    centers = center_sums / center_norms[..., None]
    center_derivatives = (
        (np.eye(3) - centers[..., :, None] * centers[..., None, :])
        * center_masks[..., None, :]
        / center_norms[..., None, None]
    )

    forces = np.zeros_like(points)
    np.add.at(forces, triangles, area_error[:, None, None] * centers)
    tangent = np.eye(3) * allowed[:, None, :] - points[:, :, None] * points[:, None, :]
    residual = np.einsum("vij,vj->vi", tangent, forces)
    contributions = (
        centers[:, :, None, :, None] * area_gradients[:, None, :, None, :]
        + area_error[:, None, None, None, None] * center_derivatives[:, :, None]
    )

    # Sum blocks shared by several triangles before computing block-row norms.
    point_count = len(points)
    pairs = point_count * triangles[:, :, None] + triangles[:, None, :]
    pair_ids, inverse = np.unique(pairs.ravel(), return_inverse=True)
    rows, cols = np.divmod(pair_ids, point_count)
    blocks = np.zeros((len(pair_ids), 3, 3))
    np.add.at(blocks, inverse, contributions.reshape(-1, 3, 3))
    blocks = tangent[rows] @ blocks @ tangent[cols]
    diagonal = rows == cols
    radial_force = np.einsum("vc,vc->v", points, forces)
    blocks[diagonal] -= radial_force[rows[diagonal], None, None] * tangent[rows[diagonal]]
    return residual, blocks, rows, cols


def _edge_orbits(edges, point_ijk, vertex_ids):
    """Choose one undirected representative and count members of each orbit."""
    point_count = len(point_ijk)
    canonical = np.full(len(edges), point_count**2)
    for perm in permutations(range(3)):
        vertex_map = vertex_ids[point_ijk[:, perm[0]], point_ijk[:, perm[1]]]
        start, end = vertex_map[edges].T
        canonical = np.minimum(canonical, point_count * np.minimum(start, end) + np.maximum(start, end))
    representatives, counts = np.unique(canonical, return_counts=True)
    return np.column_stack(np.divmod(representatives, point_count)), counts
