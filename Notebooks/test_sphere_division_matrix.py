import unittest

import numpy as np

from sphere_division_algorithms import (
    build_octant_triangle_keys,
    positions_permutation_error,
    project_center_for_vertex,
    spherical_triangle_areas,
)
from sphere_division_matrix import build_symmetric_matrix_system
from sphere_geometry_util import normalize


class SymmetricMatrixSystemTest(unittest.TestCase):
    def test_reduction_preserves_constraints(self):
        for n, dimension in ((2, 0), (3, 1), (16, 42)):
            system = build_symmetric_matrix_system(n)
            self.assertEqual(system.jacobian.shape, (dimension, dimension))
            for order in (1, 2):
                with self.subTest(n=n, order=order):
                    positions = system.solve(edge_regularization=0.01, order=order)
                    i, j = system._point_ij.T
                    points = positions[i, j]
                    ijk = np.column_stack((i, j, n - i - j))
                    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1, atol=1e-14)
                    np.testing.assert_array_equal(points[ijk == 0], 0)
                    self.assertTrue(np.all(points >= 0))
                    self.assertLess(positions_permutation_error(positions)[0], 1e-14)
                    if dimension == 0:
                        np.testing.assert_array_equal(positions, system.initial_positions)

    def test_reduced_jacobian_and_curvature_match_finite_differences(self):
        n = 7
        system = build_symmetric_matrix_system(n)
        triangle_keys = build_octant_triangle_keys(n)
        ij = tuple(system._point_ij.T)
        direction = np.linspace(-1.0, 1.0, system.jacobian.shape[1])
        displacement = system._expand(direction)

        def reduced_residual_at(step):
            positions = system.initial_positions.copy()
            positions[ij] = normalize(positions[ij] + step * displacement)
            errors = spherical_triangle_areas(positions, triangle_keys) - np.pi / (2 * n**2)
            forces = np.zeros_like(positions)
            for keys, error in zip(triangle_keys, errors):
                center = normalize(sum(positions[key] for key in keys))
                for key in keys:
                    forces[key] += error * project_center_for_vertex(center, key, n)
            points, forces = positions[ij], forces[ij]
            tangent = forces - np.sum(forces * points, axis=1, keepdims=True) * points
            projected = np.einsum("vck,vc->vk", system._basis, tangent)
            residual = np.zeros_like(direction)
            active = system._columns >= 0
            np.add.at(residual, system._columns[active], projected[active])
            return residual

        step = 1e-6
        derivative = (reduced_residual_at(step) - reduced_residual_at(-step)) / (2 * step)
        np.testing.assert_allclose(system.residual, reduced_residual_at(0), atol=1e-14)
        np.testing.assert_allclose(system.jacobian @ direction, derivative, rtol=1e-7, atol=1e-10)

        step = 2e-5
        series_coefficient = (
            reduced_residual_at(step) + reduced_residual_at(-step) - 2 * reduced_residual_at(0)
        ) / (2 * step**2)
        curvature, _ = system._quadratic_model(direction, np.zeros_like(direction))
        np.testing.assert_allclose(curvature, series_coefficient, rtol=1e-5, atol=1e-7)

    def test_quadratic_adjoint_matches_directional_derivative(self):
        system = build_symmetric_matrix_system(8)
        rng = np.random.default_rng(42)
        direction, perturbation, left = rng.normal(size=(3, len(system.residual)))
        _, adjoint = system._quadratic_model(direction, left)
        step = 1e-5
        plus, _ = system._quadratic_model(direction + step * perturbation, left)
        minus, _ = system._quadratic_model(direction - step * perturbation, left)
        np.testing.assert_allclose(adjoint @ perturbation, left @ (plus - minus) / (2 * step), rtol=1e-8)

    def test_edge_orbits_preserve_full_edge_penalty(self):
        n = 7
        system = build_symmetric_matrix_system(n)
        coefficients = np.linspace(-1.0, 1.0, system.jacobian.shape[1])
        displacements = np.einsum(
            "vck,vk->vc", system._basis, np.append(coefficients, 0)[system._columns]
        )
        field = dict(zip(map(tuple, system._point_ij), displacements))
        edges = {
            tuple(sorted((start, end)))
            for a, b, c in build_octant_triangle_keys(n)
            for start, end in ((a, b), (b, c), (c, a))
        }
        full_penalty = sum(np.linalg.norm(field[a] - field[b])**2 for a, b in edges)
        reduced_penalty = np.linalg.norm(system._edge_difference_matrix() @ coefficients)**2
        np.testing.assert_allclose(reduced_penalty, full_penalty, rtol=1e-14)


if __name__ == "__main__":
    unittest.main()
