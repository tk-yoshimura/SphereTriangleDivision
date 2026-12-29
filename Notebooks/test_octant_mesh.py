from dataclasses import replace
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from octant_mesh import _polar_coordinates, area_stats, validate_mesh
from octant_mesh_approx import approximate_point
from octant_mesh_io import load_mesh_json, save_mesh_json
from octant_mesh_symmetric import make_symmetric_octant_mesh, optimize_symmetric_octant, symmetry_error
from sphere_division_algorithms import build_octant_triangle_keys


class OctantMeshTest(unittest.TestCase):
    def test_direct_approximation_preserves_representative_constraints(self):
        self.assertEqual(approximate_point(0, 0, 8, 8), (0.0, 0.0, 1.0))
        self.assertEqual(approximate_point(0, 4, 4, 8), (0.0, 1 / np.sqrt(2), 1 / np.sqrt(2)))
        self.assertEqual(approximate_point(3, 3, 3, 9), (1 / np.sqrt(3),) * 3)

        x, y, z = approximate_point(2, 2, 12, 16)
        self.assertEqual(x, y)
        self.assertAlmostEqual(x*x + y*y + z*z, 1.0)

        for args in ((2, 1, 5, 8), (1, 2, 5, 9), (-1, 2, 7, 8), (0, 0, 0, 0), (1.0, 2, 5, 8)):
            with self.subTest(args=args), self.assertRaises(AssertionError):
                approximate_point(*args)

    def test_direct_approximation_matches_converged_boundary_and_interior(self):
        result = optimize_symmetric_octant(16)
        self.assertTrue(result.converged)
        mesh = result.mesh
        for index in ((0, 5, 11), (1, 3, 12)):
            with self.subTest(index=index):
                reference = mesh.vertices[(mesh.ijk == index).all(axis=1)][0]
                np.testing.assert_allclose(approximate_point(*index, 16), reference, atol=1e-5, rtol=0)

    def test_three_polar_charts_match_the_six_permutation_average(self):
        for n in (2, 8, 32):
            with self.subTest(n=n):
                mesh = make_symmetric_octant_mesh(n)
                six_charts = [
                    _polar_coordinates(mesh.ijk[:, axes], n)[:, np.argsort(axes)]
                    for axes in permutations(range(3))
                ]
                expected = np.mean(six_charts, axis=0)
                expected /= np.linalg.norm(expected, axis=1, keepdims=True)
                np.testing.assert_allclose(mesh.vertices, expected, rtol=0, atol=5e-16)
                self.assertEqual(symmetry_error(mesh), 0)

    def test_vectorized_topology_keeps_face_order_and_accepts_reordered_meshes(self):
        mesh = make_symmetric_octant_mesh(8)
        triangles = mesh.ijk[mesh.faces, :2]
        np.testing.assert_array_equal(triangles, build_octant_triangle_keys(mesh.n))
        order = np.arange(len(mesh.ijk) - 1, -1, -1)
        reordered = replace(
            mesh,
            ijk=mesh.ijk[order],
            vertices=mesh.vertices[order],
            faces=np.argsort(order)[mesh.faces[::-1]],
        )
        validate_mesh(reordered)
        self.assertEqual(symmetry_error(reordered), 0)

    def test_optimizer_and_json_round_trip_preserve_exact_symmetry(self):
        result = optimize_symmetric_octant(8, radius=2.5)
        mesh = result.mesh
        self.assertLess(area_stats(mesh)["variance"], area_stats(result.initial_mesh)["variance"])
        self.assertEqual(symmetry_error(mesh), 0)
        with TemporaryDirectory() as folder:
            filename = Path(folder) / "test_mesh.json"
            saved = save_mesh_json(filename, mesh, symmetry="s3", tolerance=0)
            restored = load_mesh_json(filename)
        self.assertEqual(saved.max_relative_error, 0)
        np.testing.assert_array_equal(restored.vertices, mesh.vertices)
        np.testing.assert_array_equal(restored.faces, mesh.faces)

    def test_json_subgroups_preserve_reordered_mesh_coordinates(self):
        mesh = make_symmetric_octant_mesh(8, radius=2.5)
        order = np.arange(len(mesh.ijk) - 1, -1, -1)
        reordered = replace(
            mesh,
            ijk=mesh.ijk[order],
            vertices=mesh.vertices[order],
            faces=np.argsort(order)[mesh.faces[::-1]],
        )
        with TemporaryDirectory() as folder:
            for subgroup in ("s3", "c3", "xy", "xz", "yz", "none"):
                with self.subTest(subgroup=subgroup):
                    filename = Path(folder) / f"{subgroup}.json"
                    info = save_mesh_json(filename, reordered, symmetry=subgroup)
                    restored = load_mesh_json(filename)
                    self.assertEqual(info.symmetry, subgroup)
                    self.assertEqual(info.max_relative_error, 0)
                    np.testing.assert_array_equal(restored.vertices, mesh.vertices)
                    np.testing.assert_array_equal(restored.faces, mesh.faces)


if __name__ == "__main__":
    unittest.main()
