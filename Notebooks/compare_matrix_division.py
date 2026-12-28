"""Compare the direct matrix approximation with saved octant coordinates."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from coordinate_fileio import load_division_result
from sphere_division_matrix import build_symmetric_matrix_system


def _coordinate_errors(positions, reference, valid):
    distances = np.linalg.norm(positions[valid] - reference[valid], axis=1)
    return np.sqrt(np.mean(distances**2)), np.max(distances)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--n", type=int, nargs="+", help="Subdivisions to compare (default: all saved results).")
    parser.add_argument("--regularization", type=float, default=0.01)
    parser.add_argument("--edge-regularization", type=float, help="Defaults to the regularization weight.")
    args = parser.parse_args()
    edge_weight = args.regularization if args.edge_regularization is None else args.edge_regularization

    if args.n is None:
        subdivisions = sorted(
            int(suffix)
            for path in args.results_dir.glob("division_result_*.json")
            if (suffix := path.stem.rsplit("_", 1)[-1]).isdecimal()
        )
    else:
        subdivisions = sorted(set(args.n))
    if not subdivisions:
        parser.error(f"No division results found in {args.results_dir}")

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow((
        "n", "full_dimension", "reduced_dimension",
        "initial_rms", "matrix_rms", "matrix_edge_rms",
        "initial_max", "matrix_max", "matrix_edge_max",
    ))
    for n in subdivisions:
        path = args.results_dir / f"division_result_{n}.json"
        if not path.is_file():
            parser.error(f"Missing division result: {path}")
        reference_n, reference = load_division_result(path)
        if reference_n != n:
            parser.error(f"Subdivision in {path} is {reference_n}, expected {n}")

        system = build_symmetric_matrix_system(n)
        valid = np.isfinite(system.initial_positions[..., 0])
        if not np.isfinite(reference[valid]).all():
            parser.error(f"Missing or invalid coordinates in {path}")

        estimates = (
            system.initial_positions,
            system.solve(regularization=args.regularization),
            system.solve(regularization=args.regularization, edge_regularization=edge_weight),
        )
        rms_errors, max_errors = zip(*(_coordinate_errors(p, reference, valid) for p in estimates))
        writer.writerow((
            n, n**2 - 1, len(system.residual),
            *(f"{error:.9e}" for error in (*rms_errors, *max_errors)),
        ))


if __name__ == "__main__":
    main()
