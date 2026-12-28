"""Direct approximation of a symmetric unit-octant mesh point."""

from functools import cache
import json
import math
from pathlib import Path

import numpy as np

from octant_mesh import _fix_rep_coordinates, _polar_representatives


@cache
def _load_coefficients():
    path = Path(__file__).resolve().parent / "GenerateApproxCoef" / "coefficients.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    return spec, np.array(spec["boundary"], dtype=float), np.array(spec["interior"], dtype=float)


def _plane_weights(p):
    return p / p.sum(axis=1, keepdims=True)


def _boundary_shift(n, x, coefficients, spec):
    y = 2 * (1 - 2*x)**2 - 1
    h = spec["resolution_scale"] / n
    amplitude = np.zeros_like(x)
    offset = 0
    for r, count in enumerate(spec["boundary_counts"]):
        if count:
            amplitude += h**r * np.polynomial.chebyshev.chebval(y, coefficients[offset:offset+count])
            offset += count
    return np.sin(2 * np.pi * x) * amplitude


def _interior_weights(n, q, w0, coefficients, spec):
    x, y, z = q.T
    s = 3 * (x*y + y*z + z*x)
    t = 27 * x*y*z
    features = {
        "1": np.ones_like(s), "s": s, "s2": s*s, "t": t, "t/s": t/s, "st": s*t, "t2": t*t,
        "s3": s**3, "s2t": s*s*t, "st2": s*t*t, "t3": t**3, "s4": s**4, "s3t": s**3*t,
        "t2/s": t*t/s, "(t/s)2": (t/s)**2, "st3": s*t**3,
    }
    invariant = np.column_stack([features[key] for key in spec["interior_invariants"]])
    width = invariant.shape[1]
    b, c = (invariant @ v for v in coefficients[:2*width].reshape(2, width))
    u = q * (1 - q) / s[:, None]
    offset = 2*width
    corner_count = spec["interior_corner_terms"]
    phi = (q * b[:, None] + q*q * c[:, None]
           + u * np.polynomial.polynomial.polyval(u, coefficients[offset:offset+corner_count]))
    offset += corner_count
    h = spec["resolution_scale"] / n
    basis = {"q": q, "q2": q*q, "qs": q*s[:, None], "q2s": q*q*s[:, None], "u": u, "u2": u*u}
    correction = np.stack([basis[key] for key in spec["interior_resolution_terms"]], axis=-1)
    amplitudes = np.zeros(correction.shape[-1])
    for r, count in enumerate(spec["interior_resolution_counts"], 1):
        amplitudes[:count] += h**r * coefficients[offset:offset+count]
        offset += count
    phi += correction @ amplitudes
    return _plane_weights(w0 * np.exp(phi - phi.max(axis=1, keepdims=True)))


def approximate_point(i: int, j: int, k: int, n: int) -> tuple[float, float, float]:
    """Return an approximate unit-sphere vertex for one sorted lattice index.

    Raises AssertionError unless the arguments are integers with n > 0,
    0 <= i <= j <= k, and i + j + k == n.
    The fitted displacement is evaluated directly in binary64.
    """
    if not all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
               for v in (i, j, k, n)):
        raise AssertionError("i, j, k and n must be integers")
    i, j, k, n = map(int, (i, j, k, n))
    if not (n > 0 and 0 <= i <= j <= k and i + j + k == n):
        raise AssertionError("require n > 0, 0 <= i <= j <= k, and i + j + k == n")

    q = np.array([[i/n, j/n, k/n]])
    initial = _polar_representatives(q, 1)
    if i == k or (i == 0 and (j == 0 or j == k)):
        # Symmetry fixes the center, corners, and edge midpoints.
        return tuple(map(float, initial[0]))

    spec, boundary, interior = _load_coefficients()
    if i == 0:
        theta = math.atan2(initial[0, 1], initial[0, 2])
        theta += float(_boundary_shift(n, q[:, 1], boundary, spec)[0])
        return 0.0, math.sin(theta), math.cos(theta)

    weights = _interior_weights(n, q, _plane_weights(initial), interior, spec)
    position = _fix_rep_coordinates(weights, q)[0]
    return tuple(map(float, position))
