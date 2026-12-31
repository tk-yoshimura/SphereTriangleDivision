"""Direct approximation of a symmetric unit-octant mesh vertex."""

from math import cos, fsum, hypot, pi, sin, sqrt
from numbers import Integral


# (inverse N order, u power, v power, Delta u coefficient, Delta v coefficient)
MONOMIAL_COEFFICIENTS = (
    (0, 0, 0, 1.100331328e-1, -3.536698083e-1),
    (0, 1, 0, -2.508515053e-1, 1.122573991e+0),
    (0, 0, 1, -6.000303488e-1, 4.324330825e-1),
    (0, 2, 0, 3.916582105e-1, -1.365664961e+0),
    (0, 1, 1, 1.154012841e+0, -8.887237807e-1),
    (0, 0, 2, 8.893746466e-1, -3.505221917e-1),
    (0, 3, 0, -4.044060755e-1, 1.312657568e+0),
    (0, 2, 1, -1.704912947e+0, 9.600064916e-3),
    (0, 1, 2, -8.936636918e-1, 5.982125716e-1),
    (0, 0, 3, -9.417056560e-1, 1.822534824e-1),
    (0, 4, 0, 2.393413650e-1, -1.011220106e+0),
    (0, 3, 1, 1.546951623e+0, 1.343698726e-2),
    (0, 2, 2, 1.124034238e+0, 1.079746608e+0),
    (0, 1, 3, 2.272172506e-1, -9.597314578e-1),
    (0, 0, 4, 7.856544097e-1, 1.627701277e-1),
    (0, 5, 0, -5.897079479e-2, 4.547306352e-1),
    (0, 4, 1, -8.220480226e-1, 1.012484771e-1),
    (0, 3, 2, -5.763285995e-1, -4.253567673e-1),
    (0, 2, 3, -4.312453367e-1, -9.224301290e-1),
    (0, 1, 4, 1.366092089e-1, 1.126245570e+0),
    (0, 0, 5, -4.497362831e-1, -4.098929419e-1),
    (0, 6, 0, -1.626505497e-3, -8.940192097e-2),
    (0, 5, 1, 1.896697402e-1, -1.578188347e-2),
    (0, 4, 2, 1.473113472e-1, 1.422718356e-2),
    (0, 3, 3, 6.031951958e-2, 1.691528896e-1),
    (0, 2, 4, 1.051526045e-1, 2.900665945e-1),
    (0, 1, 5, -9.334452104e-2, -4.974931495e-1),
    (0, 0, 6, 1.224203841e-1, 2.209248029e-1),
    (1, 0, 0, 9.609545416e-4, 2.309380748e-3),
    (1, 1, 0, -2.641556830e-3, -5.309847640e-3),
    (1, 0, 1, -5.911248652e-4, 1.980058312e-3),
    (1, 2, 0, 4.066092715e-3, 2.471407225e-3),
    (1, 1, 1, -2.326575653e-3, 6.433155539e-4),
    (1, 0, 2, 1.405729845e-3, -2.594115967e-3),
    (2, 0, 0, 1.271873593e-1, -2.294936117e-1),
    (2, 1, 0, -1.683458938e-1, 1.514341331e-1),
    (2, 0, 1, -1.477955734e-1, 2.887785056e-1),
    (2, 2, 0, 5.884886307e-2, -2.003705979e-2),
    (2, 1, 1, 5.236283721e-2, -8.142459841e-2),
    (2, 0, 2, 6.262851748e-2, -1.102219934e-1),
    (3, 0, 0, 1.581922865e-1, 3.585841180e-1),
    (3, 1, 0, -3.467573200e-2, -1.060200835e-1),
    (3, 0, 1, -3.440128797e-2, -3.539947509e-1),
)


_INVERSE_N_EXPONENTS = range(max(term[0] for term in MONOMIAL_COEFFICIENTS) + 1)
_SPATIAL_EXPONENTS = range(max(max(a, b) for _, a, b, _, _ in MONOMIAL_COEFFICIENTS) + 1)


def _polar_chart(i, j, k, n):
    total = i + j
    t = total / n
    phi = (pi / 2) * (j / total) if total else 0.0
    rho = t * sqrt(2 - t * t)
    return (rho * cos(phi) if i else 0.0,
            rho * sin(phi) if j else 0.0,
            1 - t * t if k else 0.0)


def _projected_initial(i, j, k, n):
    p = _polar_chart(i, j, k, n)
    q = _polar_chart(j, k, i, n)
    r = _polar_chart(k, i, j, n)
    x, y, z = p[0]+q[2]+r[1], p[1]+q[0]+r[2], p[2]+q[1]+r[0]
    if i == j:
        x = y = (x + y) / 2
    elif j == k:
        y = z = (y + z) / 2
    total = x + y + z
    return x / total, y / total, z / total


def _displacement(u, v, n):
    inverse_n = 1 / n
    powers_n = [inverse_n**r for r in _INVERSE_N_EXPONENTS]
    powers_u = [u**a for a in _SPATIAL_EXPONENTS]
    powers_v = [v**b for b in _SPATIAL_EXPONENTS]
    terms_u, terms_v = [], []
    for r, a, b, cu, cv in MONOMIAL_COEFFICIENTS:
        weight = powers_n[r] * powers_u[a] * powers_v[b]
        terms_u.append(weight * cu)
        terms_v.append(weight * cv)
    return u * (1 - u) * fsum(terms_u), u * v * (1 - v) * fsum(terms_v)


def approximate_point(i: int, j: int, k: int, n: int) -> tuple[float, float, float]:
    """Return a unit-sphere vertex for sorted integer indices summing to n."""
    indices = (i, j, k, n)
    if any(isinstance(value, bool) or not isinstance(value, Integral)
           for value in indices):
        raise AssertionError("i, j, k and n must be integers")
    i, j, k, n = map(int, indices)
    if not (n > 0 and 0 <= i <= j <= k and i + j + k == n):
        raise AssertionError("require n > 0, 0 <= i <= j <= k, and i+j+k == n")
    if j == 0:
        return 0.0, 0.0, 1.0
    if i == 0 and j == k:
        a = 1 / sqrt(2)
        return 0.0, a, a
    if i == k:
        return (1 / sqrt(3),) * 3

    u, v = (i + 2 * j) / n, i / j
    delta_u, delta_v = _displacement(u, v, n)
    dx = (delta_v + v * delta_u) / 3
    dy = (delta_u - dx) / 2
    dz = -(delta_u + dx) / 2
    x, y, z = _projected_initial(i, j, k, n)
    x, y, z = x + dx, y + dy, z + dz
    if i == j:
        x = y = (x + y) / 2
    elif j == k:
        y = z = (y + z) / 2
    length = hypot(x, y, z)
    return x / length, y / length, z / length
