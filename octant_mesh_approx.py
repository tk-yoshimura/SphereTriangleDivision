"""Direct approximation of a symmetric unit-octant mesh vertex."""

from math import cos, fsum, hypot, pi, sin, sqrt
from numbers import Integral


# (inverse N order, u power, v power, Delta u coefficient, Delta v coefficient)
MONOMIAL_COEFFICIENTS = (
    (0, 0, 0, 1.10724929610e-1, -3.47811629080e-1),
    (0, 1, 0, -2.64029445015e-1, 1.08844680741e+0),
    (0, 0, 1, -6.04848446826e-1, 3.71016484508e-1),
    (0, 2, 0, 4.82133389419e-1, -1.30647680826e+0),
    (0, 1, 1, 1.23943922410e+0, -5.59433462773e-1),
    (0, 0, 2, 8.86729638301e-1, -1.10494803734e-1),
    (0, 3, 0, -7.09529183530e-1, 1.33783059803e+0),
    (0, 2, 1, -2.21616204853e+0, -5.69574695364e-1),
    (0, 1, 2, -9.33669747025e-1, -6.61277812249e-1),
    (0, 0, 3, -9.20161696483e-1, -2.26652974775e-1),
    (0, 4, 0, 8.03951330181e-1, -1.27283014304e+0),
    (0, 3, 1, 3.00353595574e+0, 4.87479931049e-1),
    (0, 2, 2, 1.55550371256e+0, 2.90972045366e+0),
    (0, 1, 3, -1.58776524437e-2, 1.40782707219e+0),
    (0, 0, 4, 8.23403972656e-1, 4.44451106163e-1),
    (0, 5, 0, -6.50794985046e-1, 9.00035639689e-1),
    (0, 4, 1, -3.07088930434e+0, -1.41119309532e-1),
    (0, 3, 2, -1.62553977028e+0, -1.18926501226e+0),
    (0, 2, 3, -4.37885675014e-1, -4.53843622117e+0),
    (0, 1, 4, 7.80921357718e-1, -5.68687104029e-1),
    (0, 0, 5, -7.00859043192e-1, -6.54474282965e-1),
    (0, 6, 0, 3.40839198064e-1, -4.41630271572e-1),
    (0, 5, 1, 2.11004378814e+0, 3.32017002689e-2),
    (0, 4, 2, 1.39421550140e+0, 2.14179145167e-1),
    (0, 3, 3, 1.23450277359e-1, 9.04879591887e-1),
    (0, 2, 4, 8.31648123988e-2, 4.54779320633e+0),
    (0, 1, 5, -9.52275040182e-1, -1.26319048711e+0),
    (0, 0, 6, 5.38177716217e-1, 9.31694644182e-1),
    (0, 7, 0, -9.91254327727e-2, 1.30474747170e-1),
    (0, 6, 1, -8.63167412542e-1, 2.58423209468e-3),
    (0, 5, 2, -6.20416076986e-1, -1.89892983889e-2),
    (0, 4, 3, -3.06961528471e-1, -5.82923903646e-2),
    (0, 3, 4, 3.17313939833e-1, -3.55639963206e-1),
    (0, 2, 5, -1.77099314128e-1, -2.77662317864e+0),
    (0, 1, 6, 6.08987952936e-1, 1.77574300677e+0),
    (0, 0, 7, -2.92731451154e-1, -8.22283429011e-1),
    (0, 8, 0, 1.12124509813e-2, -1.71437201813e-2),
    (0, 7, 1, 1.58300420404e-1, 4.74907751730e-3),
    (0, 6, 2, 1.19984455527e-1, -1.07831237760e-2),
    (0, 5, 3, 6.16014923414e-2, -1.31069121181e-2),
    (0, 4, 4, 4.20081666756e-2, 5.03738285064e-2),
    (0, 3, 5, -1.44625066675e-1, -1.16438110303e-2),
    (0, 2, 6, 1.09525922093e-1, 8.10986856145e-1),
    (0, 1, 7, -1.73145968909e-1, -7.11718346737e-1),
    (0, 0, 8, 7.51141464787e-2, 2.94427961241e-1),

    (1, 0, 0, 4.99527691134e-4, 7.56170422977e-3),
    (1, 1, 0, -4.20855117506e-3, -4.05964576231e-2),
    (1, 0, 1, 1.15845510003e-3, -7.67208711047e-3),
    (1, 2, 0, 1.94278410782e-2, 7.46715873469e-2),
    (1, 1, 1, -1.87101233678e-2, 4.25849972743e-2),
    (1, 0, 2, 7.52101463580e-3, -1.36214573257e-2),
    (1, 3, 0, -2.34483394342e-2, -5.97121192058e-2),
    (1, 2, 1, 2.05635404740e-2, -3.68172693207e-2),
    (1, 1, 2, 1.13086439772e-2, -3.45314284198e-2),
    (1, 0, 3, -1.54931411541e-2, 4.08057652846e-2),
    (1, 4, 0, 7.77996393605e-3, 1.63915930747e-2),
    (1, 3, 1, -9.92287490863e-3, 1.70012542492e-2),
    (1, 2, 2, 7.77279661910e-4, 6.64214892796e-3),
    (1, 1, 3, -5.67127308632e-3, 8.96041324752e-3),
    (1, 0, 4, 8.50043181238e-3, -2.23676203672e-2),

    (2, 0, 0, 1.56140797887e-1, -1.76361063122e-1),
    (2, 1, 0, -2.88912690039e-1, 2.98064629341e-2),
    (2, 0, 1, -1.81116033323e-1, 4.31651168684e-1),
    (2, 2, 0, 1.72558392219e-1, 2.26872090038e-2),
    (2, 1, 1, 9.31120235046e-2, -4.55600473786e-2),
    (2, 0, 2, 1.78420672172e-1, -4.94746631029e-1),
    (2, 3, 0, 6.65284569633e-3, 2.34659046022e-2),
    (2, 2, 1, -2.93317720551e-2, -1.12387333020e-1),
    (2, 1, 2, -5.66253332655e-2, 1.57708457114e-1),
    (2, 0, 3, -6.23680767838e-2, 1.70635723426e-1),

    (3, 0, 0, 3.59367414081e-2, -1.14432350780e-1),
    (3, 1, 0, 4.60805495580e-1, 4.94289659899e-1),
    (3, 0, 1, -2.42321110254e-1, 2.84398602880e-2),
    (3, 2, 0, -4.76745090878e-1, -2.64781070913e-1),
    (3, 1, 1, 1.77307711407e-1, 3.99138536607e-2),
    (3, 0, 2, 1.02613869495e-1, -2.16647098518e-1),
)


_INVERSE_N_EXPONENTS = range(max(term[0] for term in MONOMIAL_COEFFICIENTS) + 1)
_SPATIAL_EXPONENTS = range(max(max(a, b) for _, a, b, _, _ in MONOMIAL_COEFFICIENTS) + 1)


def _polar_pair_terms(a, b, n):
    total = a + b
    tau = total / n
    tau_squared = tau * tau
    phi = (pi / 2) * (b / total) if total else 0.0
    rho = tau * sqrt(2 - tau_squared)
    return rho * cos(phi), rho * sin(phi), 1 - tau_squared


def _projected_initial(i, j, k, n):
    c_ij, s_ij, z_ij = _polar_pair_terms(i, j, n)
    c_jk, s_jk, z_jk = _polar_pair_terms(j, k, n)
    c_ki, s_ki, z_ki = _polar_pair_terms(k, i, n)
    # The common factor 1/3 cancels in the projection.
    x = c_ij + z_jk + s_ki if i else 0.0
    y = s_ij + c_jk + z_ki if j else 0.0
    z = z_ij + s_jk + c_ki if k else 0.0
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
