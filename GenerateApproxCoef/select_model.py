"""Select the least complex displacement bases using the selection subdivisions."""

from itertools import product

import numpy as np

from generate_figures import ROOT, VALIDATION_N, load_case


TRAIN = range(4, 97)
SELECTION = [n for n in VALIDATION_N if n % 4]
BLOCKS = (np.asarray(SELECTION) - 97) // 40


def load(n):
    folder = "results_multiprecision" if n in TRAIN else "results_high_precision"
    return load_case(ROOT / folder / f"division_result_{n}.json", n)


def boundary_data(case):
    x, delta, weight = case.boundary_data()
    y = 2*(1-2*x)**2 - 1
    sine = np.sin(2*np.pi*x)[:, None] * np.polynomial.chebyshev.chebvander(y, 13)
    h = 16/case.n
    design = np.concatenate([sine*h**order for order in range(5)], axis=1)
    return design, delta, weight


def interior_data(case):
    q, w0, delta, weight = case.interior_data()
    x, y, z = q.T
    s = 3*(x*y + y*z + z*x)
    t = 27*x*y*z
    invariant = np.column_stack((
        np.ones_like(s), s, s*s, t, t/s, s*t, t*t, s**3, s*s*t,
        s*t*t, t**3, s**4, s**3*t, t*t/s, (t/s)**2, s*t**3,
    ))
    u = q*(1-q)/s[:, None]
    q1 = q[:, :, None]*invariant[:, None, :]
    q2 = q[:, :, None]*q1
    corners = np.stack((u, u*u, u**3, u**4, s[:,None]*u*u, t[:,None]*u, t[:,None]*u*u), axis=2)
    spatial = np.concatenate((q1, q2, corners), axis=2)
    correction = spatial[:, :, [0,16,1,17,32,33,3,19,4,20,5,21,6,22]]
    h = 16/case.n
    design = np.concatenate((spatial, correction*h, correction*h**2,
                             correction*h**3, correction[:, :, :6]*h**4), axis=2)
    return design, delta, weight, w0


def boundary_candidates():
    orders = ((0,0,0,0), (0,4,3,0), (0,6,5,0), (0,8,7,0), (0,10,8,0),
              (4,4,3,0), (6,6,5,0), (8,8,7,0), (0,6,5,4), (0,8,7,5),
              (0,10,8,6), (4,6,5,4), (6,8,7,5), (8,8,7,6))
    return {
        (count, *sub): [r*14+j for r, n in enumerate((count, *sub)) for j in range(n)]
        for count, sub in product((5,7,9,11,14), orders)
    }


def interior_candidates():
    base = list(range(12)) + [13,14]
    invariants = (base, base+[12], base+[12,15])
    orders = ((0,4,4,0), (0,6,6,0), (0,8,6,0), (0,12,6,0), (0,6,6,4),
              (0,8,8,4), (0,12,8,4), (0,12,8,6), (6,6,6,0), (8,8,6,0),
              (6,6,6,4), (6,8,8,6), (8,8,8,6), (0,14,14,0))
    return {
        (len(p), u, *sub):
            p + [16+j for j in p] + list(range(32, 32+u)) +
            [start+j for start, n in zip((39,53,67,81), sub) for j in range(n)]
        for p, u, sub in product(invariants, (4,5,6,7), orders)
    }


def normal_equations(data):
    design, delta, weight, *rest = data
    if rest:
        w0, = rest
        log_ratio = np.log((w0+delta)/w0)
        delta = (w0*(log_ratio-(w0*log_ratio).sum(axis=1, keepdims=True))).ravel()
        weighted_mean = (w0[:, :, None]*design).sum(axis=1, keepdims=True)
        design = (w0[:, :, None]*(design-weighted_mean)).reshape(-1, design.shape[-1])
        weight = np.repeat(weight, 3)
    return (design.T*weight) @ design, (design.T*weight) @ delta


def relative_errors(data, coefficients):
    design, delta, weight, *rest = data
    prediction = design @ coefficients
    if rest:
        w0, = rest
        w = w0[:, :, None]*np.exp(prediction-prediction.max(axis=1, keepdims=True))
        prediction = w/w.sum(axis=1, keepdims=True) - w0[:, :, None]
        prediction = prediction.reshape(-1, coefficients.shape[1])
        delta = delta.ravel()
        weight = np.repeat(weight, 3)
    numerator = (weight[:, None]*(prediction-delta[:, None])**2).sum(axis=0)
    return 100*np.sqrt(numerator/(weight*delta**2).sum())


def compare(fitting, selection, read, candidates):
    matrices, rhs = zip(*(normal_equations(read(case)) for case in fitting))
    gram, targets = sum(matrices), sum(rhs)
    keys, columns = zip(*candidates.items())
    coefficients = np.zeros((len(targets), len(keys)))
    for i, idx in enumerate(columns):
        sub = gram[np.ix_(idx, idx)]
        norm = np.sqrt(np.diag(sub))
        coefficients[idx, i] = np.linalg.solve(sub/norm[:, None]/norm[None, :], targets[idx]/norm)/norm
    errors = np.array([relative_errors(read(case), coefficients) for case in selection])
    means = errors.mean(axis=0)
    bands = np.array([errors[BLOCKS == band].mean(axis=0) for band in range(4)])
    best = int(means.argmin())
    allowed = np.flatnonzero((means <= 1.01*means[best]) & (bands <= 1.02*bands[:, best, None]).all(axis=0))
    selected = min(allowed, key=lambda i: (len(columns[i]), means[i]))
    for label, i in (("selected", selected), ("lowest error", best)):
        print(f"{label:>12} {keys[i]}  {len(columns[i])} coefficients  "
              f"{means[i]:.9g}%  bands {bands[:, i].tolist()}")
    return keys[selected]


def main():
    fitting = [load(n) for n in TRAIN]
    selection = [load(n) for n in SELECTION]
    print("Boundary (term counts by resolution power)")
    compare(fitting, selection, boundary_data, boundary_candidates())
    print("Interior (invariant count, corner count, resolution counts)")
    compare(fitting, selection, interior_data, interior_candidates())


if __name__ == "__main__":
    main()
