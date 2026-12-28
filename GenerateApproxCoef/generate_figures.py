"""Evaluate rounded displacement models and write figures and tables."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from octant_mesh import (
    OctantMesh, _axis_orbits, _fix_rep_coordinates, _octant_topology, _polar_representatives, validate_mesh,
)
from octant_mesh_approx import (
    _boundary_shift as boundary_model, _interior_weights as interior_model, _plane_weights as project,
)
from octant_mesh_symmetric import _PERMS


CORNERS = np.array(((0, 0), (1, 0), (0.5, np.sqrt(3) / 2)))
BOUNDARY_PLOT_N = (8, 16, 32, 64, 128, 256)
INTERIOR_PLOT_N = (16, 128, 256)
TABLE_N = (160, 192, 224)
VALIDATION_LAST_N = 256
ARROW_SCALE = 20


def magnitude(v):
    return np.abs(v) if v.ndim == 1 else np.linalg.norm(v, axis=1)


@dataclass(frozen=True)
class Case:
    n: int
    q: np.ndarray
    initial: np.ndarray
    reference: np.ndarray

    @property
    def edge(self):
        return (self.q[:, 0] == 0) & (self.q[:, 1] > 0) & (self.q[:, 1] < self.q[:, 2])

    @property
    def inside(self):
        return self.q[:, 0] > 0

    def boundary_data(self):
        t = self.q[self.edge, 1] / self.n
        points = self.initial[self.edge], self.reference[self.edge]
        a0, a1 = (np.arctan2(p[:, 1], p[:, 2]) for p in points)
        return t, a1 - a0, np.full(t.size, 2 / (self.n + 1))

    def interior_data(self):
        q = self.q[self.inside]
        initial = project(self.initial[self.inside])
        target = project(self.reference[self.inside]) - initial
        has_tie = (q[:, 0] == q[:, 1]) | (q[:, 1] == q[:, 2])
        orbit_size = np.where(q[:, 0] == q[:, 2], 1, np.where(has_tie, 3, 6))
        return q / self.n, initial, target, orbit_size / orbit_size.sum()


def load_case(path, n):
    saved = json.loads(path.read_bytes())
    rows = saved["points"]
    q = np.array([(r["i"], r["j"], n-r["i"]-r["j"]) for r in rows])
    p = np.array([r["xyz"] for r in rows])
    order = np.argsort(q, axis=1, kind="stable")
    q, p = (np.take_along_axis(a, order, axis=1) for a in (q, p))
    order = np.lexsort((q[:, 1], q[:, 0]))
    q, p = q[order], p[order]
    grid, _ = _octant_topology(n)
    expected = grid[(grid[:, 0] <= grid[:, 1]) & (grid[:, 1] <= grid[:, 2])]
    if saved["N"] != n or not np.array_equal(q, expected) or not np.isfinite(p).all():
        raise ValueError(f"{path}: invalid lattice data")
    return Case(n, q, _polar_representatives(q, n), p)


def predict(case, boundary, interior, spec, *, check_mesh=False):
    x, edge, edge_weights = case.boundary_data()
    iq, w0, vectors, weights = case.interior_data()
    predicted_boundary = boundary_model(case.n, x, boundary, spec)
    w = interior_model(case.n, iq, w0, interior, spec)
    updated = case.initial.copy()
    # Enforce tied components exactly after floating-point evaluation.
    updated[case.inside] = _fix_rep_coordinates(w, case.q[case.inside])
    theta = np.arctan2(case.initial[case.edge, 1], case.initial[case.edge, 2]) + predicted_boundary
    updated[case.edge, 1] = np.sin(theta)
    updated[case.edge, 2] = np.cos(theta)
    predicted_vectors = project(updated[case.inside]) - w0

    if check_mesh:
        ijk, faces = _octant_topology(case.n)
        orbit = _axis_orbits(ijk, case.n, _PERMS)
        vertices = orbit.expand(updated)
        if not orbit.is_exact(vertices):
            raise RuntimeError(f"N={case.n}: symmetry mismatch")
        validate_mesh(OctantMesh(case.n, 1.0, vertices, faces, ijk, "s3-displacement"))

    return (x, edge, edge_weights, predicted_boundary), (w0, vectors, weights, predicted_vectors)


def rms(values, weights):
    return np.sqrt(np.dot(weights, magnitude(values)**2))


def measure(data):
    _, reference, weights, predicted = data
    error = predicted - reference
    err_rms = rms(error, weights)
    ref_rms = rms(reference, weights)
    return err_rms, magnitude(error).max(initial=0), 100*err_rms/ref_rms if ref_rms else np.nan


def round_for_paper(cases, boundary, interior, spec):
    bands = np.array_split(np.arange(len(cases)), 4)
    rounded = []
    for index, fit in enumerate((boundary, interior)):
        if index == 0:
            data = [case.boundary_data() for case in cases]
            def evaluate(n, record, coeffs):
                return boundary_model(n, record[0], coeffs, spec)
        else:
            data = [case.interior_data() for case in cases]
            def evaluate(n, record, coeffs):
                q, w0, _, _ = record
                return interior_model(n, q, w0, coeffs, spec) - w0
        full = [evaluate(case.n, record, fit) for case, record in zip(cases, data)]
        model_squared = []
        for record, predicted in zip(data, full):
            reference, weights = record[-2:]
            model_squared.append(rms(predicted-reference, weights)**2)
        model_squared = np.asarray(model_squared)
        for digits in range(1, 13):
            candidate = np.array([float(format(a, f".{digits}g")) for a in fit])
            change_squared = np.array([
                rms(evaluate(case.n, record, candidate)-original, record[-1])**2
                for case, record, original in zip(cases, data, full)
            ])
            max_fraction = max(
                np.sqrt(change_squared[band].sum() / model_squared[band].sum())
                for band in bands
            )
            if max_fraction <= .01:
                rounded.append((candidate, digits, max_fraction))
                break
        else:
            raise RuntimeError("Could not round coefficient vector")
    return rounded


def write_rows(doc, name, rows):
    (doc / "latex" / name).write_text(
        "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows) + "\n", encoding="ascii"
    )


def tex_scientific(x, digits):
    mantissa, exponent = format(x, f".{digits-1}e").split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}" if int(exponent) else mantissa


def write_tables(doc, boundary, interior, errors, spec, training, validation):
    b, bd, bp = boundary
    c, cd, cp = interior
    def number(value, digits):
        return rf"\({tex_scientific(value, digits)}\)"

    counts = spec["boundary_counts"]
    starts = np.cumsum([0, *counts[:-1]])
    active = [(count, offset) for count, offset in zip(counts, starts) if count]
    write_rows(doc, "fourier_coefficient_rows.tex", (
        (j, *(number(b[offset+j], bd) if j < count else "--" for count, offset in active))
        for j in range(max(counts))
    ))
    symbols = {
        "s2": "s^2", "t2": "t^2", "s3": "s^3", "s2t": "s^2t", "st2": "st^2", "t3": "t^3",
        "s4": "s^4", "s3t": "s^3t", "t2/s": "t^2/s", "(t/s)2": "(t/s)^2", "st3": "st^3",
    }
    invariants = spec["interior_invariants"]
    width = len(invariants)
    write_rows(doc, "interior_coefficient_rows.tex", (
        (ell+1, rf"\({symbols.get(f, f)}\)", number(c[ell], cd), number(c[ell+width], cd))
        for ell, f in enumerate(invariants)
    ))
    corner_terms = spec["interior_corner_terms"]
    sub_counts = spec["interior_resolution_counts"]
    sub_starts = 2*width + corner_terms + np.cumsum([0, *sub_counts[:-1]])
    terms = (r"q_a", "q_a^2", "q_a s", "q_a^2 s", "u_a", "u_a^2", "u_a^3", "u_a^4")
    write_rows(doc, "interior_resolution_rows.tex", (
        (rf"\({term}\)",
         number(c[2*width+j-4], cd) if j >= 4 else "--",
         *(number(c[offset+j], cd) if j < count else "--" for count, offset in zip(sub_counts, sub_starts)))
        for j, term in enumerate(terms)
    ))
    shown = sorted((set(TABLE_N) | {validation[0], validation[-1]}) & set(validation))
    reserved = [n for n in validation if n % 4 == 0]
    for index, name, scale, places in ((0, "fourier_error_rows.tex", 1e9, 7), (1, "interior_error_rows.tex", 1e6, 4)):
        write_rows(doc, name, (
            (n, f"{scale*r:.3f}", f"{scale*m:.3f}", f"{rel:.{places}f}")
            for n in shown for r, m, rel in [errors[n][index]]
        ))
    fields = {
        "BoundaryCount": str(len(b)), "InteriorCount": str(len(c)),
        "BoundaryOrders": "(" + ",".join(str(v) for v in counts) + ")",
        "BoundaryDigits": str(bd), "InteriorDigits": str(cd),
        "BoundaryRoundingPercent": f"{np.ceil(10000*bp)/100:.2f}",
        "InteriorRoundingPercent": f"{np.ceil(10000*cp)/100:.2f}",
        "CheckFirst": str(validation[0]), "CheckLast": str(validation[-1]), "CheckCount": str(len(validation)),
        "CheckIndependentCount": str(len(reserved)),
        "FitFirst": str(training[0]), "FitLast": str(training[-1]), "FitCount": str(len(training)),
    }
    for index, label, places in ((0, "Boundary", 7), (1, "Interior", 4)):
        values = [errors[n][index][2] for n in validation]
        independent = [errors[n][index][2] for n in reserved]
        fitting = [errors[n][index][2] for n in training]
        fields[f"{label}FitMeanError"] = f"{np.mean(fitting):.{places}f}"
        fields[f"{label}MinError"] = f"{min(values):.{places}f}"
        fields[f"{label}MaxError"] = f"{max(values):.{places}f}"
        fields[f"{label}MeanError"] = f"{np.mean(values):.{places}f}"
        fields[f"{label}IndependentMean"] = f"{np.mean(independent):.{places}f}"
    (doc / "latex" / "approximation_summary.tex").write_text(
        "\n".join(rf"\newcommand{{\{key}}}{{{value}}}" for key, value in fields.items()) + "\n", encoding="ascii"
    )
    print(fields)


def boundary_figure(doc, samples, coefficients, errors, spec, training, validation, japanese):
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.55, 2.9), layout="constrained")
    colors = plt.get_cmap("tab10")(np.arange(len(BOUNDARY_PLOT_N)))
    for n, color in zip(BOUNDARY_PLOT_N, colors):
        x, d = samples[n][0][:2]
        midpoint = [.5] if n % 2 == 0 else []
        x_full = np.r_[0, x, midpoint, 1-x[::-1], 1]
        d_full = np.r_[0, d, [0]*len(midpoint), -d[::-1], 0]
        left.plot(x_full, 1000*d_full, label=f"$N={n}$", color=color, lw=1.0)
    x = np.linspace(0, .5, 301)
    y = boundary_model(spec["training_last_n"], x, coefficients, spec)
    y[[0, -1]] = 0
    left.plot(np.r_[x, 1-x[-2::-1]], 1000*np.r_[y, -y[-2::-1]], "k--", lw=1.1,
              label="近似式" if japanese else "Fourier fit")
    right.axvline(training[-1] + .5, color=".5", lw=.8)
    right.plot(training, [errors[n][0][2] for n in training], lw=1.2, color="#2b6797",
               label="当てはめ" if japanese else "Fit")
    right.plot(validation, [errors[n][0][2] for n in validation], lw=1.0, color="#a95034",
               label="検証" if japanese else "Verification")
    left.set(xlabel="$x=j/N$", ylabel="角度変位 (mrad)" if japanese else "Angular shift (mrad)", xlim=(0, 1))
    left.axhline(0, color=".6", lw=.6)
    right.set(xlabel="$N$", ylabel="相対RMS誤差 (%)" if japanese else "Relative RMS error (%)", yscale="log")
    for ax in (left, right):
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8.5)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncols=3,
                  handletextpad=.4, columnspacing=.8, frameon=False, fontsize=8)
    fig.savefig(doc / "figures" / f"fourier_boundary{'_ja' if japanese else ''}.pdf")
    plt.close(fig)


def interior_figure(doc, samples, cases, japanese):
    fig, axes = plt.subplots(2, 3, figsize=(6.55, 4.4))
    fig.subplots_adjust(left=.1, right=.993, bottom=.11, top=.91, wspace=.10, hspace=.17)
    alternate = ("収束結果", "近似結果") if japanese else ("Converged", "Approximation")
    for text, y in zip(alternate, (.72, .29)):
        fig.text(.035, y, text, rotation=90, ha="center", va="center", fontsize=9)
    message = f"矢印の長さは変位の{ARROW_SCALE}倍" if japanese else f"Arrows are magnified {ARROW_SCALE} times."
    fig.text(.52, .045, message, ha="center", fontsize=9)
    for col, n in enumerate(INTERIOR_PLOT_N):
        case = cases[n]
        w0, real, _, predicted = samples[n][1]
        q = case.q[case.inside]
        chosen = (q % (n//8) == 0).all(axis=1)
        expanded_indices = np.concatenate([q[chosen][:, axes] for axes in _PERMS])
        _, unique = np.unique(expanded_indices, axis=0, return_index=True)

        def expand(v):
            return np.concatenate([v[chosen][:, axes] for axes in _PERMS])[unique]

        origin = expand(w0) @ CORNERS
        axes[0, col].set_title(f"$N={n}$", fontsize=10)
        for ax, delta, color in zip(axes[:, col], (real, predicted), ("#225fa1", "#287866")):
            ax.plot(*CORNERS[[0, 1, 2, 0]].T, color="#556372", lw=.8)
            for axis in range(3):
                others = CORNERS[np.arange(3) != axis]
                for level in (.25, .5, .75):
                    ax.plot(*(level*CORNERS[axis] + (1-level)*others).T, color="#e5eaf0", lw=.5)
            for point, name, offset in zip(CORNERS, ("$e_x$", "$e_y$", "$e_z$"), ((-4,-10),(4,-10),(0,4))):
                ax.annotate(name, point, xytext=offset, textcoords="offset points",
                            ha="center", color="#3f4d5b", fontsize=8)
            ax.scatter(*origin.T, color="#8a98a9", s=4, linewidths=0)
            arrows = ARROW_SCALE * expand(delta) @ CORNERS
            visible = np.linalg.norm(arrows, axis=1) > 1e-13
            ax.quiver(*origin[visible].T, *arrows[visible].T, color=color, angles="xy",
                      scale_units="xy", scale=1, width=.006, headwidth=3.6, headlength=4.5)
            ax.set(xlim=(-.07, 1.07), ylim=(-.08, .96), aspect="equal")
            ax.set_axis_off()
    fig.savefig(doc / "figures" / f"vector_interior{'_ja' if japanese else ''}.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("doc_dir", type=Path)
    parser.add_argument("--coefficients", type=Path, default=Path(__file__).with_name("coefficients.json"))
    parser.add_argument("--japanese-font", type=Path)
    args = parser.parse_args()
    raw = json.loads(args.coefficients.read_text(encoding="utf-8"))
    training = range(raw["training_first_n"], raw["training_last_n"]+1)
    cases = {n: load_case(ROOT / "results_multiprecision" / f"division_result_{n}.json", n) for n in training}
    boundary, interior = round_for_paper(list(cases.values()), np.asarray(raw["boundary"], float),
                                         np.asarray(raw["interior"], float), raw)
    validation = range(training.stop, VALIDATION_LAST_N+1)
    cases.update({n: load_case(ROOT / "results_high_precision" / f"division_result_{n}.json", n) for n in validation})
    selected = set(BOUNDARY_PLOT_N) | set(INTERIOR_PLOT_N)
    samples, errors = {}, {}
    for n, case in cases.items():
        data = predict(case, boundary[0], interior[0], raw, check_mesh=True)
        errors[n] = tuple(map(measure, data))
        if n in selected:
            samples[n] = data

    write_tables(args.doc_dir, boundary, interior, errors, raw, training, validation)
    plt.rcParams.update({"pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
    boundary_figure(args.doc_dir, samples, boundary[0], errors, raw, training, validation, japanese=False)
    interior_figure(args.doc_dir, samples, cases, japanese=False)
    if args.japanese_font:
        font_manager.fontManager.addfont(args.japanese_font)
        family = font_manager.FontProperties(fname=args.japanese_font).get_name()
        with plt.rc_context({"font.family": family}):
            boundary_figure(args.doc_dir, samples, boundary[0], errors, raw, training, validation, japanese=True)
            interior_figure(args.doc_dir, samples, cases, japanese=True)


if __name__ == "__main__":
    main()
