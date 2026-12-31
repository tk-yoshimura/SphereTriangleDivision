"""Plot the R3 accuracy–cost comparison and the N=256 quotient fields."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.tri import LinearTriInterpolator, Triangulation
from numpy.polynomial.chebyshev import chebval2d


PICKS = {
    "budget_48": "#5875a4",
    "budget_96": "#007b77",
    "budget_160": "#bf5436",
    "equal_degree": "#777777",
}
FIELD_TITLES = (r"(d) $\Delta u/[u(1-u)]$", r"(f) $\Delta v/[uv(1-v)]$")


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def tradeoff(directory, comparison):
    candidates = read_rows(directory / "tuning.csv")
    fig, (cost, extension) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for rational, color, marker, label in (
        (False, "#6a85ad", "o", "Polynomial"),
        (True, "#ad593c", "^", "Shared denominator"),
    ):
        rows = [row for row in candidates if (int(row["denominator_degree"]) > 0) == rational]
        cost.scatter([int(row["coefficients"]) for row in rows], [float(row["rms"]) for row in rows],
                     c=color, marker=marker, s=20, alpha=.62, label=label)
    front = []
    for row in sorted(candidates, key=lambda row: (int(row["coefficients"]), float(row["rms"]))):
        point = (int(row["coefficients"]), float(row["rms"]))
        if not front or point[1] < front[-1][1]:
            front.append(point)
    cost.step(*zip(*front), where="post", color="#26364a", linewidth=1.1, label="Pareto frontier")
    cost.set(xlabel="Free coefficients", ylabel="Projected-displacement RMS",
             yscale="log", title="Interleaved validation")
    cost.legend(frameon=False, fontsize=8)

    groups = list(dict.fromkeys(row["dataset"] for row in comparison if row["dataset"] != "tuning"))
    for key, color in PICKS.items():
        rows = {row["dataset"]: row for row in comparison if row["selection"] == key}
        if not all(group in rows for group in groups):
            continue
        extension.plot(groups, [float(rows[group]["rms"]) for group in groups], "-o", color=color,
                       markersize=4, label=f"{rows[groups[0]]['coefficients']} coeff.")
    extension.set(ylabel="Projected-displacement RMS", yscale="log", title="Held-out subdivisions")
    extension.legend(frameon=False, fontsize=8)
    for ax in (cost, extension):
        ax.grid(which="major", color="#dfe6ed", linewidth=.5)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(directory / "approximation_tradeoff.png", dpi=220)
    plt.close(fig)


def evaluate(coefficients, degree, u, v):
    grid = np.zeros((degree + 1, degree + 1))
    for value, (a, b) in zip(coefficients, ((a, total-a) for total in range(degree+1) for a in range(total+1)), strict=True):
        grid[a, b] = float(value)
    return chebval2d(2*u-1, 2*v-1, grid)


def predict(model, n, u, v, component):
    configuration = model["Configuration"]
    warp = configuration["Warp"]
    if warp == "SquareRoot":
        u = np.sqrt(u)
    elif warp == "Stretch":
        u = 9*u/(1+8*u)
    denominator = evaluate([1, *model["SharedDenominator"]], configuration["Denominator"], u, v)
    numerator = sum(evaluate(term[component], term["NumeratorDegree"], u, v) / n**term["Order"]
                    for term in model["Terms"])
    return numerator / denominator


def fields(directory, validation_csv, comparison):
    models = json.loads((directory / "models.json").read_text())
    model = next(model for model in models if model["Selection"] == "budget_96")
    samples = np.genfromtxt(validation_csv, delimiter=",", skip_header=1, filling_values=np.nan)
    n = int(samples[0, 0])
    if np.any(samples[:, 0] != n):
        raise ValueError("The field figure requires a single held-out subdivision.")
    i, j = samples[:, 1], samples[:, 2]
    k = n - i - j
    weight = np.where(i == k, 1, np.where((i == j) | (j == k), 3, 6))
    axes = (np.arange(480) + .5) / 480
    grid = np.meshgrid(axes, axes)
    cmap = LinearSegmentedColormap.from_list("signed", ("#b2182b", "#ffffff", "#2166ac"), N=257)
    cmap.set_bad("#d6d6d6")
    metrics = next(row for row in comparison if row["selection"] == "budget_96" and row["dataset"] == f"N={n}")
    fig, panels = plt.subplots(2, 3, figsize=(10, 6.1), layout="constrained")
    for r, component in enumerate(("X", "Y")):
        valid = np.isfinite(samples[:, 7+r]) & (samples[:, 3] >= .025)
        u, v = samples[valid, 3:5].T
        measured = samples[valid, 7+r]
        estimate = predict(model, n, u, v, component)
        residual = estimate - measured
        rms = np.sqrt(np.average(residual**2, weights=weight[valid]))
        np.testing.assert_allclose(rms, float(metrics[f"quotient_{component.lower()}_rms"]), rtol=1e-8)
        triangle = Triangulation(u, v)
        layers = [LinearTriInterpolator(triangle, 1000*value)(*grid) for value in (measured, estimate, residual)]
        extent = max(np.ma.max(np.abs(image)) for image in layers[:2])
        error_extent = np.ma.max(np.abs(layers[2]))
        images = []
        for c, (ax, layer, title) in enumerate(zip(panels[r], layers, ("Reference", "Approximation", "Approx. − reference"))):
            limit = extent if c < 2 else error_extent
            images.append(ax.imshow(layer, origin="lower", extent=(0, 1, 0, 1), cmap=cmap,
                                    norm=Normalize(-limit, limit), interpolation="nearest"))
            ax.set(xlabel="$u$", ylabel="$v$" if c == 0 else "", xticks=(0, .5, 1), yticks=(0, .5, 1))
            ax.set_title(f"{FIELD_TITLES[r]}  {title}", loc="left", fontsize=9)
        fig.colorbar(images[0], ax=panels[r, :2], shrink=.74, label="$10^{-3}$")
        fig.colorbar(images[2], ax=panels[r, 2], shrink=.74, label="$10^{-3}$")
    fig.suptitle(f"Held-out N = {n}  ·  {model['Configuration']['CoefficientCount']} coefficients")
    fig.savefig(directory / "approximation_n256.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("n256_csv", type=Path)
    args = parser.parse_args()
    comparison = read_rows(args.results / "comparison.csv")
    tradeoff(args.results, comparison)
    fields(args.results, args.n256_csv, comparison)


if __name__ == "__main__":
    main()
