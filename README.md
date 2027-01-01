# Sphere Triangle Division

[日本語](README_JP.md)

Place the vertices of a mesh with $N^2$ planar triangles on the octant $x,y,z\ge 0$ of the unit sphere ($R=1$). The Gauss–Newton solver minimizes the variance of their areas while preserving all six permutations of the Cartesian axes ($S_3$).

## Report

[Report](document/s3_gauss_newton.pdf)

## Run

### Python

From the repository root, install NumPy and SciPy.

```sh
python -m pip install numpy scipy
```

```python
from pathlib import Path

from octant_mesh_io import save_mesh_json
from octant_mesh_symmetric import optimize_symmetric_octant

result = optimize_symmetric_octant(32)
if not result.converged:
    raise RuntimeError(result.message)

initial, first, final = (result.history[k].variance for k in (0, 1, -1))
print(f"Planar area variance: {initial:.4e} -> {first:.4e} -> {final:.4e}")

path = Path("results_symmetric/octant_mesh_N32_exact.json")
path.parent.mkdir(exist_ok=True)
save_mesh_json(path, result.mesh, symmetry="s3", tolerance=0)
```

Use `load_mesh_json` to restore the coordinates and connectivity. For plots, install `matplotlib` and `notebook` and open the [demo notebook](Notebooks/sphere_octant_division_with_area_optimizer.ipynb). Set `N_values = range(3, 33)` in the [batch notebook](Notebooks/batch_area_optimizer.ipynb) to run the benchmark range.

### Direct point approximation

`approximate_point` uses the Python standard library to evaluate the fitted
displacement for one representative vertex on the unit sphere. The
[implementation](octant_mesh_approx.py) includes the standard-basis coefficients
rounded to 12 significant digits for total degrees $(8,4,3,2)$.

```python
from octant_mesh_approx import approximate_point

x, y, z = approximate_point(1, 2, 5, 8)
```

The inputs are integers satisfying $N>0$, $0\le i\le j\le k$, and
$i+j+k=N$. An invalid input raises `AssertionError`.

### High-precision C#

[SphereTriangleDivisionHP](SphereTriangleDivisionHP) targets .NET 10. It calculates with `qdouble` and saves coordinates at `ddouble` precision. These commands generate fresh meshes and refine a saved mesh, respectively.

```sh
dotnet run -c Release --project SphereTriangleDivisionHP -- --n 16,32
dotnet run -c Release --project SphereTriangleDivisionHP -- --n 32 --input-dir results
```

The default output is `results_high_precision/division_result_*.json`. `--input-dir` accepts the indexed point format and the Python solver's compact JSON with `s3` symmetry.

### Multiprecision C#

[SphereTriangleDivisionMP](SphereTriangleDivisionMP) refines the meshes in
`results_high_precision/` using `MultiPrecision<Pow2.N32>` (1024-bit mantissa).
The default scaled-gradient tolerance is `1e-270`. To refine two saved meshes,
run this command from the repository root.

```sh
dotnet run -c Release --project SphereTriangleDivisionMP -- --n 16,32
```

With no `--n`, the program processes every mesh in the input directory.
It writes converged meshes to `results_multiprecision/division_result_*.json`
in the indexed format, with coordinates rounded to 250 significant digits.
To retain the digits when reading in Python, use
`json.load(file, parse_float=decimal.Decimal)`.
Use `--input-dir` and `--output-dir` to select other directories, or
`--polar --n 16` to start from a fresh Polar mesh.

### Chebyshev approximation

Use `SearchBestChebyshev` to search the spatial and inverse-subdivision degrees.
Use `GenerateChebyshevCoef` to fit the chosen degrees and export Chebyshev and monomial coefficients.
[Search options](SearchBestChebyshev/README.md) · [Coefficient generation](GenerateChebyshevCoef/README.md)

## Algorithm

The initial mesh is formed by averaging three polar charts related by cyclic axis permutation.

Each lattice index $(i,j,k)$ satisfies $i+j+k=N$. Keep the representative with $i\le j\le k$ and recover the other vertices by permuting its coordinates. Zero indices fix coordinates to zero, and equal indices share a coordinate value. The reduced system has $(N^2-1-3\mathbf{1}_{2\mid N}-2\mathbf{1}_{3\mid N})/6$ tangent degrees of freedom.

Let $m=N^2$. For representative face $t$, let $w_t$ count the faces in its orbit and let $a_t=\tfrac12\lVert(b-a)\times(c-a)\rVert$ be its planar area. The weighted residual gives the population variance over all faces.

$$
z_t=\sqrt{w_t},\qquad
\bar a=\frac{\sum_t w_t a_t}{m},\qquad
r_t=m z_t(a_t-\bar a),\qquad
\operatorname{Var}(a)=\frac{\lVert r\rVert^2}{m^3}.
$$

Let $G=m\,\operatorname{diag}(z)D a$ be the sparse Jacobian of the uncentered areas in representative tangent coordinates. Differentiating the mean gives $J=(I-zz^\mathsf{T}/m)G$. Each damped step solves the bordered system with $v=G^\mathsf{T}z$.

$$
\begin{bmatrix}G^\mathsf{T}G+\lambda I & -v\\-v^\mathsf{T} & m\end{bmatrix}
\begin{bmatrix}u\\\eta\end{bmatrix}
=
\begin{bmatrix}-G^\mathsf{T}r\\ z^\mathsf{T}r\end{bmatrix}.
$$

Backtracking normalizes the moved representatives onto the unit sphere and restores the other vertices by permutation. Accepted steps stay within the octant, preserve face orientation and boundary order, and sufficiently decrease the variance. [Python solver](octant_mesh_symmetric.py)

## Results

For $N=3,\ldots,32$, Python reached the gradient tolerance in 7–10 accepted updates on every mesh. At $N=32$, symmetry reduces 1,023 tangent degrees of freedom to 170 and groups 1,024 faces into 187 orbits. The [results directory](results/) stores converged coordinates as compact `division_result_*.json` files. [load_mesh_json](octant_mesh_io.py) reconstructs every vertex exactly.

### Planar area heatmaps

From left to right, the columns show the initial $S_3$ mesh, the mesh after the first accepted Gauss–Newton update, and the converged mesh. The color is the percentage deviation of each planar face area from its mesh mean, $100(a_t-\bar a)/\bar a$. All panels share the same scale.

![Planar area heatmaps for N=8, 16, and 32 at initialization, after one accepted update, and at convergence](figures/s3_planar_area_heatmap.svg)

### Variance through the accepted updates

The left panel shows the planar area variance $V_k$ on a logarithmic scale. The right panel shows $V_k/V_0$. The dashed line marks the first accepted update.

![Planar face-area variance and fraction of initial variance by accepted update](figures/s3_planar_variance_history.svg)

| $N$ | Initial $V_0$ | First update $V_1$ | Converged $V_K$ | Total decrease |
| ---: | ---: | ---: | ---: | ---: |
| 8 | $2.428\times10^{-6}$ | $2.177\times10^{-6}$ | $2.174\times10^{-6}$ | 10.46% |
| 16 | $4.311\times10^{-8}$ | $3.545\times10^{-8}$ | $3.538\times10^{-8}$ | 17.94% |
| 32 | $7.554\times10^{-10}$ | $5.690\times10^{-10}$ | $5.584\times10^{-10}$ | 26.07% |

The companion paper includes the full benchmark and the derivation of the reduced system. [SphereTriangleDivisionDoc](https://github.com/tk-yoshimura/SphereTriangleDivisionDoc)

[MIT License](LICENSE)
