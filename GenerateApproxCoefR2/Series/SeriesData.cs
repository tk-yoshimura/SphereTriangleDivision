using SphereTriangleDivisionMP;
using Point = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16>;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal sealed record SearchOptions(
    string InputDirectory = "results_multiprecision",
    string OutputDirectory = "GenerateApproxCoefR2/series_search_results",
    int MaxNumeratorDegree = 16,
    int MaxDenominatorDegree = 4);

internal sealed record SeriesSample(Real[] Basis, Real[] Powers, Real XFactor, Real YFactor,
                                    Real U, Real V, Real TargetX, Real TargetY, Real Weight);

internal sealed record SeriesData(SeriesSample[] Training, SeriesSample[] Selection, SeriesSample[] All) {
    public const int FirstN = 4;
    public const int LastN = 128;
    public const int LastOrder = 4;
    public const int ResolutionScale = 4;

    public static SeriesData Load(SearchOptions options) =>
        Load(options, Enumerable.Range(FirstN, LastN - FirstN + 1));

    internal static SeriesData Load(SearchOptions options, IEnumerable<int> subdivisions) {
        int degree = Math.Max(options.MaxNumeratorDegree, options.MaxDenominatorDegree);
        List<SeriesSample> training = [], selection = [], all = [];
        Real horizontal = SeriesModel.InvSqrt2, vertical = 3*SeriesModel.InvSqrt6;
        foreach (int n in subdivisions) {
            string file = Path.Combine(options.InputDirectory, $"division_result_{n}.json");
            DivisionResult saved = DivisionResultJson.Load(file);
            if (saved.N != n) {
                throw new ArgumentException($"Subdivision in {file} disagrees with its filename.");
            }
            SymmetricLattice lattice = new(n);
            Point[] initial = lattice.Initialize(null);
            Point[] reference = lattice.Initialize(saved.Positions);
            if (!lattice.IsFeasible(lattice.Expand(reference), 0, out _)) {
                throw new InvalidOperationException($"N={n}: infeasible reference mesh.");
            }
            Real[] powers = new Real[LastOrder + 1];
            powers[0] = Real.One;
            Real h = (Real)ResolutionScale / n;
            for (int k = 1; k < powers.Length; k++) {
                powers[k] = powers[k - 1]*h;
            }

            for (int index = 0; index < initial.Length; index++) {
                SymmetricLattice.Representative rep = lattice.Representatives[index];
                (int i, int j) = rep.Key;
                int k = n - i - j;
                int orbit = i == k ? 1 : i == j || j == k ? 3 : 6;
                Real weight = (Real)orbit / lattice.Keys.Length;

                Point start = Project(initial[index]), end = Project(reference[index]);
                Point delta = end - start;
                Real u = 1 - (start.Z - start.Y);
                Real v = u == 0 ? Real.Zero : start.X == start.Y ? Real.One : 3*start.X/u;
                Real scale = Real.Sqrt(weight);
                SeriesSample sample = new(
                    SpatialBasis.Evaluate(u, v, degree), powers, scale*u*(1 - u), scale*u*v*(1 - v), u, v,
                    scale*(delta.Y - delta.Z)*horizontal, scale*delta.X*vertical, weight);
                all.Add(sample);
                ((i + 2*j + n) % 5 == 0 ? selection : training).Add(sample);
            }
        }
        return new SeriesData([.. training], [.. selection], [.. all]);
    }

    private static Point Project(Point p) => p / (p.X + p.Y + p.Z);
}

internal static class SpatialBasis {
    public static int Count(int degree) => (degree + 1)*(degree + 2)/2;
    public static int Index(int u, int v) {
        int total = u + v;
        return total*(total + 1)/2 + u;
    }

    public static IEnumerable<(int U, int V)> Terms(int degree) {
        for (int total = 0; total <= degree; total++) {
            for (int a = 0; a <= total; a++) {
                yield return (a, total - a);
            }
        }
    }

    public static Real[] Evaluate(Real u, Real v, int degree) {
        Real[] a = Chebyshev(2*u - 1, degree), b = Chebyshev(2*v - 1, degree);
        Real[] values = new Real[Count(degree)];
        int i = 0;
        foreach (var (x, y) in Terms(degree)) {
            values[i++] = a[x]*b[y];
        }
        return values;
    }

    private static Real[] Chebyshev(Real x, int degree) {
        Real[] values = new Real[degree + 1];
        values[0] = Real.One;
        if (degree > 0) {
            values[1] = x;
        }
        for (int i = 2; i <= degree; i++) {
            values[i] = 2*x*values[i - 1] - values[i - 2];
        }
        return values;
    }
}
