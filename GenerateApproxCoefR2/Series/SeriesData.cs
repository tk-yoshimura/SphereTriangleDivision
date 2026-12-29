using SphereTriangleDivisionMP;
using Point = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal sealed record SearchOptions(
    string InputDirectory = "results_multiprecision",
    string OutputDirectory = "GenerateApproxCoefR2/series_search_results",
    int MaxNumeratorDegree = 8,
    int MaxDenominatorDegree = 3,
    int Iterations = 8);

internal sealed record SeriesSample(double[] Basis, double[] Powers, double XFactor, double YFactor,
                                    double V, double TargetX, double TargetY, double Weight);

internal sealed record SeriesData(SeriesSample[] Training, SeriesSample[] Selection, SeriesSample[] All) {
    public const int FirstN = 4;
    public const int LastN = 64;
    public const int LastOrder = 4;
    public const double ResolutionScale = 4;

    public static SeriesData Load(SearchOptions options) {
        int degree = Math.Max(options.MaxNumeratorDegree, options.MaxDenominatorDegree);
        List<SeriesSample> training = [], selection = [], all = [];
        for (int n = FirstN; n <= LastN; n++) {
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
            double[] powers = new double[LastOrder + 1];
            powers[0] = 1;
            for (int k = 1; k < powers.Length; k++) {
                powers[k] = powers[k - 1]*(ResolutionScale / n);
            }

            for (int index = 0; index < initial.Length; index++) {
                SymmetricLattice.Representative rep = lattice.Representatives[index];
                (int i, int j) = rep.Key;
                int k = n - i - j;
                int orbit = i == k ? 1 : i == j || j == k ? 3 : 6;
                double weight = (double)orbit / lattice.Keys.Length;

                // Project and subtract at reference precision before converting the fit data.
                Point start = Project(initial[index]), end = Project(reference[index]);
                Point delta = end - start;
                var u = 1 - (start.Z - start.Y);
                var v = u == 0 ? u : start.X == start.Y ? 1 : 3*start.X/u;
                double a = (double)u, b = (double)v;
                double scale = Math.Sqrt(weight);
                SeriesSample sample = new(
                    SpatialBasis.Evaluate(a, b, degree), powers, scale*a*(1 - a), scale*a*b*(1 - b), b,
                    scale*(double)(delta.Y - delta.Z)*SeriesModel.InvSqrt2,
                    scale*(double)delta.X*(3*SeriesModel.InvSqrt6), weight);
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

    public static IEnumerable<(int U, int V)> Terms(int degree) {
        for (int total = 0; total <= degree; total++) {
            for (int a = 0; a <= total; a++) {
                yield return (a, total - a);
            }
        }
    }

    public static double[] Evaluate(double u, double v, int degree) {
        double[] a = Chebyshev(2*u - 1, degree), b = Chebyshev(2*v - 1, degree);
        double[] values = new double[Count(degree)];
        int i = 0;
        foreach (var (x, y) in Terms(degree)) {
            values[i++] = a[x]*b[y];
        }
        return values;
    }

    private static double[] Chebyshev(double x, int degree) {
        double[] values = new double[degree + 1];
        values[0] = 1;
        if (degree > 0) {
            values[1] = x;
        }
        for (int i = 2; i <= degree; i++) {
            values[i] = 2*x*values[i - 1] - values[i - 2];
        }
        return values;
    }
}
