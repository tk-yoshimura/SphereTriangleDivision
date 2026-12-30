using SphereTriangleDivisionMP;
using System.Globalization;
using Point = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16>;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal readonly record struct Displacement(Real X, Real Y) {
    public static Displacement operator +(Displacement a, Displacement b) => new(a.X + b.X, a.Y + b.Y);
    public static Displacement operator -(Displacement a, Displacement b) => new(a.X - b.X, a.Y - b.Y);
    public Real SquareNorm => X * X + Y * Y;
}

internal readonly record struct SeriesSample(int N, int I, int J, Real U, Real V, Real[] InversePowers,
    Real XFactor, Real YFactor, Displacement Target, Real Weight, bool IsSelection) {
    private static readonly Real invSqrt2 = 1 / Real.Sqrt(2);
    private static readonly Real invSqrt6 = 1 / Real.Sqrt(6);

    public Real? NormalizedX => XFactor == 0 ? null : Target.X / XFactor;
    public Real? NormalizedY => YFactor == 0 ? null : Target.Y / YFactor;

    public Displacement ProjectDisplacement(Displacement value) => new(value.X * invSqrt2, (value.Y + V * value.X) * invSqrt6);
}

internal readonly record struct RegressionPoint(Real U, Real V, Real[] InversePowers, Real Target, Real Weight);

internal sealed record RegressionPoints(RegressionPoint[] X, RegressionPoint[] Y);

internal static class VariableTransform {
    private const int MinimumRegressionUDenominator = 40;
    public static readonly Real MinimumRegressionU = Real.One / MinimumRegressionUDenominator;

    public static IEnumerable<SeriesSample> Transform(RawMesh raw, int maxOrder) {
        int n = ParseIndex(raw.N);
        if (n != raw.ExpectedN) {
            throw new InvalidDataException($"Subdivision in {raw.Path} is {n}, expected {raw.ExpectedN}.");
        }

        SymmetricLattice lattice = new(n);
        DivisionResult mesh = ParseMesh(raw, lattice);
        Point[] initial = lattice.Initialize(null);
        Point[] reference = lattice.Initialize(mesh.Positions);
        if (!lattice.IsFeasible(lattice.Expand(reference), Real.Zero, out _)) {
            throw new InvalidDataException($"N={n}: infeasible reference mesh.");
        }

        Real[] inversePowers = new Real[maxOrder + 1];
        inversePowers[0] = Real.One;
        for (int order = 1; order < inversePowers.Length; order++) {
            inversePowers[order] = inversePowers[order - 1] / n;
        }

        for (int index = 0; index < initial.Length; index++) {
            var (i, j) = lattice.Representatives[index].Key;
            int k = n - i - j;
            int multiplicity = i == k ? 1 : i == j || j == k ? 3 : 6;
            Real weight = (Real)multiplicity / lattice.Keys.Length;

            Point delta = Project(reference[index]) - Project(initial[index]);
            Real u = (Real)UIndex(i, j) / n;
            Real v = j == 0 ? Real.Zero : (Real)i / j;
            Real xFactor = u * (1 - u);
            Real yFactor = u * v * (1 - v);
            Real x = delta.Y - delta.Z;
            Real y = 3 * delta.X - v * x;

            yield return new SeriesSample(n, i, j, u, v, inversePowers, xFactor, yFactor, new Displacement(x, y), weight,
                (i + 2L * j + n) % 5 == 0);
        }
    }

    public static RegressionPoints ForRegression(SeriesSample[] samples) {
        List<RegressionPoint> x = [], y = [];
        foreach (SeriesSample sample in samples) {
            // Compare the index ratio exactly so u = 1/40 is included.
            if (MinimumRegressionUDenominator * UIndex(sample.I, sample.J) < sample.N) {
                continue;
            }
            if (sample.NormalizedX is { } targetX) {
                x.Add(new RegressionPoint(sample.U, sample.V, sample.InversePowers, targetX, sample.Weight));
            }
            if (sample.NormalizedY is { } targetY) {
                y.Add(new RegressionPoint(sample.U, sample.V, sample.InversePowers, targetY, sample.Weight));
            }
        }
        return new RegressionPoints([.. x], [.. y]);
    }

    private static long UIndex(int i, int j) => i + 2L * j;

    private static DivisionResult ParseMesh(RawMesh raw, SymmetricLattice lattice) {
        int n = lattice.N;
        Dictionary<(int, int, int), Point> canonical = [];

        if (raw.Compact is { } compact) {
            int expected = lattice.Representatives.Length - (compact.OmitCorners ? 1 : 0);
            if (compact.Symmetry != "s3" || ParseNumber(compact.Radius) != Real.One ||
                ParseIndex(compact.RepresentativeCount) != expected || raw.Samples.Length != expected ||
                ParseIndex(compact.VertexCount) != lattice.Keys.Length) {
                throw new InvalidDataException($"Inconsistent compact mesh metadata in {raw.Path}.");
            }

            int row = 0;
            foreach (var representative in lattice.Representatives) {
                var (i, j) = representative.Key;
                int k = n - i - j;
                canonical.Add((i, j, k), compact.OmitCorners && k == n ? new Point(0, 0, 1) : ParsePoint(raw.Samples[row++]));
            }
        }
        else {
            foreach (RawSample sample in raw.Samples) {
                int i = ParseIndex(sample.I!), j = ParseIndex(sample.J!);
                if (i > n || j > n - i) {
                    throw new InvalidDataException($"Point index ({i}, {j}) is outside the lattice in {raw.Path}.");
                }

                int k = n - i - j;
                Point point = DivisionResultJson.ApplyIndexAveraging(ParsePoint(sample), i, j, k);
                var (key, canonicalPoint) = LatticeSymmetry.CanonicalizeTriplet(i, j, k, point);
                if (!canonical.TryAdd(key, canonicalPoint) && canonical[key] != canonicalPoint) {
                    throw new InvalidDataException($"Conflicting coordinates for vertex orbit {key} in {raw.Path}.");
                }
            }
        }

        if (canonical.Count != lattice.Representatives.Length) {
            throw new InvalidDataException($"Missing vertex coordinates in {raw.Path}.");
        }
        return DivisionResultJson.Expand(n, canonical);
    }

    private static int ParseIndex(string value) => int.Parse(value, NumberStyles.None, CultureInfo.InvariantCulture);

    private static Real ParseNumber(string value) {
        Real number = Real.Parse(value, CultureInfo.InvariantCulture);
        return Real.IsFinite(number) ? number : throw new InvalidDataException("Mesh coordinates must be finite.");
    }

    private static Point ParsePoint(RawSample sample) => new(ParseNumber(sample.X), ParseNumber(sample.Y), ParseNumber(sample.Z));

    private static Point Project(Point point) => point / (point.X + point.Y + point.Z);
}
