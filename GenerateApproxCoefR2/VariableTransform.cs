using SphereTriangleDivisionMP;
using System.Globalization;
using Point = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16>;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal readonly record struct SquareDisplacement(Real DeltaU, Real DeltaV) {
    public static SquareDisplacement operator +(SquareDisplacement a, SquareDisplacement b) =>
        new(a.DeltaU + b.DeltaU, a.DeltaV + b.DeltaV);
    public static SquareDisplacement operator -(SquareDisplacement a, SquareDisplacement b) =>
        new(a.DeltaU - b.DeltaU, a.DeltaV - b.DeltaV);
}

internal readonly record struct SeriesSample(int N, int I, int J, Real U, Real V, Real[] InversePowers,
    Real DeltaUFactor, Real DeltaVFactor, SquareDisplacement Target, Real Weight, bool IsSelection) {
    private static readonly Real invSqrt2 = 1 / Real.Sqrt(2);
    private static readonly Real invSqrt6 = 1 / Real.Sqrt(6);

    public Real? NormalizedDeltaU => DeltaUFactor == 0 ? null : Target.DeltaU / DeltaUFactor;
    public Real? NormalizedDeltaV => DeltaVFactor == 0 ? null : Target.DeltaV / DeltaVFactor;

    public Real ProjectedSquareNorm(SquareDisplacement value) {
        Real x = value.DeltaU * invSqrt2, y = (value.DeltaV + V * value.DeltaU) * invSqrt6;
        return x * x + y * y;
    }
}

internal readonly record struct PositionedSample(SeriesSample Sample, Point ProjectedInitial, Point Reference);

internal readonly record struct RegressionPoint(Real U, Real V, Real[] InversePowers, Real Target, Real Weight);

internal sealed record RegressionPoints(RegressionPoint[] DeltaU, RegressionPoint[] DeltaV);

internal static class VariableTransform {
    private const int MinimumRegressionUDenominator = 40;
    public static readonly Real MinimumRegressionU = Real.One / MinimumRegressionUDenominator;

    public static IEnumerable<SeriesSample> Transform(RawMesh raw, int maxOrder) =>
        TransformWithPositions(raw, maxOrder).Select(point => point.Sample);

    public static IEnumerable<PositionedSample> TransformWithPositions(RawMesh raw, int maxOrder) {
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

        Real[] inversePowers = CreateInversePowers(n, maxOrder);

        for (int index = 0; index < initial.Length; index++) {
            var (i, j) = lattice.Representatives[index].Key;
            int k = n - i - j;
            int multiplicity = i == k ? 1 : i == j || j == k ? 3 : 6;
            Real weight = (Real)multiplicity / lattice.Keys.Length;

            Point projectedInitial = Project(initial[index]);
            Point delta = Project(reference[index]) - projectedInitial;
            Real u = (Real)UIndex(i, j) / n;
            Real v = j == 0 ? Real.Zero : (Real)i / j;
            Real deltaUFactor = u * (1 - u);
            Real deltaVFactor = u * v * (1 - v);
            Real deltaU = delta.Y - delta.Z;
            Real deltaV = 3 * delta.X - v * deltaU;

            SeriesSample sample = new(n, i, j, u, v, inversePowers, deltaUFactor, deltaVFactor, new SquareDisplacement(deltaU, deltaV), weight,
                (i + 2L * j + n) % 5 == 0);
            yield return new PositionedSample(sample, projectedInitial, reference[index]);
        }
    }

    public static Real[] CreateInversePowers(int n, int maxOrder) {
        Real[] inversePowers = new Real[maxOrder + 1];
        inversePowers[0] = Real.One;
        for (int order = 1; order < inversePowers.Length; order++) {
            inversePowers[order] = inversePowers[order - 1] / n;
        }
        return inversePowers;
    }

    public static RegressionPoints ForRegression(SeriesSample[] samples) {
        List<RegressionPoint> deltaU = [], deltaV = [];
        foreach (SeriesSample sample in samples) {
            if (!IsRegressionSample(sample)) {
                continue;
            }
            if (sample.NormalizedDeltaU is { } targetU) {
                deltaU.Add(new RegressionPoint(sample.U, sample.V, sample.InversePowers, targetU, sample.Weight));
            }
            if (sample.NormalizedDeltaV is { } targetV) {
                deltaV.Add(new RegressionPoint(sample.U, sample.V, sample.InversePowers, targetV, sample.Weight));
            }
        }
        return new RegressionPoints([.. deltaU], [.. deltaV]);
    }

    // Compare the index ratio exactly so u = 1/40 is included.
    public static bool IsRegressionSample(SeriesSample sample) =>
        MinimumRegressionUDenominator * UIndex(sample.I, sample.J) >= sample.N;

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
