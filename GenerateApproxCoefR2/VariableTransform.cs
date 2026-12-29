using System.Globalization;
using SphereTriangleDivisionMP;
using Point = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16>;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal readonly record struct Displacement(Real X, Real Y) {
    public static Displacement operator +(Displacement a, Displacement b) => new(a.X + b.X, a.Y + b.Y);
    public static Displacement operator -(Displacement a, Displacement b) => new(a.X - b.X, a.Y - b.Y);
    public Real SquareNorm => X*X + Y*Y;
}

internal readonly record struct SeriesSample(Real U, Real V, Real[] InversePowers,
    Real XFactor, Real XToYFactor, Real YFactor, Displacement Target, Real Weight, bool IsSelection) {
    public Displacement ProjectTerm(Displacement value, int order) {
        Real power = InversePowers[order];
        return new Displacement(power*XFactor*value.X, power*(XToYFactor*value.X + YFactor*value.Y));
    }
}

internal static class VariableTransform {
    private static readonly Real invSqrt2 = 1 / Real.Sqrt(2);
    private static readonly Real invSqrt6 = 1 / Real.Sqrt(6);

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
            Real scale = Real.Sqrt(weight);

            Point start = Project(initial[index]);
            Point delta = Project(reference[index]) - start;
            Real u = j == k ? Real.One : 1 + start.Y - start.Z;
            Real v = u == 0 ? Real.Zero : i == j ? Real.One : 3*start.X/u;
            Real xFactor = scale*u*(1 - u);
            Real yFactor = scale*u*v*(1 - v);
            Displacement target = new(scale*(delta.Y - delta.Z)*invSqrt2, scale*3*delta.X*invSqrt6);

            yield return new SeriesSample(u, v, inversePowers,
                xFactor*invSqrt2, v*xFactor*invSqrt6, yFactor*invSqrt6, target, weight,
                (i + 2L*j + n) % 5 == 0);
        }
    }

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
