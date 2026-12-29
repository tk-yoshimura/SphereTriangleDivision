using SphereTriangleDivisionMP;
using Point = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16>;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal sealed class DisplacementFit {
    public const int ResolutionScale = 16;
    public const int InteriorCornerTerms = 4;
    public static readonly int[] BoundaryCounts = [9, 0, 10, 8, 6];
    public static readonly int[] InteriorResolutionCounts = [6, 6, 6, 4];
    public static readonly string[] InteriorInvariants =
        ["1", "s", "s2", "t", "t/s", "st", "t2", "s3", "s2t", "st2", "t3", "s4", "s3t", "t2/s", "(t/s)2", "st3"];
    public static readonly string[] InteriorResolutionTerms = ["q", "q2", "qs", "q2s", "u", "u2"];
    private static readonly int InteriorTerms = 2 * InteriorInvariants.Length + InteriorCornerTerms + InteriorResolutionCounts.Sum();

    private readonly LeastSquares boundary = new(BoundaryCounts.Sum());
    private readonly LeastSquares interior = new(InteriorTerms);

    public void AddMesh(DivisionResult saved) {
        int n = saved.N;
        SymmetricLattice lattice = new(n);
        Point[] initial = lattice.Initialize(null);
        Point[] final = lattice.Initialize(saved.Positions);
        if (!lattice.IsFeasible(lattice.Expand(final), 0, out _)) {
            throw new InvalidOperationException($"N={n}: infeasible reference mesh.");
        }

        Real[] powers = ResolutionPowers(n);
        for (int index = 0; index < initial.Length; index++) {
            SymmetricLattice.Representative rep = lattice.Representatives[index];
            if (rep.Dimension == 0) {
                continue;
            }

            (int i, int j) = rep.Key;
            int k = n - i - j;
            if (i == 0) {
                AddBoundary(n, j, initial[index], final[index], powers);
            }
            else {
                AddInterior(n, i, j, k, initial[index], final[index], powers);
            }
        }
    }

    public (Real[] Boundary, Real[] Interior) Solve() => (boundary.Solve(), interior.Solve());

    public void Merge(DisplacementFit other) {
        boundary.Merge(other.boundary);
        interior.Merge(other.interior);
    }

    public static Real[] ResolutionPowers(int n) {
        Real h = (Real)ResolutionScale / n;
        return [1, h, h*h, h*h*h, h*h*h*h];
    }

    public static Real[] BoundaryRow(Real x, Real[] powers) {
        Real mirror = 1 - 2*x;
        Real y = 2*mirror*mirror - 1, sine = Real.SinPi(2*x);
        Real[] envelope = new Real[BoundaryCounts.Max()];
        envelope[0] = sine;
        envelope[1] = sine * y;
        for (int k = 2; k < envelope.Length; k++) {
            envelope[k] = 2*y*envelope[k - 1] - envelope[k - 2];
        }
        return [.. BoundaryCounts.SelectMany((count, r) => envelope.Take(count).Select(f => powers[r]*f))];
    }

    private void AddBoundary(int n, int j, Point p0, Point p1, Real[] powers) {
        Real target = Real.Atan2(p1.Y, p1.Z) - Real.Atan2(p0.Y, p0.Z);
        // Each free representative accounts for two points on the x=0 arc.
        boundary.Add(BoundaryRow((Real)j / n, powers), target, (Real)2 / (n + 1));
    }

    public static Real[][] InteriorBasis(int n, int i, int j, int k, Real[] powers) {
        Real[] q = [(Real)i / n, (Real)j / n, (Real)k / n];
        Real x = q[0], y = q[1], z = q[2];
        Real s = 3 * (x * y + y * z + z * x), t = 27 * x * y * z;
        Real s2 = s*s, t2 = t*t, ts = t/s;
        Real[] invariant = [
            1, s, s2, t, ts, s*t, t2, s2*s, s2*t, s*t2, t2*t, s2*s2, s2*s*t,
            t2/s, ts*ts, s*t2*t
        ];
        Real[][] basis = new Real[3][];
        for (int axis = 0; axis < 3; axis++) {
            Real a = q[axis], sq = a * a, u = a * (1 - a) / s;
            Real u2 = u*u;
            Real[] correction = [a, sq, a*s, sq*s, u, u2];
            basis[axis] = [
                .. invariant.Select(f => a*f), .. invariant.Select(f => sq*f), u, u2, u2*u, u2*u2,
                .. InteriorResolutionCounts.SelectMany((count, r) => correction.Take(count).Select(f => powers[r + 1]*f))
            ];
        }

        return basis;
    }

    private void AddInterior(int n, int i, int j, int k, Point p0, Point p1, Real[] powers) {
        Real[][] basis = InteriorBasis(n, i, j, k, powers);
        Real[] w0 = PlaneWeights(p0), w1 = PlaneWeights(p1);
        Real[] logRatio = [.. Enumerable.Range(0, 3).Select(a => Real.Log(w1[a] / w0[a]))];
        Real meanLog = WeightedSum(w0, logRatio[0], logRatio[1], logRatio[2]);
        Real[] meanBasis = new Real[InteriorTerms];
        for (int f = 0; f < InteriorTerms; f++) {
            meanBasis[f] = WeightedSum(w0, basis[0][f], basis[1][f], basis[2][f]);
        }

        // A two-equal orbit has three vertices. The fixed center contributes zero error.
        Real weight = (Real)(i == j || j == k ? 6 : 12) / ((n - 1) * (n - 2));
        for (int axis = 0; axis < 3; axis++) {
            Real[] row = basis[axis];
            for (int f = 0; f < InteriorTerms; f++) {
                row[f] = w0[axis] * (row[f] - meanBasis[f]);
            }
            interior.Add(row, w0[axis] * (logRatio[axis] - meanLog), weight);
        }
    }

    private static Real[] PlaneWeights(Point p) {
        Real sum = p.X + p.Y + p.Z;
        return [p.X / sum, p.Y / sum, p.Z / sum];
    }

    private static Real WeightedSum(Real[] w, Real x, Real y, Real z) =>
        w[0] * x + w[1] * y + w[2] * z;
}
