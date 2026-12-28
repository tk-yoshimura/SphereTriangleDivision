using SphereTriangleDivisionMP;
using Point = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16>;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoef;

internal sealed class DisplacementFit {
    public const int Harmonics = 4;
    public const int InteriorTerms = 16;

    private readonly LeastSquares boundary = new(Harmonics);
    private readonly LeastSquares interior = new(InteriorTerms);

    public void AddMesh(DivisionResult saved) {
        int n = saved.N;
        SymmetricLattice lattice = new(n);
        Point[] initial = lattice.Initialize(null);
        Point[] final = lattice.Initialize(saved.Positions);
        if (!lattice.IsFeasible(lattice.Expand(final), 0, out _)) {
            throw new InvalidOperationException($"N={n}: infeasible reference mesh.");
        }

        for (int index = 0; index < initial.Length; index++) {
            SymmetricLattice.Representative rep = lattice.Representatives[index];
            if (rep.Dimension == 0) {
                continue;
            }

            (int i, int j) = rep.Key;
            int k = n - i - j;
            if (i == 0) {
                AddBoundary(n, j, initial[index], final[index]);
            }
            else {
                AddInterior(n, i, j, k, initial[index], final[index]);
            }
        }
    }

    public (Real[] Boundary, Real[] Interior) Solve() => (boundary.Solve(), interior.Solve());

    private void AddBoundary(int n, int j, Point p0, Point p1) {
        Real[] row = new Real[Harmonics];
        for (int m = 1; m <= Harmonics; m++) {
            row[m - 1] = Real.SinPi((Real)(2 * m * j) / n);
        }
        Real target = Real.Atan2(p1.Y, p1.Z) - Real.Atan2(p0.Y, p0.Z);
        // Each free representative accounts for two points on the x=0 arc.
        boundary.Add(row, target, (Real)2 / (n + 1));
    }

    private void AddInterior(int n, int i, int j, int k, Point p0, Point p1) {
        Real[] q = [(Real)i / n, (Real)j / n, (Real)k / n];
        Real x = q[0], y = q[1], z = q[2];
        Real s = 3 * (x * y + y * z + z * x), t = 27 * x * y * z;
        Real[] invariant = [1, s, s * s, t, t / s, s * t, t * t];
        Real[][] basis = new Real[3][];
        for (int axis = 0; axis < 3; axis++) {
            Real a = q[axis], sq = a * a, u = a * (1 - a) / s;
            basis[axis] = [.. invariant.Select(f => a * f), .. invariant.Select(f => sq * f), u, u * u];
        }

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
