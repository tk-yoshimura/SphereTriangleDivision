using Point = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16>;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal enum ResolutionVariable { N, ReciprocalN, ReciprocalPower }

internal readonly record struct SquareBasis(int SpatialDegree, int ResolutionDegree, ResolutionVariable Variable) {
    public int[] BlockDegrees() {
        int[] degrees = new int[ResolutionDegree + 1];
        for (int r = 0; r < degrees.Length; r++) {
            degrees[r] = Variable == ResolutionVariable.N || r <= 4 ? SpatialDegree :
                         r <= 16 ? Math.Min(2, SpatialDegree) : 0;
        }
        return degrees;
    }
}

internal sealed class SquareInterpolation(
    SquareBasis basis, Real[] xCoefficients, Real[] yCoefficients) {

    public const int ResolutionCenter = 66;
    public const int ResolutionHalfWidth = 62;
    public const int ReciprocalResolutionScale = 8;
    public const int ReciprocalPowerScale = 4;
    public SquareBasis Basis { get; } = basis;
    public Real[] XCoefficients { get; } = xCoefficients;
    public Real[] YCoefficients { get; } = yCoefficients;

    internal readonly record struct Square(Real U, Real V) {
        public Real XFactor => U * (1 - U);
        public Real YFactor => U * V * (1 - V);
    }

    // The repository orders w.X <= w.Y <= w.Z. The question's i is w.Y and j is w.X.
    public static Square ToSquare(Point w) {
        Real u = 1 - (w.Z - w.Y);
        Real v = u == 0 ? Real.Zero : w.X == w.Y ? Real.One : 3*w.X / u;
        return new Square(u, v);
    }

    public static (Real X, Real Y) ToField(Square square, Point displacement) {
        Real x = displacement.Y - displacement.Z;
        return (x, 3*displacement.X - square.V*x);
    }

    public static Point FromField(Square square, Real fx, Real fy) {
        Real x = (square.V*fx + fy) / 3;
        // Enforce the two reflection axes exactly, including after rounding.
        if (square.V == 1) {
            return new Point(x, x, -2*x);
        }
        if (square.U == 1) {
            return new Point(x, -x/2, -x/2);
        }
        Real y = (fx - x) / 2;
        return new Point(x, y, -x - y);
    }

    public static int SpatialCount(int degree) => (degree + 1) * (degree + 2) / 2;

    public static int SpatialIndex(int a, int b) => (a + b) * (a + b + 1) / 2 + a;

    public static Real[] SpatialBasis(Square square, int degree) {
        Real[] u = Chebyshev(2*square.U - 1, degree);
        Real[] v = Chebyshev(2*square.V - 1, degree);
        Real[] basis = new Real[SpatialCount(degree)];
        int index = 0;
        for (int total = 0; total <= degree; total++) {
            for (int a = 0; a <= total; a++) {
                basis[index++] = u[a] * v[total - a];
            }
        }
        return basis;
    }

    public static Real[] ResolutionBasis(int n, int degree, ResolutionVariable variable) {
        if (variable == ResolutionVariable.ReciprocalPower) {
            Real h = (Real)ReciprocalPowerScale / n;
            Real[] powers = new Real[degree + 1];
            powers[0] = Real.One;
            for (int r = 1; r < powers.Length; r++) {
                powers[r] = h * powers[r - 1];
            }
            return powers;
        }

        Real z = variable == ResolutionVariable.ReciprocalN
            ? (Real)ReciprocalResolutionScale / n - 1
            : (Real)(n - ResolutionCenter) / ResolutionHalfWidth;
        return Chebyshev(z, degree);
    }

    private static Real[] Chebyshev(Real z, int degree) {
        Real[] values = new Real[degree + 1];
        values[0] = Real.One;
        if (degree > 0) {
            values[1] = z;
        }
        for (int i = 2; i <= degree; i++) {
            values[i] = 2*z*values[i - 1] - values[i - 2];
        }
        return values;
    }

    public Field AtResolution(int n) {
        Real[] resolution = ResolutionBasis(n, Basis.ResolutionDegree, Basis.Variable);
        int[] degrees = Basis.BlockDegrees();
        int count = SpatialCount(Basis.SpatialDegree);
        Real[] x = new Real[count], y = new Real[count];
        Array.Fill(x, Real.Zero);
        Array.Fill(y, Real.Zero);
        int offset = 0;
        for (int r = 0; r < degrees.Length; r++) {
            int width = SpatialCount(degrees[r]);
            for (int i = 0; i < width; i++) {
                x[i] += resolution[r] * XCoefficients[offset];
                y[i] += resolution[r] * YCoefficients[offset++];
            }
        }
        return new Field(Basis.SpatialDegree, x, y);
    }

    internal sealed class Field(int degree, Real[] x, Real[] y) {
        public Point Displacement(Square square) => Displacement(square, SpatialBasis(square, degree));

        public Point Displacement(Square square, Real[] spatial) {
            Real fx = Real.Zero, fy = Real.Zero;
            for (int i = 0; i < x.Length; i++) {
                fx += x[i] * spatial[i];
                fy += y[i] * spatial[i];
            }
            return FromField(square, square.XFactor*fx, square.YFactor*fy);
        }
    }
}
