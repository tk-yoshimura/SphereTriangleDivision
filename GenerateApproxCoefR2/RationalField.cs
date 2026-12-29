using Term = GenerateApproxCoefR2.SquareNormalEquations.Term;

namespace GenerateApproxCoefR2;

internal readonly record struct SpatialTerm(int A, int B) {
    public Term AtPowerZero() => new(A, B, 0);

    public static SpatialTerm[] ThroughDegree(int degree) {
        List<SpatialTerm> terms = [];
        for (int total = 1; total <= degree; total++) {
            for (int a = 0; a <= total; a++) {
                terms.Add(new SpatialTerm(a, total - a));
            }
        }
        return [.. terms];
    }
}

internal sealed record RationalField(Term[] XTerms, double[] X, Term[] YTerms, double[] Y,
                                     SpatialTerm[] DenominatorTerms, double[] Denominator) {
    public int CoefficientCount => X.Length + Y.Length + Denominator.Length;

    public (double[] X, double[] Y, double[] Denominator) AtResolution(int n, int degree) {
        double h = (double)SquareInterpolation.ReciprocalPowerScale / n;
        int count = SquareInterpolation.SpatialCount(degree);
        double[] denominator = new double[count];
        denominator[0] = 1;
        for (int i = 0; i < DenominatorTerms.Length; i++) {
            SpatialTerm term = DenominatorTerms[i];
            denominator[SquareInterpolation.SpatialIndex(term.A, term.B)] += Denominator[i];
        }
        return (Contract(XTerms, X, h, count), Contract(YTerms, Y, h, count), denominator);
    }

    private static double[] Contract(Term[] terms, double[] values, double h, int count) {
        double[] spatial = new double[count];
        for (int i = 0; i < terms.Length; i++) {
            Term t = terms[i];
            spatial[SquareInterpolation.SpatialIndex(t.A, t.B)] += values[i] * Math.Pow(h, t.R);
        }
        return spatial;
    }

    private static double[] Chebyshev(double x, int degree) {
        double[] values = new double[degree + 1];
        values[0] = 1;
        if (degree > 0) {
            values[1] = x;
        }
        for (int i = 2; i < values.Length; i++) {
            values[i] = 2*x*values[i - 1] - values[i - 2];
        }
        return values;
    }

    public double? DenominatorLowerBound(double minimum) {
        if (Denominator.Length == 0) {
            return 1;
        }
        double duBound = 0, dvBound = 0;
        double coefficientSum = 1;
        for (int i = 0; i < Denominator.Length; i++) {
            SpatialTerm t = DenominatorTerms[i];
            double magnitude = Math.Abs(Denominator[i]);
            duBound += 2*magnitude*t.A*t.A;
            dvBound += 2*magnitude*t.B*t.B;
            coefficientSum += magnitude;
        }
        if (!double.IsFinite(coefficientSum)) {
            return null;
        }

        // The derivative bound follows from |T'_k| <= k² on [-1,1].
        // Every accepted box supplies a lower bound throughout its area.
        double slack = 1e-11 * coefficientSum;
        double lowerBound = double.PositiveInfinity;
        int visited = 0;
        Stack<Box> pending = new();
        pending.Push(new Box(0.5, 0.5, 0.5, 0.5));
        int du = DenominatorTerms.Max(t => t.A), dv = DenominatorTerms.Max(t => t.B);
        while (pending.TryPop(out Box box)) {
            double value = DenominatorAt(box.U, box.V, du, dv);
            if (value <= minimum + slack || ++visited > 25000) {
                return null;
            }
            double u = duBound * box.HalfU, v = dvBound * box.HalfV;
            double bound = value - u - v - slack;
            if (bound >= minimum) {
                lowerBound = Math.Min(lowerBound, bound);
            }
            else {
                pending.Push(box.Half(u >= v, -1));
                pending.Push(box.Half(u >= v, 1));
            }
        }
        return lowerBound;
    }

    private double DenominatorAt(double u, double v, int du, int dv) {
        double[] a = Chebyshev(2*u - 1, du), b = Chebyshev(2*v - 1, dv);
        double sum = 1;
        for (int i = 0; i < Denominator.Length; i++) {
            SpatialTerm t = DenominatorTerms[i];
            sum += Denominator[i] * a[t.A] * b[t.B];
        }
        return sum;
    }

    private readonly record struct Box(double U, double V, double HalfU, double HalfV) {
        public Box Half(bool splitU, int sign) => splitU
            ? new Box(U + sign*HalfU/2, V, HalfU/2, HalfV)
            : new Box(U, V + sign*HalfV/2, HalfU, HalfV/2);
    }
}
