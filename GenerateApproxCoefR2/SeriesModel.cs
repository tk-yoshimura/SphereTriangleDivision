using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal readonly record struct RationalShape(int NumeratorDegree, int DenominatorDegree) {
    public int NumeratorTerms => SpatialBasis.Count(NumeratorDegree);
    public int DenominatorTerms => SpatialBasis.Count(DenominatorDegree) - 1;
    public int CoefficientCount => 2 * NumeratorTerms + DenominatorTerms;
    public int Degree => Math.Max(NumeratorDegree, DenominatorDegree);
}

internal sealed record RationalTerm(RationalShape Shape, Real[] NumeratorX, Real[] NumeratorY, Real[] Denominator) {
    public Real EvaluateDenominator(ReadOnlySpan<Real> basis) => 1 + Dot(Denominator, basis[1..]);

    public Displacement Evaluate(ReadOnlySpan<Real> basis, Real denominator) =>
        new(Dot(NumeratorX, basis) / denominator, Dot(NumeratorY, basis) / denominator);

    public Real EvaluateNumerator(ReadOnlySpan<Real> basis, bool yDirection) => Dot(yDirection ? NumeratorY : NumeratorX, basis);

    private static Real Dot(Real[] coefficients, ReadOnlySpan<Real> basis) {
        Real sum = Real.Zero;
        for (int i = 0; i < coefficients.Length; i++) {
            sum += coefficients[i] * basis[i];
        }
        return sum;
    }
}

internal sealed class SeriesModel(RationalTerm[] terms) {
    public RationalTerm[] Terms { get; } = terms;
    public int CoefficientCount { get; } = terms.Sum(term => term.Shape.CoefficientCount);
    private readonly int degree = terms.Max(term => term.Shape.Degree);

    public Displacement PredictDisplacement(SeriesSample sample) {
        Real[] basis = SpatialBasis.Evaluate(sample.U, sample.V, degree);
        Displacement prediction = new(Real.Zero, Real.Zero);
        for (int order = 0; order < Terms.Length; order++) {
            RationalTerm term = Terms[order];
            Displacement value = term.Evaluate(basis, term.EvaluateDenominator(basis));
            Real power = sample.InversePowers[order];
            prediction += new Displacement(power * value.X, power * value.Y);
        }
        return new Displacement(sample.XFactor * prediction.X, sample.YFactor * prediction.Y);
    }
}

internal static class SpatialBasis {
    public static int Count(int degree) => (degree + 1) * (degree + 2) / 2;

    public static IEnumerable<(int U, int V)> Terms(int degree) {
        for (int total = 0; total <= degree; total++) {
            for (int u = 0; u <= total; u++) {
                yield return (u, total - u);
            }
        }
    }

    public static Real[] Evaluate(Real u, Real v, int degree) =>
        Evaluate(EvaluateAxis(u, degree), EvaluateAxis(v, degree), degree);

    public static Real[] Evaluate(ReadOnlySpan<Real> u, ReadOnlySpan<Real> v, int degree) {
        Real[] values = new Real[Count(degree)];
        int index = 0;
        foreach (var (x, y) in Terms(degree)) {
            values[index++] = u[x] * v[y];
        }
        return values;
    }

    public static Real[] EvaluateAxis(Real coordinate, int degree) {
        Real x = 2 * coordinate - 1;
        Real[] values = new Real[degree + 1];
        values[0] = Real.One;
        if (degree > 0) {
            values[1] = x;
        }
        for (int i = 2; i <= degree; i++) {
            values[i] = 2 * x * values[i - 1] - values[i - 2];
        }
        return values;
    }
}
