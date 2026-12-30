using System.Globalization;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal readonly record struct FitError(Real Rms, Real RelativeRmsPercent);

internal static class PrecisionVerification {
    public static readonly Real MinimumDenominator = 0.125;
    private static readonly Real boundSlack = Real.Parse("1e-11", CultureInfo.InvariantCulture);

    public static FitError Measure(SeriesModel model, SeriesSample[] samples) {
        Real loss = Real.Zero, signal = Real.Zero, weight = Real.Zero;
        foreach (SeriesSample sample in samples) {
            SquareDisplacement residual = model.PredictDisplacement(sample) - sample.Target;
            loss += sample.Weight * sample.ProjectedSquareNorm(residual);
            signal += sample.Weight * sample.ProjectedSquareNorm(sample.Target);
            weight += sample.Weight;
        }
        Real relative = signal > 0 ? 100 * Real.Sqrt(loss / signal) : loss == 0 ? Real.Zero : Real.PositiveInfinity;
        return new FitError(Real.Sqrt(loss / weight), relative);
    }

    public static Real[]? DenominatorBounds(SeriesModel model) {
        Real[] bounds = new Real[model.Terms.Length];
        for (int order = 0; order < bounds.Length; order++) {
            Real? bound = LowerBound(model.Terms[order]);
            if (bound is null) {
                return null;
            }
            bounds[order] = bound;
        }
        return bounds;
    }

    private static Real? LowerBound(RationalTerm term) => term.Shape.DenominatorDegree == 0 ? Real.One : DenominatorLowerBound(
        SpatialBasis.Terms(term.Shape.DenominatorDegree).Skip(1)
            .Select((degrees, index) => (degrees.U, degrees.V, term.Denominator[index])),
        (u, v) => term.EvaluateDenominator(SpatialBasis.Evaluate(u, v, term.Shape.DenominatorDegree)));

    public static Real? DenominatorLowerBound(IEnumerable<(int U, int V, Real Coefficient)> nonconstantTerms,
        Func<Real, Real, Real> evaluate) {
        Real magnitude = Real.Zero, du = Real.Zero, dv = Real.Zero;
        // On [0,1], the shifted Chebyshev derivative satisfies |d T_a(2u-1)/du| <= 2a².
        foreach (var (a, b, coefficient) in nonconstantTerms) {
            Real c = Real.Abs(coefficient);
            magnitude += c;
            du += 2 * c * a * a;
            dv += 2 * c * b * b;
        }
        if (!Real.IsFinite(magnitude)) {
            return null;
        }

        Real slack = boundSlack * (1 + magnitude);
        Real initialBound = 1 - magnitude - slack;
        if (initialBound >= MinimumDenominator) {
            return initialBound;
        }

        Stack<Box> pending = new();
        pending.Push(new Box(MinU: Real.Zero, MaxU: Real.One, MinV: Real.Zero, MaxV: Real.One));
        int visited = 0;
        Real certified = Real.PositiveInfinity;
        while (pending.TryPop(out Box box)) {
            Real halfU = (box.MaxU - box.MinU) / 2, halfV = (box.MaxV - box.MinV) / 2;
            Real midU = box.MinU + halfU, midV = box.MinV + halfV;
            Real center = evaluate(midU, midV);
            if (center <= MinimumDenominator + slack || ++visited > 25000) {
                return null;
            }
            Real dropU = du * halfU, dropV = dv * halfV;
            Real bound = center - dropU - dropV - slack;
            if (bound >= MinimumDenominator) {
                certified = Real.Min(certified, bound);
            }
            else if (dropU >= dropV) {
                pending.Push(box with { MaxU = midU });
                pending.Push(box with { MinU = midU });
            }
            else {
                pending.Push(box with { MaxV = midV });
                pending.Push(box with { MinV = midV });
            }
        }
        return certified;
    }

    private readonly record struct Box(Real MinU, Real MaxU, Real MinV, Real MaxV);
}
