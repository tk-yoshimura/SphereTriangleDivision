using System.Globalization;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal readonly record struct FitError(Real Rms, Real RelativeRmsPercent);

internal static class PrecisionVerification {
    public static readonly Real MinimumDenominator = Real.One / 20;
    private static readonly Real boundSlack = Real.Parse("1e-11", CultureInfo.InvariantCulture);

    public static FitError Measure(SeriesModel model, SeriesSample[] samples) {
        Real loss = Real.Zero, signal = Real.Zero, weight = Real.Zero;
        foreach (SeriesSample sample in samples) {
            loss += sample.Weight * sample.ProjectDisplacement(model.Predict(sample) - sample.Target).SquareNorm;
            signal += sample.Weight * sample.ProjectDisplacement(sample.Target).SquareNorm;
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

    private static Real? LowerBound(RationalTerm term) {
        int degree = term.Shape.DenominatorDegree;
        if (degree == 0) {
            return Real.One;
        }

        Real magnitude = Real.Zero, du = Real.Zero, dv = Real.Zero;
        int index = 0;
        foreach (var (a, b) in SpatialBasis.Terms(degree).Skip(1)) {
            Real c = Real.Abs(term.Denominator[index++]);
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

        // |T'_a| <= a² on [-1,1], so the derivatives bound the drop from each box center.
        Stack<Box> pending = new();
        Real half = Real.One / 2;
        pending.Push(new Box(half, half, half, half));
        int visited = 0;
        Real certified = Real.PositiveInfinity;
        while (pending.TryPop(out Box box)) {
            Real center = term.EvaluateDenominator(SpatialBasis.Evaluate(box.U, box.V, degree));
            if (center <= MinimumDenominator + slack || ++visited > 25000) {
                return null;
            }
            Real u = du * box.HalfU, v = dv * box.HalfV;
            Real bound = center - u - v - slack;
            if (bound >= MinimumDenominator) {
                certified = Real.Min(certified, bound);
            }
            else {
                pending.Push(box.Half(u >= v, -1));
                pending.Push(box.Half(u >= v, 1));
            }
        }
        return certified;
    }

    private readonly record struct Box(Real U, Real V, Real HalfU, Real HalfV) {
        public Box Half(bool splitU, int sign) => splitU
            ? new Box(U + sign * HalfU / 2, V, HalfU / 2, HalfV)
            : new Box(U, V + sign * HalfV / 2, HalfU, HalfV / 2);
    }
}
