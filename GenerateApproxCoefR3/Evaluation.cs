using GenerateApproxCoefR2;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR3;

internal sealed record Metrics(Real Rms, Real RelativeRmsPercent, Real? QuotientDeltaURms, Real? QuotientDeltaVRms);

internal static class Evaluation {
    public static Metrics Measure(Approximation model, SeriesSample[] points, CancellationToken cancellationToken,
        bool includeBelowMinimumU = false) {
        Approximation.Evaluator evaluator = model.CreateEvaluator();
        Real loss = Real.Zero, signal = Real.Zero, weight = Real.Zero;
        Real lossU = Real.Zero, lossV = Real.Zero, weightU = Real.Zero, weightV = Real.Zero;
        foreach (SeriesSample point in points) {
            cancellationToken.ThrowIfCancellationRequested();
            SquareDisplacement normalized = evaluator.PredictQuotient(point);
            SquareDisplacement prediction = new(point.DeltaUFactor * normalized.DeltaU, point.DeltaVFactor * normalized.DeltaV);
            loss += point.Weight * point.ProjectedSquareNorm(prediction - point.Target);
            signal += point.Weight * point.ProjectedSquareNorm(point.Target);
            weight += point.Weight;
            if (!includeBelowMinimumU && !VariableTransform.IsRegressionSample(point)) {
                continue;
            }
            if (point.NormalizedDeltaU is { } deltaU) {
                lossU += point.Weight * Real.Square(normalized.DeltaU - deltaU);
                weightU += point.Weight;
            }
            if (point.NormalizedDeltaV is { } deltaV) {
                lossV += point.Weight * Real.Square(normalized.DeltaV - deltaV);
                weightV += point.Weight;
            }
        }
        Real relative = signal > 0 ? 100 * Real.Sqrt(loss / signal) : loss == 0 ? Real.Zero : Real.PositiveInfinity;
        return new Metrics(Real.Sqrt(loss / weight), relative,
            weightU == 0 ? null : Real.Sqrt(lossU / weightU), weightV == 0 ? null : Real.Sqrt(lossV / weightV));
    }

    public static Real ReferenceRms(SeriesSample[] reference, SeriesSample[] other) {
        var byIndex = reference.ToDictionary(point => (point.I, point.J));
        Real loss = Real.Zero, weight = Real.Zero;
        foreach (SeriesSample point in other) {
            SeriesSample matching = byIndex[(point.I, point.J)];
            loss += point.Weight * point.ProjectedSquareNorm(point.Target - matching.Target);
            weight += point.Weight;
        }
        return Real.Sqrt(loss / weight);
    }
}
