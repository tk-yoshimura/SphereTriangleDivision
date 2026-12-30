using GenerateApproxCoefR2;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;
using Interpolation = MultiPrecisionChebyshevInterpolation.LinearCombinationRationalChebyshevInterpolation<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR3;

internal sealed class Approximation(Configuration configuration, Interpolation interpolation) {
    public Configuration Configuration { get; } = configuration;
    public Interpolation Interpolation { get; } = interpolation;

    public static Real MapU(Real u, SpaceWarp warp) => warp switch {
        SpaceWarp.SquareRoot => Real.Sqrt(u),
        SpaceWarp.Stretch => 9 * u / (1 + 8 * u),
        _ => u,
    };

    public Real? DenominatorLowerBound() {
        if (Configuration.Denominator == 0) {
            return Real.One;
        }
        int[][] degrees = Interpolation.Degrees;
        var q = Interpolation.DenominatorParameters;
        var evaluator = Interpolation.CreateEvaluator();
        Real[] coordinates = new Real[2];
        return PrecisionVerification.DenominatorLowerBound(
            Enumerable.Range(1, q.Dim - 1).Select(index => (degrees[index][0], degrees[index][1], q[index])),
            (u, v) => {
                coordinates[0] = 2 * u - 1;
                coordinates[1] = 2 * v - 1;
                evaluator.SetPoint(coordinates);
                return evaluator.EvaluateDenominator();
            });
    }

    public Evaluator CreateEvaluator() => new(this);

    internal sealed class Evaluator(Approximation model) {
        private readonly Interpolation.Evaluator evaluator = model.Interpolation.CreateEvaluator();
        private readonly Real[] coordinates = new Real[2];
        private readonly int numeratorCount = model.Configuration.Order + 1;

        public SquareDisplacement PredictQuotient(SeriesSample point) {
            coordinates[0] = 2 * MapU(point.U, model.Configuration.Warp) - 1;
            coordinates[1] = 2 * point.V - 1;
            evaluator.SetPoint(coordinates);
            Real q = evaluator.EvaluateDenominator();
            Real deltaU = evaluator.EvaluateNumerator(0), deltaV = evaluator.EvaluateNumerator(numeratorCount);
            for (int k = 1; k < numeratorCount; k++) {
                deltaU += point.InversePowers[k] * evaluator.EvaluateNumerator(k);
                deltaV += point.InversePowers[k] * evaluator.EvaluateNumerator(k + numeratorCount);
            }
            return new SquareDisplacement(deltaU / q, deltaV / q);
        }
    }
}
