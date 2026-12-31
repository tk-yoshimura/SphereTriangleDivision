using GenerateApproxCoefR2;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;
using Interpolation = MultiPrecisionChebyshevInterpolation.LinearCombinationRationalChebyshevInterpolation<MultiPrecision.Pow2.N16>;
using Observation = MultiPrecisionChebyshevInterpolation.LinearCombinationChebyshevObservation<MultiPrecision.Pow2.N16>;
using SumTable = MultiPrecisionChebyshevInterpolation.LinearCombinationChebyshevSumTable<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR3;

internal sealed class Regression(SeriesSample[] points, Configuration degreeBounds, CancellationToken cancellationToken,
    bool includeBelowMinimumU = false, Action<long>? reportProgress = null) {
    private static readonly Real invSqrt2 = 1 / Real.Sqrt(2);
    private static readonly Real invSqrt6 = 1 / Real.Sqrt(6);

    private readonly Lazy<SumTable> sumTable = new(() => new SumTable(
        Observations(points, degreeBounds, includeBelowMinimumU, cancellationToken), dimensions: 2,
        [.. degreeBounds.Degrees, .. degreeBounds.Degrees], denominatorMaxDegree: 0, reportProgress: reportProgress));

    public static long CountEquations(IEnumerable<SeriesSample> points, FitObjective objective, bool includeBelowMinimumU = false) {
        long equations = 0;
        foreach (SeriesSample point in points) {
            var (first, second) = ActiveEquations(point, objective, includeBelowMinimumU);
            equations += (first ? 1 : 0) + (second ? 1 : 0);
        }
        return equations;
    }

    public (Approximation? Model, string? Rejection) TryFit(Configuration configuration) {
        cancellationToken.ThrowIfCancellationRequested();
        int[] degrees = configuration.Degrees;
        Interpolation fit;
        try {
            fit = Interpolation.Fit(sumTable.Value, [.. degrees, .. degrees], denominatorMaxDegree: 0);
        }
        catch (ArgumentException ex) when (ex.ParamName is null) {
            // The QR solver reports rank deficiency with an ArgumentException without a parameter name.
            return (null, ex.Message);
        }
        catch (ArithmeticException ex) {
            return (null, ex.Message);
        }
        cancellationToken.ThrowIfCancellationRequested();
        return (new Approximation(configuration, fit), null);
    }

    private static IEnumerable<Observation> Observations(IEnumerable<SeriesSample> points, Configuration configuration,
        bool includeBelowMinimumU, CancellationToken cancellationToken) {
        int terms = configuration.Order + 1;
        foreach (SeriesSample point in points) {
            cancellationToken.ThrowIfCancellationRequested();
            var (first, second) = ActiveEquations(point, configuration.Objective, includeBelowMinimumU);
            if (!first && !second) {
                continue;
            }

            Real[] coordinates = [2 * Approximation.MapU(point.U, configuration.Warp) - 1, 2 * point.V - 1];
            Real zero = Real.Zero;
            if (configuration.Objective == FitObjective.Quotient) {
                if (first) {
                    yield return new Observation(coordinates, Multipliers(point.InversePowers, terms, Real.One, zero),
                        point.NormalizedDeltaU!, point.Weight);
                }
                if (second) {
                    yield return new Observation(coordinates, Multipliers(point.InversePowers, terms, zero, Real.One),
                        point.NormalizedDeltaV!, point.Weight);
                }
            }
            else {
                // Apply the same boundary factors and projection to the linear combination as to the reference displacement.
                if (first) {
                    Real scaleU = point.DeltaUFactor * invSqrt2;
                    yield return new Observation(coordinates, Multipliers(point.InversePowers, terms, scaleU, zero),
                        point.Target.DeltaU * invSqrt2, point.Weight);
                }
                if (second) {
                    Real scaleU = point.V * point.DeltaUFactor * invSqrt6, scaleV = point.DeltaVFactor * invSqrt6;
                    yield return new Observation(coordinates, Multipliers(point.InversePowers, terms, scaleU, scaleV),
                        (point.Target.DeltaV + point.V * point.Target.DeltaU) * invSqrt6, point.Weight);
                }
            }
        }
    }

    private static Real[] Multipliers(Real[] inversePowers, int count, Real scaleU, Real scaleV) {
        Real[] multipliers = new Real[2 * count];
        multipliers[0] = scaleU;
        multipliers[count] = scaleV;
        for (int k = 1; k < count; k++) {
            multipliers[k] = inversePowers[k] * scaleU;
            multipliers[count + k] = inversePowers[k] * scaleV;
        }
        return multipliers;
    }

    private static (bool First, bool Second) ActiveEquations(SeriesSample point, FitObjective objective, bool includeBelowMinimumU) {
        if (!includeBelowMinimumU && !VariableTransform.IsRegressionSample(point)) {
            return (false, false);
        }
        return (point.DeltaUFactor != 0, point.DeltaVFactor != 0 ||
            (objective == FitObjective.Displacement && point.V != 0 && point.DeltaUFactor != 0));
    }
}
