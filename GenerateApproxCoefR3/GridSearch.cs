using GenerateApproxCoefR2;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR3;

internal sealed record CandidateResult(Approximation Model, Real DenominatorLowerBound, Real SelectionRms);

internal static class GridSearch {
    public static IEnumerable<Configuration> Candidates(RunOptions options) {
        for (int denominator = 0; denominator <= options.MaxDenominatorDegree; denominator++) {
            for (int numerator = options.MinNumeratorDegree; numerator <= options.MaxNumeratorDegree; numerator++) {
                for (int order = options.MinOrder; order <= options.MaxOrder; order++) {
                    yield return new Configuration(numerator, denominator, order, options.Warp, options.Objective);
                }
            }
        }
    }

    public static CandidateResult Run(Configuration[] grid, SeriesSample[] fitting, SeriesSample[] selection,
        long equations, RunLog log, CancellationToken cancellationToken) {
        CandidateResult? best = null;
        int accepted = 0;
        for (int i = 0; i < grid.Length; i++) {
            cancellationToken.ThrowIfCancellationRequested();
            Configuration configuration = grid[i];
            int parameters = configuration.CoefficientCount;
            string id = $"[{i + 1}/{grid.Length}]";
            string description = Describe(configuration);
            if (parameters > equations) {
                log.Write($"{id} {description}, skipped: {equations} equations for {parameters} parameters.");
                continue;
            }

            log.Write($"{id} Fitting {description}.");
            var (model, bound, rejection) = FitAndCertify(fitting, configuration, cancellationToken);
            if (model is null || bound is null) {
                log.Write($"{id} {description}, rejected: {rejection}");
                continue;
            }
            Real rms = Evaluation.Measure(model, selection, cancellationToken).Rms;
            if (!Real.IsFinite(rms)) {
                log.Write($"{id} {description}, rejected: non-finite RMS.");
                continue;
            }

            accepted++;
            bool isBest = best is null || rms < best.SelectionRms ||
                (rms == best.SelectionRms && parameters < best.Model.Configuration.CoefficientCount);
            if (isBest) {
                best = new CandidateResult(model, bound, rms);
            }
            log.Write(FormattableString.Invariant($"{id} {description}, RMS={rms:e19}{(isBest ? " *" : "")}"));
        }

        log.Write($"Grid search complete: {accepted}/{grid.Length} candidates passed verification.");
        return best ?? throw new InvalidOperationException("No grid candidate passed precision verification.");
    }

    public static (Approximation? Model, Real? Bound, string? Rejection) FitAndCertify(
        SeriesSample[] points, Configuration configuration, CancellationToken cancellationToken) {
        Approximation model;
        try {
            model = Regression.Fit(points, configuration, cancellationToken);
        }
        catch (ArgumentException ex) when (ex.ParamName is null) {
            // The QR solver reports rank deficiency with an ArgumentException without a parameter name.
            return (null, null, ex.Message);
        }
        catch (ArithmeticException ex) {
            return (null, null, ex.Message);
        }
        cancellationToken.ThrowIfCancellationRequested();
        Real? bound = model.DenominatorLowerBound();
        return bound is null ? (null, null, "denominator lower bound was not certified.") : (model, bound, null);
    }

    public static string Describe(Configuration configuration) =>
        $"numerator_degree={configuration.NumeratorDegree}, numerator_degrees=({string.Join(",", configuration.Degrees)}), " +
        $"denominator_degree={configuration.Denominator}, inverse_n_order={configuration.Order}, parameters={configuration.CoefficientCount}";
}
