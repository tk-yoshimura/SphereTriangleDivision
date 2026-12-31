using GenerateApproxCoefR2;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR3;

internal sealed record CandidateResult(Approximation Model, Metrics SelectionMetrics) {
    public Real SelectionRms => SelectionMetrics.Rms;
}

internal static class GridSearch {
    public static int MaximumOrder(RunOptions options) => Math.Min(options.MaxOrder, 2 * options.MaxNumeratorDegree + 1);

    public static int CandidateUpperBound(RunOptions options) {
        int numeratorChoices = options.MaxNumeratorDegree - options.MinNumeratorDegree + 1;
        int maximumOrder = MaximumOrder(options);
        for (int order = 1; order <= maximumOrder; order++) {
            numeratorChoices += options.MaxNumeratorDegree - order / 2 + 1;
        }
        return numeratorChoices;
    }

    public static IEnumerable<Configuration> Candidates(RunOptions options, int[] prefixDegrees) {
        foreach (int numerator in NumeratorDegrees(options, prefixDegrees)) {
            yield return new Configuration([.. prefixDegrees, numerator], options.Warp, options.Objective);
        }
    }

    private static IEnumerable<int> NumeratorDegrees(RunOptions options, int[] prefixDegrees) {
        int min = prefixDegrees.Length == 0 ? options.MinNumeratorDegree : 0;
        int max = prefixDegrees.Length switch {
            0 => options.MaxNumeratorDegree,
            1 => prefixDegrees[0],
            _ => Math.Min(prefixDegrees[0], prefixDegrees[^2]) - 1,
        };
        return Enumerable.Range(min, max - min + 1);
    }

    public static CandidateResult Run(RunOptions options, SeriesSample[] fitting, SeriesSample[] selection,
        long equations, RunLog log, Action<CandidateResult> saveStage, CancellationToken cancellationToken) {
        CandidateResult? best = null;
        int[] prefixDegrees = [];
        long attempted = 0, accepted = 0;
        int maximumOrder = MaximumOrder(options);
        for (int order = 0; order <= maximumOrder; order++) {
            cancellationToken.ThrowIfCancellationRequested();
            Configuration[] candidates = [.. Candidates(options, prefixDegrees)];
            if (candidates.Length == 0) {
                log.Write($"No numerator degree satisfies the bounds at inverse_n_order={order}. Ending the expansion.");
                break;
            }

            // The last candidate has the largest new spatial degree in this stage.
            Regression regression = new(fitting, candidates[^1], cancellationToken);
            int index = 0;
            log.Write($"Stage inverse_n_order={order}: fixed prefix degrees=({string.Join(",", prefixDegrees)}), {candidates.Length} candidates.");
            CandidateResult? stageBest = null;
            foreach (Configuration configuration in candidates) {
                cancellationToken.ThrowIfCancellationRequested();
                string id = $"[{++index}/{candidates.Length}]";
                attempted++;
                CandidateResult? result = Evaluate(regression, configuration, id);
                if (result is null) {
                    continue;
                }
                accepted++;
                bool isStageBest = IsBetter(result, stageBest);
                if (isStageBest) {
                    stageBest = result;
                }
                log.Write(FormattableString.Invariant(
                    $"{id} {Describe(configuration)}, RMS={result.SelectionRms:e19}{(isStageBest ? " *" : "")}"));
            }
            if (stageBest is null) {
                log.Write($"No verified candidate at inverse_n_order={order}. Ending the expansion.");
                break;
            }

            prefixDegrees = stageBest.Model.Configuration.Degrees;
            log.Write(FormattableString.Invariant(
                $"Stage best: {Describe(stageBest.Model.Configuration)}, RMS={stageBest.SelectionRms:e19}."));
            saveStage(stageBest);
            if (order >= options.MinOrder && IsBetter(stageBest, best)) {
                best = stageBest;
            }
        }

        log.Write($"Grid search complete: {accepted}/{attempted} attempted candidates passed verification.");
        return best ?? throw new InvalidOperationException("No grid candidate passed precision verification at a requested order.");

        CandidateResult? Evaluate(Regression regression, Configuration configuration, string id) {
            int parameters = configuration.CoefficientCount;
            string description = Describe(configuration);
            if (parameters > equations) {
                log.Write($"{id} {description}, skipped: {equations} equations for {parameters} parameters.");
                return null;
            }

            log.Write($"{id} Fitting {description}.");
            var (model, rejection) = regression.TryFit(configuration);
            if (model is null) {
                log.Write($"{id} {description}, rejected: {rejection}");
                return null;
            }
            Metrics metrics = Evaluation.Measure(model, selection, cancellationToken);
            if (!Real.IsFinite(metrics.Rms)) {
                log.Write($"{id} {description}, rejected: non-finite RMS.");
                return null;
            }

            return new CandidateResult(model, metrics);
        }
    }

    private static bool IsBetter(CandidateResult candidate, CandidateResult? best) =>
        best is null || candidate.SelectionRms < best.SelectionRms ||
        (candidate.SelectionRms == best.SelectionRms && candidate.Model.Configuration.CoefficientCount < best.Model.Configuration.CoefficientCount);

    public static string Describe(Configuration configuration) =>
        $"numerator_degree={configuration.Degrees[^1]}, numerator_degrees=({string.Join(",", configuration.Degrees)}), " +
        $"inverse_n_order={configuration.Order}, parameters={configuration.CoefficientCount}";
}
