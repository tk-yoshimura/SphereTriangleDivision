using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal sealed record CandidateScore(RationalShape Shape, int Order, int CoefficientCount, FitError SelectionError);

internal static class SeriesSearch {
    public static void Run(SearchOptions options) {
        SeriesSample[] all = [.. SampleLoader.Load(options).SelectMany(mesh => VariableTransform.Transform(mesh, options.MaxOrder))];
        SeriesSample[] training = [.. all.Where(sample => !sample.IsSelection)];
        SeriesSample[] selection = [.. all.Where(sample => sample.IsSelection)];
        SearchRecord record = new(options, training.Length, selection.Length);
        string samplesPath = record.SaveSamples(all);
        Console.WriteLine($"N={options.MinN}..{options.MaxN}, {all.Length} representatives. Saved transformed samples in {samplesPath}");
        if (options.DumpOnly) {
            return;
        }

        RegressionPoints trainingPoints = VariableTransform.ForRegression(training);
        if (trainingPoints.DeltaU.Length == 0 || trainingPoints.DeltaV.Length == 0 || selection.Length == 0) {
            throw new InvalidOperationException("The N range must provide training points for both directions and selection samples.");
        }
        RegressionPoints allPoints = VariableTransform.ForRegression(all);

        Console.WriteLine($"Training observations: delta_u={trainingPoints.DeltaU.Length}, delta_v={trainingPoints.DeltaV.Length}.");

        int numeratorChoices = options.MaxNumeratorDegree - options.MinNumeratorDegree + 1;
        int denominatorChoices = options.MaxDenominatorDegree + 1;
        int orderChoices = options.MaxOrder - options.MinOrder + 1;
        long candidateCount = (long)numeratorChoices * denominatorChoices * orderChoices;
        Console.WriteLine($"Grid search: {numeratorChoices} x {denominatorChoices} x {orderChoices} = {candidateCount} candidates.");

        List<CandidateScore> scores = [];
        SeriesModel? best = null, bestPrevious = null;
        CandidateScore? bestScore = null;
        int maxDegree = Math.Max(options.MaxNumeratorDegree, options.MaxDenominatorDegree);
        SeriesRegression firstTerm = new(null, maxDegree, trainingPoints);

        for (int denominator = 0; denominator <= options.MaxDenominatorDegree; denominator++) {
            for (int numerator = options.MinNumeratorDegree; numerator <= options.MaxNumeratorDegree; numerator++) {
                RationalShape shape = new(numerator, denominator);
                SeriesModel? previous = null;
                for (int order = 0; order <= options.MaxOrder; order++) {
                    SeriesModel? prefix = previous;
                    SeriesModel? model = prefix is null ? firstTerm.Fit(shape) : SeriesRegression.Fit(prefix, shape, trainingPoints);
                    if (model is null || PrecisionVerification.DenominatorBounds(model) is null) {
                        if (order < options.MaxOrder) {
                            previous = SeedWithUnitDenominator(prefix, shape, trainingPoints);
                        }
                        continue;
                    }
                    previous = model;
                    if (order < options.MinOrder) {
                        continue;
                    }

                    FitError error = PrecisionVerification.Measure(model, selection);
                    if (!Real.IsFinite(error.Rms)) {
                        continue;
                    }
                    CandidateScore score = new(shape, order, model.CoefficientCount, error);
                    scores.Add(score);
                    bool isBest = bestScore is null || Rank(score).CompareTo(Rank(bestScore)) < 0;
                    if (isBest) {
                        best = model;
                        bestPrevious = prefix;
                        bestScore = score;
                    }
                    SearchRecord.PrintCandidate(score, isBest);
                }
            }
        }

        if (best is null || bestScore is null) {
            throw new InvalidOperationException("No grid candidate passed precision verification.");
        }

        SeriesModel? full = SeriesRegression.Fit(bestPrevious, bestScore.Shape, allPoints);
        Real[]? bounds = full is null ? null : PrecisionVerification.DenominatorBounds(full);
        bool fixedDenominators = bounds is null;
        if (fixedDenominators) {
            full = SeriesRegression.RefitNumerators(best, allPoints);
            bounds = full is null ? null : PrecisionVerification.DenominatorBounds(full);
        }
        if (full is null || bounds is null) {
            throw new InvalidOperationException("The all-sample refit of the best grid candidate failed.");
        }

        FitError fullError = PrecisionVerification.Measure(full, all);
        if (!Real.IsFinite(fullError.Rms)) {
            throw new InvalidOperationException("The all-sample refit produced a non-finite error.");
        }

        scores.Sort((a, b) => Rank(a).CompareTo(Rank(b)));
        string path = record.Save(full, bounds, bestScore, scores, fullError, fixedDenominators);
        Console.WriteLine($"Saved {full.CoefficientCount} parameters in {path}");
    }

    private static SeriesModel SeedWithUnitDenominator(SeriesModel? previous, RationalShape shape, RegressionPoints training) {
        // A rejected prefix can still initialize the next grid point with the new denominator set to one.
        RationalTerm added = new(shape,
            [.. Enumerable.Repeat(Real.Zero, shape.NumeratorTerms)],
            [.. Enumerable.Repeat(Real.Zero, shape.NumeratorTerms)],
            [.. Enumerable.Repeat(Real.Zero, shape.DenominatorTerms)]);
        SeriesModel seed = new(previous is null ? [added] : [.. previous.Terms, added]);
        return SeriesRegression.RefitNumerators(seed, training) ?? seed;
    }

    private static (Real Rms, int Coefficients, int NumeratorDegree, int DenominatorDegree, int Order) Rank(CandidateScore score) =>
        (score.SelectionError.Rms, score.CoefficientCount, score.Shape.NumeratorDegree, score.Shape.DenominatorDegree, score.Order);
}
