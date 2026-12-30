using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal sealed record CandidateScore(RationalShape Shape, int CoefficientCount, FitError SelectionError);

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
        if (trainingPoints.X.Length == 0 || trainingPoints.Y.Length == 0 || selection.Length == 0) {
            throw new InvalidOperationException("The N range must provide training points for both directions and selection samples.");
        }
        RegressionPoints allPoints = VariableTransform.ForRegression(all);

        Console.WriteLine($"Training observations: X={trainingPoints.X.Length}, Y={trainingPoints.Y.Length}.");

        SeriesModel? previous = null;
        int candidateCount = (options.MaxNumeratorDegree + 1) * (options.MaxDenominatorDegree + 1);
        int maxDegree = Math.Max(options.MaxNumeratorDegree, options.MaxDenominatorDegree);
        for (int order = 0; order <= options.MaxOrder; order++) {
            Console.WriteLine($"Order {order}: testing {candidateCount} shapes.");
            List<CandidateScore> scores = [];
            SeriesModel? best = null;
            CandidateScore? bestScore = null;
            SeriesRegression regression = new(previous, maxDegree, trainingPoints);

            for (int numerator = 0; numerator <= options.MaxNumeratorDegree; numerator++) {
                for (int denominator = 0; denominator <= options.MaxDenominatorDegree; denominator++) {
                    RationalShape shape = new(numerator, denominator);
                    SeriesModel? model = regression.Fit(shape);
                    if (model is null || PrecisionVerification.DenominatorBounds(model) is null) {
                        continue;
                    }

                    FitError error = PrecisionVerification.Measure(model, selection);
                    if (!Real.IsFinite(error.RelativeRmsPercent)) {
                        continue;
                    }
                    CandidateScore score = new(shape, model.CoefficientCount, error);
                    scores.Add(score);
                    if (bestScore is null || Compare(score, bestScore) < 0) {
                        best = model;
                        bestScore = score;
                    }
                }
            }

            if (best is null || bestScore is null) {
                throw new InvalidOperationException($"No candidate passed precision verification at order {order}.");
            }

            SeriesModel? full = SeriesRegression.Fit(previous, bestScore.Shape, allPoints);
            Real[]? bounds = full is null ? null : PrecisionVerification.DenominatorBounds(full);
            bool fixedDenominators = bounds is null;
            if (fixedDenominators) {
                full = SeriesRegression.RefitNumerators(best, allPoints);
                bounds = full is null ? null : PrecisionVerification.DenominatorBounds(full);
            }
            if (full is null || bounds is null) {
                throw new InvalidOperationException($"The all-sample refit failed at order {order}.");
            }

            FitError fullError = PrecisionVerification.Measure(full, all);
            if (!Real.IsFinite(fullError.RelativeRmsPercent) || !Real.IsFinite(fullError.Rms)) {
                throw new InvalidOperationException($"The all-sample refit produced a non-finite error at order {order}.");
            }

            scores.Sort(Compare);
            string path = record.Save(order, full, bounds, bestScore, scores, fullError, fixedDenominators);
            Console.WriteLine(FormattableString.Invariant(
                $"Order {order}: saved {full.CoefficientCount} coefficients, selection relative RMS {bestScore.SelectionError.RelativeRmsPercent:e7}% in {path}."));

            // Keep selection samples out of the model used for the next round of candidate fitting.
            previous = best;
        }
    }

    private static int Compare(CandidateScore a, CandidateScore b) {
        int error = a.SelectionError.RelativeRmsPercent.CompareTo(b.SelectionError.RelativeRmsPercent);
        if (error != 0) {
            return error;
        }
        int count = a.CoefficientCount.CompareTo(b.CoefficientCount);
        if (count != 0) {
            return count;
        }
        int numerator = a.Shape.NumeratorDegree.CompareTo(b.Shape.NumeratorDegree);
        return numerator != 0 ? numerator : a.Shape.DenominatorDegree.CompareTo(b.Shape.DenominatorDegree);
    }
}
