using System.Text.Json;

namespace GenerateApproxCoefR2;

internal static class SeriesSearch {
    private sealed record ScoredFit(SeriesModel Model, FitError Selection);
    private sealed record ExportCoefficient(int UDegree, int VDegree, double Value);

    public static void Run(SearchOptions options) {
        SeriesData data = SeriesData.Load(options);
        string output = Path.GetFullPath(Path.Combine(options.OutputDirectory,
            $"run-{DateTime.UtcNow:yyyyMMdd-HHmmss}-{Guid.NewGuid():N}"));
        Directory.CreateDirectory(output);
        Console.WriteLine($"Saving stages in {output}");

        int denominatorChoices = options.MaxDenominatorDegree + 1;
        int shapeCount = (options.MaxNumeratorDegree + 1)*denominatorChoices;
        SeriesModel? previous = null;
        ParallelOptions workers = new() { MaxDegreeOfParallelism = Math.Min(4, Environment.ProcessorCount) };
        for (int k = 0; k <= SeriesData.LastOrder; k++) {
            Console.WriteLine($"Step {k},0: testing {shapeCount} shapes for f_{k}.");
            ScoredFit[] fits = new ScoredFit[shapeCount];
            Parallel.For(0, options.MaxNumeratorDegree + 1, workers, degree => {
                SeriesModel start = SeriesModel.Append(previous, new RationalShape(degree, 0));
                for (int denominator = 0; denominator < denominatorChoices; denominator++) {
                    SeriesModel model = SeriesFitter.Fit(start, data.Training, options.Iterations);
                    fits[degree*denominatorChoices + denominator] = new ScoredFit(model, model.Measure(data.Selection));
                    if (denominator + 1 < denominatorChoices) {
                        start = model.ExtendLastDenominator();
                    }
                }
            });

            ScoredFit[] ranked = [.. fits.Where(fit => double.IsFinite(fit.Selection.RelativeRmsPercent))
                .OrderBy(fit => fit.Selection.RelativeRmsPercent).ThenBy(fit => fit.Model.Layout.Count)];
            if (ranked.Length == 0) {
                throw new InvalidOperationException($"No candidate produced a finite selection error at stage {k}.");
            }
            ScoredFit best = ranked[0];

            // Keep the selection subset out of the initialization of the next search stage.
            previous = best.Model;
            SeriesModel full = SeriesFitter.Fit(best.Model, data.All, options.Iterations);
            double[] bounds = full.DenominatorBounds() ??
                throw new InvalidOperationException($"The final fit at stage {k} has an uncertified denominator.");
            string path = Path.Combine(output, $"stage_{k}.json");
            Save(path, new {
                Order = k,
                FirstN = SeriesData.FirstN,
                LastN = SeriesData.LastN,
                SelectionRule = "(i + 2*j + N) % 5 == 0",
                Prediction = "sum of (1/N)^k times term k",
                MinimumDenominator = SeriesModel.MinimumDenominator,
                TrainingRepresentatives = data.Training.Length,
                SelectionRepresentatives = data.Selection.Length,
                PriorShapes = full.Layout.Shapes.Take(k),
                CoefficientCount = full.Layout.Count,
                SelectionErrorBeforeRefit = best.Selection,
                FullFitError = full.Measure(data.All),
                Candidates = ranked.Select(fit => new {
                    AddedShape = fit.Model.Layout.Shapes[^1],
                    SelectionError = fit.Selection,
                }),
                Terms = full.Layout.Shapes.Select((shape, order) => DescribeTerm(full, shape, order, bounds[order])),
            });
            Console.WriteLine(FormattableString.Invariant(
                $"Step {k},1: saved {full.Layout.Count} coefficients, selection RMS {best.Selection.RelativeRmsPercent:G8}% in {path}."));
        }
    }

    private static object DescribeTerm(SeriesModel model, RationalShape shape, int order, double lowerBound) {
        double scale = Math.Pow(SeriesData.ResolutionScale, order);
        int offset = 3*order;
        return new {
            Order = order,
            Shape = shape,
            DenominatorLowerBound = lowerBound,
            FxNumerator = Coefficients(model, model.Layout.Blocks[offset], shape.NumeratorDegree, scale),
            FyNumerator = Coefficients(model, model.Layout.Blocks[offset + 1], shape.NumeratorDegree, scale),
            DenominatorConstant = 1,
            Denominator = Coefficients(model, model.Layout.Blocks[offset + 2], shape.DenominatorDegree, 1),
        };
    }

    private static IEnumerable<ExportCoefficient> Coefficients(SeriesModel model, JacobianBlock block, int degree, double scale) =>
        SpatialBasis.Terms(degree).Skip(block.BasisStart).Select((term, i) =>
            new ExportCoefficient(term.U, term.V, scale*model.Coefficients[block.Start + i]));

    private static void Save<T>(string path, T report) {
        string temporary = path + ".tmp";
        try {
            File.WriteAllText(temporary, JsonSerializer.Serialize(report, new JsonSerializerOptions {
                PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
                WriteIndented = true,
            }) + "\n");
            File.Move(temporary, path);
        }
        finally {
            File.Delete(temporary);
        }
    }
}
