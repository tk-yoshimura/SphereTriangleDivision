using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal static class SeriesSearch {
    private sealed record ScoredFit(SeriesModel Model, FitError Selection);
    private sealed record ExportCoefficient(int UDegree, int VDegree, string Value);

    public static void Run(SearchOptions options) {
        SeriesData data = SeriesData.Load(options);
        string output = Path.GetFullPath(Path.Combine(options.OutputDirectory,
            $"run-{DateTime.UtcNow:yyyyMMdd-HHmmss}-{Guid.NewGuid():N}"));
        Directory.CreateDirectory(output);
        Console.WriteLine($"Saving stages in {output} ({Real.Bits}-bit significand)");

        int denominatorChoices = options.MaxDenominatorDegree + 1;
        int shapeCount = (options.MaxNumeratorDegree + 1)*denominatorChoices;
        RationalShape largest = new(options.MaxNumeratorDegree, options.MaxDenominatorDegree);
        SeriesModel? previous = null;
        ParallelOptions workers = new() { MaxDegreeOfParallelism = Math.Min(4, Environment.ProcessorCount) };
        for (int k = 0; k <= SeriesData.LastOrder; k++) {
            Console.WriteLine($"Step {k},0: testing {shapeCount} shapes for f_{k}.");
            SeriesRegression training = new(previous, largest, data.Training);
            ScoredFit?[] fits = new ScoredFit?[shapeCount];
            Parallel.For(0, options.MaxNumeratorDegree + 1, workers, degree => {
                for (int denominator = 0; denominator < denominatorChoices; denominator++) {
                    SeriesModel? model = training.Fit(new RationalShape(degree, denominator));
                    if (model is not null) {
                        fits[degree*denominatorChoices + denominator] = new ScoredFit(model, model.Measure(data.Selection));
                    }
                }
            });

            ScoredFit[] ranked = [.. fits.OfType<ScoredFit>().Where(fit => Real.IsFinite(fit.Selection.RelativeRmsPercent))
                .OrderBy(fit => fit.Selection.RelativeRmsPercent).ThenBy(fit => fit.Model.Layout.Count)];
            if (ranked.Length == 0) {
                throw new InvalidOperationException($"No candidate produced a finite selection error at stage {k}.");
            }
            ScoredFit best = ranked[0];

            RationalShape chosen = best.Model.Layout.Shapes[^1];
            SeriesRegression allPoints = new(previous, chosen, data.All);
            SeriesModel full = allPoints.Fit(chosen) ??
                throw new InvalidOperationException($"The final regression at stage {k} did not produce finite coefficients.");
            // Keep coefficients fitted on the selection subset out of the next search stage.
            previous = best.Model;
            Real[] bounds = full.DenominatorBounds() ??
                throw new InvalidOperationException($"The final fit at stage {k} has an uncertified denominator.");
            string path = Path.Combine(output, $"stage_{k}.json");
            Save(path, new {
                Order = k,
                FirstN = SeriesData.FirstN,
                LastN = SeriesData.LastN,
                FitMantissaBits = Real.Bits,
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
                $"Step {k},1: saved {full.Layout.Count} coefficients, selection RMS {best.Selection.RelativeRmsPercent:e7}% in {path}."));
        }
    }

    private static object DescribeTerm(SeriesModel model, RationalShape shape, int order, Real lowerBound) {
        Real scale = Real.Pow(SeriesData.ResolutionScale, order);
        int offset = 3*order;
        return new {
            Order = order,
            Shape = shape,
            DenominatorLowerBound = lowerBound,
            FxNumerator = Coefficients(model, model.Layout.Blocks[offset], shape.NumeratorDegree, scale),
            FyNumerator = Coefficients(model, model.Layout.Blocks[offset + 1], shape.NumeratorDegree, scale),
            DenominatorConstant = 1,
            Denominator = Coefficients(model, model.Layout.Blocks[offset + 2], shape.DenominatorDegree, Real.One),
        };
    }

    private static IEnumerable<ExportCoefficient> Coefficients(SeriesModel model, CoefficientBlock block, int degree, Real scale) =>
        SpatialBasis.Terms(degree).Skip(block.BasisStart).Select((term, i) =>
            new ExportCoefficient(term.U, term.V, Format(scale*model.Coefficients[block.Start + i])));

    private static string Format(Real value) => value.ToString("e149", CultureInfo.InvariantCulture);

    private static void Save<T>(string path, T report) {
        string temporary = path + ".tmp";
        try {
            File.WriteAllText(temporary, JsonSerializer.Serialize(report, new JsonSerializerOptions {
                PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
                WriteIndented = true,
                Converters = { new ReportNumberConverter() },
            }) + "\n");
            File.Move(temporary, path);
        }
        finally {
            File.Delete(temporary);
        }
    }

    private sealed class ReportNumberConverter : JsonConverter<Real> {
        public override Real Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options) =>
            throw new NotSupportedException();

        public override void Write(Utf8JsonWriter writer, Real value, JsonSerializerOptions options) =>
            writer.WriteRawValue(Format(value));
    }
}
