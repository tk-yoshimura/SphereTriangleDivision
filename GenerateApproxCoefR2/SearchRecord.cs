using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal sealed class SearchRecord(SearchOptions options, int trainingCount, int selectionCount) {
    private static readonly JsonSerializerOptions serializer = new() {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        WriteIndented = true,
        Converters = { new ReportNumberConverter() },
    };

    public string DirectoryPath { get; } = Path.GetFullPath(Path.Combine(options.OutputDirectory,
        $"run-{DateTime.UtcNow:yyyyMMdd-HHmmss}-{Guid.NewGuid():N}"));

    public string Save(int order, SeriesModel model, Real[] bounds, CandidateScore best,
        List<CandidateScore> candidates, FitError fullError, bool fixedDenominators) {
        var report = new {
            Order = order,
            FirstN = options.MinN,
            LastN = options.MaxN,
            options.MaxOrder,
            options.MaxNumeratorDegree,
            options.MaxDenominatorDegree,
            FitMantissaBits = Real.Bits,
            SelectionRule = "(i + 2*j + N) % 5 == 0",
            Prediction = "sum of (1/N)^k times term k",
            SpatialBasis = "T_a(2u-1) T_b(2v-1)",
            PrecisionVerification.MinimumDenominator,
            TrainingRepresentatives = trainingCount,
            SelectionRepresentatives = selectionCount,
            model.CoefficientCount,
            SelectionErrorBeforeRefit = best.SelectionError,
            FullFitError = fullError,
            DenominatorsFixedDuringRefit = fixedDenominators,
            Candidates = candidates,
            Terms = model.Terms.Select((term, k) => new {
                Order = k,
                term.Shape.NumeratorDegree,
                term.Shape.DenominatorDegree,
                DenominatorLowerBound = bounds[k],
                FxNumerator = Coefficients(term.NumeratorX, term.Shape.NumeratorDegree),
                FyNumerator = Coefficients(term.NumeratorY, term.Shape.NumeratorDegree),
                DenominatorConstant = 1,
                Denominator = Coefficients(term.Denominator, term.Shape.DenominatorDegree, start: 1),
            }),
        };

        Directory.CreateDirectory(DirectoryPath);
        string path = Path.Combine(DirectoryPath, $"stage_{order}.json");
        string temporary = path + ".tmp";
        try {
            using (FileStream output = new(temporary, FileMode.CreateNew)) {
                JsonSerializer.Serialize(output, report, serializer);
                output.WriteByte((byte)'\n');
            }
            File.Move(temporary, path);
        }
        finally {
            File.Delete(temporary);
        }
        return path;
    }

    private static IEnumerable<ExportCoefficient> Coefficients(Real[] values, int degree, int start = 0) =>
        SpatialBasis.Terms(degree).Skip(start).Select((term, index) =>
            new ExportCoefficient(term.U, term.V, Format(values[index])));

    private static string Format(Real value) => value.ToString("e149", CultureInfo.InvariantCulture);

    private sealed record ExportCoefficient(int UDegree, int VDegree, string Value);

    private sealed class ReportNumberConverter : JsonConverter<Real> {
        public override Real Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options) =>
            throw new NotSupportedException();

        public override void Write(Utf8JsonWriter writer, Real value, JsonSerializerOptions options) =>
            writer.WriteRawValue(Format(value));
    }
}
