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

    private readonly string directoryPath = Path.GetFullPath(Path.Combine(options.OutputDirectory,
        $"run-{DateTime.UtcNow:yyyyMMdd-HHmmss}-{Guid.NewGuid():N}"));

    public string SaveSamples(SeriesSample[] samples) => WriteFile("transformed_samples.csv", output => {
        using StreamWriter writer = new(output, leaveOpen: true) { NewLine = "\r\n" };
        writer.WriteLine("N,i,j,u,v,x,y,x/(u(1-u)),y/(uv(1-v))");
        foreach (SeriesSample sample in samples) {
            writer.Write(FormattableString.Invariant($"{sample.N},{sample.I},{sample.J},"));
            writer.Write($"{CsvNumber(sample.U)},{CsvNumber(sample.V)},{CsvNumber(sample.Target.X)},{CsvNumber(sample.Target.Y)},");
            writer.WriteLine($"{CsvNumber(sample.NormalizedX)},{CsvNumber(sample.NormalizedY)}");
        }
    });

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

        return WriteFile($"stage_{order}.json", output => {
            JsonSerializer.Serialize(output, report, serializer);
            output.WriteByte((byte)'\n');
        });
    }

    private string WriteFile(string fileName, Action<FileStream> write) {
        Directory.CreateDirectory(directoryPath);
        string path = Path.Combine(directoryPath, fileName);
        string temporary = path + ".tmp";
        try {
            using (FileStream output = new(temporary, FileMode.CreateNew)) {
                write(output);
            }
            File.Move(temporary, path);
        }
        finally {
            File.Delete(temporary);
        }
        return path;
    }

    private static string CsvNumber(Real? value) => value?.ToString("e19", CultureInfo.InvariantCulture) ?? string.Empty;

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
