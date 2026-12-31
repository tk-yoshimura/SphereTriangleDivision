using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using GenerateApproxCoefR2;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;
using Vector = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR3;

internal sealed record DatasetResult(string Name, long Representatives, Metrics Metrics);
internal sealed record ModelBasis(string Name, int[][] Degrees, Vector[] Numerators);

internal sealed class ModelRecord(string directory, int[] selectionSubdivisions) {
    private static readonly JsonSerializerOptions serializer = new() {
        WriteIndented = true,
        Converters = { new JsonStringEnumConverter() },
    };

    private readonly List<string> summary = [
        "inverse_n_order,model,numerator_degrees,free_coefficients,rms_dataset,projected_rms",
    ];

    public string SaveStage(CandidateResult best, SeriesSample[] fitting, long equations, int selectionCount) {
        Configuration configuration = best.Model.Configuration;
        string filename = FormattableString.Invariant($"model-order-{configuration.Order}.json");
        string dataset = selectionSubdivisions.Length > 0 ? "selection" : "fitting";
        string path = Save(filename, best.Model, fitting, equations, best.SelectionRms,
            refitted: false, [new DatasetResult(dataset, selectionCount, best.SelectionMetrics)]);

        string degrees = string.Join(",", configuration.Degrees);
        summary.Add(FormattableString.Invariant(
            $"{configuration.Order},{filename},\"{degrees}\",{configuration.CoefficientCount},{dataset},{Format(best.SelectionRms)}"));
        WriteFile("order_summary.csv", string.Join("\n", summary) + "\n", overwrite: true);
        return path;
    }

    public string Save(string filename, Approximation model, SeriesSample[] fitting, long equations,
        Real? searchRms, bool refitted, IReadOnlyList<DatasetResult> results, ModelBasis? basis = null) {
        basis ??= new ModelBasis("T_a(2*warp(u)-1) T_b(2*v-1)", model.Interpolation.Degrees, model.Interpolation.NumeratorParameters);
        Vector[] p = basis.Numerators;
        int[] degrees = model.Configuration.Degrees;
        var export = new {
            MantissaBits = Real.Bits,
            TrainingSubdivisions = fitting.Select(point => point.N).Distinct().Order(),
            FittingEquations = equations,
            model.Configuration,
            Basis = basis.Name,
            BasisDegrees = basis.Degrees,
            SelectionSubdivisions = selectionSubdivisions,
            SearchRms = Format(searchRms),
            Refitted = refitted,
            Terms = Enumerable.Range(0, degrees.Length).Select(k => new {
                InverseNOrder = k, NumeratorDegree = degrees[k], FreeCoefficients = p[k].Dim + p[k + degrees.Length].Dim,
                DeltaU = FormatVector(p[k]), DeltaV = FormatVector(p[k + degrees.Length]),
            }),
            Datasets = results.Select(result => new {
                result.Name,
                result.Representatives,
                ProjectedRms = Format(result.Metrics.Rms),
                RelativeRmsPercent = Format(result.Metrics.RelativeRmsPercent),
                QuotientDeltaURms = Format(result.Metrics.QuotientDeltaURms),
                QuotientDeltaVRms = Format(result.Metrics.QuotientDeltaVRms),
            }),
        };
        return WriteFile(filename, JsonSerializer.Serialize(export, serializer) + "\n", overwrite: false);
    }

    private string WriteFile(string filename, string contents, bool overwrite) {
        string path = Path.Combine(directory, filename), temporary = path + ".tmp";
        try {
            File.WriteAllText(temporary, contents);
            File.Move(temporary, path, overwrite);
        }
        finally {
            File.Delete(temporary);
        }
        return path;
    }

    private static string[] FormatVector(Vector vector) =>
        [.. Enumerable.Range(0, vector.Dim).Select(index => Format(vector[index])!)];

    private static string? Format(Real? value) => value?.ToString("e149", CultureInfo.InvariantCulture);
}
