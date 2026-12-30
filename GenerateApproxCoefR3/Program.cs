using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using GenerateApproxCoefR2;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR3;

internal static class Program {
    private sealed record Dataset(string Name, SeriesSample[] Points);
    private sealed record DatasetResult(string Name, int Representatives, Metrics Metrics);

    private static int Main(string[] args) {
        if (args is ["--help"] or ["-h"]) {
            Console.WriteLine(RunOptions.Usage);
            return 0;
        }

        using CancellationTokenSource cancellation = new();
        ConsoleCancelEventHandler onCancel = (_, e) => { e.Cancel = true; cancellation.Cancel(); };
        Console.CancelKeyPress += onCancel;
        try {
            RunOptions options = RunOptions.Parse(args);
            using RunLog log = new(options.Output);
            try {
                Run(options, log, cancellation.Token);
            }
            catch (OperationCanceledException) {
                log.Write("Canceled.");
                return 130;
            }
            catch (Exception ex) when (IsRunError(ex)) {
                log.Write($"Failed: {ex.Message}");
                return 1;
            }
            return 0;
        }
        catch (Exception ex) when (IsRunError(ex)) {
            Console.Error.WriteLine(ex.Message);
            return 1;
        }
        finally {
            Console.CancelKeyPress -= onCancel;
        }
    }

    private static void Run(RunOptions options, RunLog log, CancellationToken cancellationToken) {
        Configuration configuration = options.Configuration;
        log.Write($"Output directory: {log.DirectoryPath}");
        log.Write($"Mantissa {Real.Bits} bits, degrees ({string.Join(",", configuration.Degrees)}), denominator {configuration.Denominator}, " +
                  $"{configuration.CoefficientCount} coefficients, {configuration.Warp} warp, {configuration.Objective} objective.");

        SeriesSample[] all = options.Csv is { } csv
            ? LoadCsv(csv, log)
            : SampleData.LoadMeshes(options.Input, options.MinN, options.MaxN, log, cancellationToken).Samples;
        int[] subdivisions = [.. all.Select(point => point.N).Distinct().Order()];
        if (subdivisions.Length - options.HoldoutCount < 3) {
            throw new ArgumentException("Provide at least three fitting subdivisions after reserving the holdout.");
        }
        int fittingMax = subdivisions[subdivisions.Length - options.HoldoutCount - 1];
        Dataset training = new($"N={subdivisions[0]}..{fittingMax} fit", [.. all.Where(point => point.N <= fittingMax)]);
        List<Dataset> validation = [];
        if (options.HoldoutCount > 0) {
            validation.Add(new Dataset($"N={subdivisions[^options.HoldoutCount]}..{subdivisions[^1]} holdout",
                [.. all.Where(point => point.N > fittingMax)]));
        }
        var primaryByN = all.ToLookup(point => point.N);
        HashSet<int> separateN = [];
        foreach (int n in options.ValidationN.Order()) {
            AddValidation(n, SampleData.LoadMesh(options.Input, n, log, cancellationToken));
        }
        foreach (string path in options.ValidationCsv) {
            cancellationToken.ThrowIfCancellationRequested();
            foreach (var group in LoadCsv(path, log).GroupBy(point => point.N).OrderBy(group => group.Key)) {
                AddValidation(group.Key, [.. group]);
            }
        }
        long equations = Regression.CountEquations(training.Points, configuration.Objective);
        int retained = training.Points.Count(VariableTransform.IsRegressionSample);
        log.Write($"Prepared {training.Points.Length} fitting representatives, {retained} with u >= 0.025, {equations} active equations.");
        foreach (Dataset dataset in validation) {
            log.Write($"Prepared {dataset.Name}: {dataset.Points.Length} validation representatives.");
        }
        if (equations < configuration.CoefficientCount) {
            throw new ArgumentException("The selected degrees require more coefficients than the number of active equations.");
        }
        cancellationToken.ThrowIfCancellationRequested();
        if (options.PrepareOnly) {
            log.Write("Preparation complete. Coefficient calculation was skipped.");
            return;
        }

        log.Write("Starting multiprecision QR.");
        Approximation model = Regression.Fit(training.Points, configuration, processed => {
            log.Write(FormattableString.Invariant($"QR equations: {processed}/{equations} ({100.0 * processed / equations:F1}%)."));
            if (processed == equations) {
                log.Write("Finishing the pivoted QR solve.");
            }
        }, cancellationToken);
        log.Write("Coefficients solved. Certifying the shared denominator over [0,1] x [0,1].");
        Real bound = model.DenominatorLowerBound()
            ?? throw new InvalidOperationException("The shared denominator could not be certified above the minimum on the unit square.");
        log.Write(FormattableString.Invariant($"Denominator lower bound {bound:e12}."));

        List<DatasetResult> results = [];
        foreach (Dataset dataset in validation.Prepend(training)) {
            log.Write($"Measuring projected error for {dataset.Name} ({dataset.Points.Length} representatives).");
            Metrics metrics = Evaluation.Measure(model, dataset.Points, cancellationToken);
            results.Add(new DatasetResult(dataset.Name, dataset.Points.Length, metrics));
            log.Write(FormattableString.Invariant($"{dataset.Name}: projected RMS {metrics.Rms:e12}, relative {metrics.RelativeRmsPercent:e6}%."));
        }
        cancellationToken.ThrowIfCancellationRequested();
        string modelPath = SaveModel(log.DirectoryPath, model, training, equations, bound, results);
        log.Write($"Finished. Model saved to {modelPath}.");

        void AddValidation(int n, SeriesSample[] points) {
            if (primaryByN.Contains(n)) {
                Real difference = Evaluation.ReferenceRms([.. primaryByN[n]], points);
                log.Write(FormattableString.Invariant($"N={n} reference comparison: paired projected RMS {difference:e12}."));
                return;
            }
            if (!separateN.Add(n)) {
                throw new ArgumentException($"Validation data for N={n} were supplied twice.");
            }
            validation.Add(new Dataset($"N={n} validation", points));
        }
    }

    private static SeriesSample[] LoadCsv(string path, RunLog log) {
        SeriesSample[] samples = SampleData.LoadCsv(path).Samples;
        log.Write($"Read {samples.Length} transformed representatives from {Path.GetFullPath(path)}.");
        return samples;
    }

    private static string SaveModel(string directory, Approximation model, Dataset training, long equations,
        Real bound, List<DatasetResult> results) {
        var interpolation = model.Interpolation;
        var p = interpolation.NumeratorParameters;
        var q = interpolation.DenominatorParameters;
        int[] degrees = model.Configuration.Degrees;
        string[] FormatVector(MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16> vector) =>
            [.. Enumerable.Range(0, vector.Dim).Select(index => Format(vector[index])!)];
        var export = new {
            MantissaBits = Real.Bits,
            TrainingSubdivisions = training.Points.Select(point => point.N).Distinct().Order(),
            FittingEquations = equations,
            model.Configuration,
            Basis = "T_a(2*warp(u)-1) T_b(2*v-1)",
            BasisDegrees = interpolation.Degrees,
            DenominatorLowerBound = Format(bound),
            SharedDenominator = FormatVector(q),
            Terms = Enumerable.Range(0, degrees.Length).Select(k => new {
                InverseNOrder = k, NumeratorDegree = degrees[k],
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
        string path = Path.Combine(directory, "model.json"), temporary = path + ".tmp";
        try {
            File.WriteAllText(temporary, JsonSerializer.Serialize(export, new JsonSerializerOptions {
                WriteIndented = true,
                Converters = { new JsonStringEnumConverter() },
            }) + "\n");
            File.Move(temporary, path);
        }
        finally {
            File.Delete(temporary);
        }
        return path;
    }

    private static string? Format(Real? value) => value?.ToString("e149", CultureInfo.InvariantCulture);

    private static bool IsRunError(Exception ex) => ex is ArgumentException or ArithmeticException or FormatException
        or IOException or InvalidDataException or InvalidOperationException or JsonException or KeyNotFoundException;
}
