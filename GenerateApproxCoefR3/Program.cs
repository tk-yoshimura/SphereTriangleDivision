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
        log.Write($"Output directory: {log.DirectoryPath}");
        log.Write($"Mantissa {Real.Bits} bits, {options.Warp} warp, {options.Objective} objective.");

        SeriesSample[] all = options.Csv is { } csv
            ? LoadCsv(csv, log)
            : SampleData.LoadMeshes(options.Input, options.MinN, options.MaxN, log, cancellationToken).Samples;
        if (options.DumpOnly) {
            string samplesPath = Path.Combine(log.DirectoryPath, "transformed_samples.csv");
            using (StreamWriter writer = File.CreateText(samplesPath)) {
                SearchRecord.WriteSamples(writer, all);
            }
            log.Write($"Saved {all.Length} transformed representatives in {samplesPath}.");
            return;
        }

        Configuration[] grid = [.. GridSearch.Candidates(options)];
        int[] subdivisions = [.. all.Select(point => point.N).Distinct().Order()];
        int minimumFitSubdivisions = options.MaxOrder + 1;
        int minimumDevelopmentSubdivisions = minimumFitSubdivisions + (grid.Length > 1 ? 1 : 0);
        int developmentCount = subdivisions.Length - options.HoldoutCount;
        if (developmentCount < minimumDevelopmentSubdivisions) {
            throw new ArgumentException($"Provide at least {minimumDevelopmentSubdivisions} subdivisions after reserving the holdout for this grid.");
        }
        int developmentMax = subdivisions[developmentCount - 1];
        Dataset development = new($"N={subdivisions[0]}..{developmentMax} development",
            [.. all.Where(point => point.N <= developmentMax)]);
        List<Dataset> validation = [];
        if (options.HoldoutCount > 0) {
            validation.Add(new Dataset($"N={subdivisions[^options.HoldoutCount]}..{subdivisions[^1]} holdout",
                [.. all.Where(point => point.N > developmentMax)]));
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
        HashSet<int> selectionN = [];
        if (grid.Length > 1) {
            selectionN = [.. subdivisions.Take(developmentCount).Where(n => n % 5 == 0)];
            if (selectionN.Count == 0 || developmentCount - selectionN.Count < minimumFitSubdivisions) {
                selectionN = [developmentMax];
            }
        }
        SeriesSample[] fitting = selectionN.Count == 0 ? development.Points
            : [.. development.Points.Where(point => !selectionN.Contains(point.N))];
        SeriesSample[] selection = selectionN.Count == 0 ? fitting
            : [.. development.Points.Where(point => selectionN.Contains(point.N))];

        long equations = Regression.CountEquations(fitting, options.Objective);
        int retained = fitting.Count(VariableTransform.IsRegressionSample);
        log.Write($"Prepared {fitting.Length} fitting representatives, {retained} with u >= 0.025, {equations} active equations.");
        if (selectionN.Count > 0) {
            log.Write($"Prepared {selection.Length} selection representatives at N={string.Join(",", selectionN.Order())}.");
        }
        foreach (Dataset dataset in validation) {
            log.Write($"Prepared {dataset.Name}: {dataset.Points.Length} validation representatives.");
        }
        int numeratorChoices = options.MaxNumeratorDegree - options.MinNumeratorDegree + 1;
        int denominatorChoices = options.MaxDenominatorDegree + 1;
        int orderChoices = options.MaxOrder - options.MinOrder + 1;
        log.Write($"Grid search: {numeratorChoices} x {denominatorChoices} x {orderChoices} = {grid.Length} candidates.");
        if (!grid.Any(configuration => configuration.CoefficientCount <= equations)) {
            throw new ArgumentException("No grid candidate has enough active equations to fit its parameters.");
        }
        cancellationToken.ThrowIfCancellationRequested();
        if (options.PrepareOnly) {
            log.Write("Preparation complete. Coefficient calculation was skipped.");
            return;
        }

        CandidateResult best = GridSearch.Run(grid, fitting, selection, equations, log, cancellationToken);
        Approximation model = best.Model;
        Real bound = best.DenominatorLowerBound;
        bool refitted = false;
        if (selectionN.Count > 0) {
            log.Write($"Refitting the best candidate on {development.Points.Length} development representatives.");
            var (refit, refitBound, rejection) = GridSearch.FitAndCertify(development.Points, model.Configuration, cancellationToken);
            if (refit is not null && refitBound is not null) {
                model = refit;
                bound = refitBound;
                fitting = development.Points;
                equations = Regression.CountEquations(fitting, options.Objective);
                refitted = true;
            }
            else {
                log.Write($"Refit rejected: {rejection} Using the certified search fit.");
            }
        }
        log.Write(FormattableString.Invariant($"Denominator lower bound {bound:e12}."));

        List<DatasetResult> results = [];
        foreach (Dataset dataset in validation.Prepend(development)) {
            log.Write($"Measuring projected error for {dataset.Name} ({dataset.Points.Length} representatives).");
            Metrics metrics = Evaluation.Measure(model, dataset.Points, cancellationToken);
            results.Add(new DatasetResult(dataset.Name, dataset.Points.Length, metrics));
            log.Write(FormattableString.Invariant($"{dataset.Name}: projected RMS {metrics.Rms:e12}, relative {metrics.RelativeRmsPercent:e6}%."));
        }
        cancellationToken.ThrowIfCancellationRequested();
        string modelPath = SaveModel(log.DirectoryPath, model, fitting, equations, bound, best, selectionN, refitted, results);
        log.Write($"Finished with {GridSearch.Describe(model.Configuration)}. Model saved to {modelPath}.");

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

    private static string SaveModel(string directory, Approximation model, SeriesSample[] fitting, long equations,
        Real bound, CandidateResult best, HashSet<int> selectionN, bool refitted, List<DatasetResult> results) {
        var interpolation = model.Interpolation;
        var p = interpolation.NumeratorParameters;
        var q = interpolation.DenominatorParameters;
        int[] degrees = model.Configuration.Degrees;
        string[] FormatVector(MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16> vector) =>
            [.. Enumerable.Range(0, vector.Dim).Select(index => Format(vector[index])!)];
        var export = new {
            MantissaBits = Real.Bits,
            TrainingSubdivisions = fitting.Select(point => point.N).Distinct().Order(),
            FittingEquations = equations,
            model.Configuration,
            Basis = "T_a(2*warp(u)-1) T_b(2*v-1)",
            BasisDegrees = interpolation.Degrees,
            DenominatorLowerBound = Format(bound),
            SelectionSubdivisions = selectionN.Order(),
            SearchRms = Format(best.SelectionRms),
            Refitted = refitted,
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
