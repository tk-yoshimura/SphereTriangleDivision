using System.Text.Json;
using GenerateApproxCoefR2;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR3;

internal static class Program {
    private sealed record Dataset(string Name, SeriesSample[] Points);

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

        int maximumOrder = GridSearch.MaximumOrder(options);
        int candidateUpperBound = GridSearch.CandidateUpperBound(options);
        int[] subdivisions = [.. all.Select(point => point.N).Distinct().Order()];
        int minimumFitSubdivisions = maximumOrder + 1;
        int minimumDevelopmentSubdivisions = minimumFitSubdivisions + (candidateUpperBound > 1 ? 1 : 0);
        int developmentCount = subdivisions.Length - options.HoldoutCount;
        if (developmentCount < minimumDevelopmentSubdivisions) {
            throw new ArgumentException($"Provide at least {minimumDevelopmentSubdivisions} subdivisions after reserving the holdout for this grid.");
        }
        if (!options.PrepareOnly && maximumOrder > 0) {
            SampleData.SetInversePowers(all, maximumOrder);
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
        if (candidateUpperBound > 1) {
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
        if (maximumOrder < options.MaxOrder) {
            log.Write($"Numerator degree bounds limit the search to inverse_n_order={maximumOrder}.");
        }
        log.Write($"Grid search: up to {candidateUpperBound} candidates across {minimumFitSubdivisions} stages.");
        if (!GridSearch.Candidates(options, []).Any(configuration => configuration.CoefficientCount <= equations)) {
            throw new ArgumentException("No stationary candidate has enough active equations to fit its parameters.");
        }
        cancellationToken.ThrowIfCancellationRequested();
        if (options.PrepareOnly) {
            log.Write("Preparation complete. Coefficient calculation was skipped.");
            return;
        }

        ModelRecord record = new(log.DirectoryPath, [.. selectionN.Order()]);
        CandidateResult best = GridSearch.Run(options, fitting, selection, equations, log, stageBest => {
            string path = record.SaveStage(stageBest, fitting, equations, selection.Length);
            log.Write($"Saved stage model to {path}.");
        }, cancellationToken);
        Approximation model = best.Model;
        bool refitted = false;
        if (selectionN.Count > 0) {
            log.Write($"Refitting the best candidate on {development.Points.Length} development representatives.");
            Regression regression = new(development.Points, model.Configuration, cancellationToken);
            var (refit, rejection) = regression.TryFit(model.Configuration);
            if (refit is not null) {
                model = refit;
                fitting = development.Points;
                equations = Regression.CountEquations(fitting, options.Objective);
                refitted = true;
            }
            else {
                log.Write($"Refit rejected: {rejection} Using the search fit.");
            }
        }
        List<DatasetResult> results = [];
        foreach (Dataset dataset in validation.Prepend(development)) {
            log.Write($"Measuring projected error for {dataset.Name} ({dataset.Points.Length} representatives).");
            Metrics metrics = Evaluation.Measure(model, dataset.Points, cancellationToken);
            results.Add(new DatasetResult(dataset.Name, dataset.Points.Length, metrics));
            log.Write(FormattableString.Invariant($"{dataset.Name}: projected RMS {metrics.Rms:e12}, relative {metrics.RelativeRmsPercent:e6}%."));
        }
        cancellationToken.ThrowIfCancellationRequested();
        string modelPath = record.Save("model.json", model, fitting, equations, best.SelectionRms, refitted, results);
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
            if (!options.PrepareOnly && maximumOrder > 0) {
                SampleData.SetInversePowers(points, maximumOrder);
            }
            validation.Add(new Dataset($"N={n} validation", points));
        }
    }

    private static SeriesSample[] LoadCsv(string path, RunLog log) {
        SeriesSample[] samples = SampleData.LoadCsv(path).Samples;
        log.Write($"Read {samples.Length} transformed representatives from {Path.GetFullPath(path)}.");
        return samples;
    }

    private static bool IsRunError(Exception ex) => ex is ArgumentException or ArithmeticException or FormatException
        or IOException or InvalidDataException or InvalidOperationException or JsonException or KeyNotFoundException;
}
