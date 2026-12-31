using System.Text.Json;
using System.Globalization;
using GenerateApproxCoefR2;
using GenerateApproxCoefR3;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefF;

internal static class Program {
    private static int Main(string[] args) {
        if (args is ["--help"] or ["-h"]) {
            Console.WriteLine(FitOptions.Usage);
            return 0;
        }

        using CancellationTokenSource cancellation = new();
        ConsoleCancelEventHandler onCancel = (_, e) => { e.Cancel = true; cancellation.Cancel(); };
        Console.CancelKeyPress += onCancel;
        try {
            FitOptions options = FitOptions.Parse(args);
            using RunLog log = new(options.Output);
            try {
                Run(options, log, cancellation.Token);
                return 0;
            }
            catch (OperationCanceledException) {
                log.Write("Canceled.");
                return 130;
            }
            catch (Exception ex) when (IsRunError(ex)) {
                log.Write($"Failed: {ex.Message}");
                return 1;
            }
        }
        catch (Exception ex) when (IsRunError(ex)) {
            Console.Error.WriteLine(ex.Message);
            return 1;
        }
        finally {
            Console.CancelKeyPress -= onCancel;
        }
    }

    private static void Run(FitOptions options, RunLog log, CancellationToken cancellationToken) {
        log.Write($"Output directory: {log.DirectoryPath}");
        Configuration shape = new(options.Degrees, SpaceWarp.Linear, FitObjective.Displacement);
        string degrees = string.Join(",", shape.Degrees);
        log.Write(FormattableString.Invariant(
            $"Mantissa {Real.Bits} bits, {shape.Warp} warp, {shape.Objective} objective, degrees=({degrees}), parameters={shape.CoefficientCount}."));

        MeshRange training = options.Training, evaluation = options.Evaluation;
        if (training.Count <= shape.Order) {
            throw new ArgumentException($"The selected inverse-N order {shape.Order} requires at least {shape.Order + 1} training subdivisions.");
        }
        CheckFiles(training, "Training", log, cancellationToken);
        CheckFiles(evaluation, "Evaluation", log, cancellationToken);
        if (options.PrepareOnly) {
            log.Write("Preparation complete. Fitting and evaluation were skipped.");
            return;
        }

        log.Write($"[1/3] Reading all training representatives for {training.Label}.");
        SeriesSample[] fitting = SampleData.LoadMeshes(training.Directory, training.MinN, training.MaxN, log, cancellationToken,
            maxOrder: shape.Order).Samples;
        long equations = Regression.CountEquations(fitting, shape.Objective, includeBelowMinimumU: true);
        if (equations < shape.CoefficientCount) {
            throw new InvalidDataException($"The {equations} active training equations cannot determine {shape.CoefficientCount} coefficients.");
        }

        log.Write($"[2/3] Fitting {fitting.Length} training representatives, {equations} active equations, {shape.CoefficientCount} coefficients.");
        long lastReported = 0;
        Regression regression = new(fitting, shape, cancellationToken, includeBelowMinimumU: true, reportProgress: processed => {
            if (processed == equations || processed - lastReported >= Math.Max(1, equations / 100)) {
                log.Write(FormattableString.Invariant($"SumTable rows: {processed}/{equations} ({100.0 * processed / equations:F1}%)."));
                lastReported = processed;
            }
        });
        var (model, rejection) = regression.TryFit(shape);
        if (model is null) {
            throw new InvalidOperationException(rejection ?? "The final coefficient fit failed.");
        }
        log.Write("Coefficient fit complete.");
        DatasetResult trainingResult = new($"{training.Label} training", fitting.LongLength,
            Evaluation.Measure(model, fitting, cancellationToken, includeBelowMinimumU: true));
        ReportMetrics(trainingResult, log);

        log.Write($"[3/3] Evaluating all high-precision representatives for {evaluation.Label}.");
        CorrectionEvaluation evaluator = new(model);
        Accuracy overall = new();
        string evaluationPath = Path.Combine(log.DirectoryPath, "evaluation.csv");
        using StreamWriter report = File.CreateText(evaluationPath);
        report.WriteLine(Accuracy.CsvHeader);
        for (int n = evaluation.MinN; n <= evaluation.MaxN; n++) {
            cancellationToken.ThrowIfCancellationRequested();
            RawMesh mesh = SampleLoader.Load(evaluation.Directory, n);
            Accuracy batch = evaluator.Measure(VariableTransform.TransformWithPositions(mesh, shape.Order), cancellationToken);
            overall.Merge(batch);
            batch.WriteCsv(report, n.ToString(CultureInfo.InvariantCulture));
            report.Flush();
            log.Write(FormattableString.Invariant(
                $"[{n - evaluation.MinN + 1}/{evaluation.Count}] N={n}, {batch.Samples} representatives, displacement RMS {batch.ProjectedRms:e12}, coordinate RMS {batch.CoordinateRms:e12}."));
        }
        overall.WriteCsv(report, "all");
        report.Flush();
        DatasetResult evaluationResult = new($"{evaluation.Label} evaluation", overall.Samples, overall.DisplacementMetrics);
        ReportMetrics(evaluationResult, log);
        log.Write(FormattableString.Invariant(
            $"{evaluation.Label} evaluation: coordinate RMS {overall.CoordinateRms:e12}. Absolute and ratio errors saved to {evaluationPath}."));

        cancellationToken.ThrowIfCancellationRequested();
        ModelBasis monomials = MonomialBasis.Convert(model.Interpolation.Degrees, model.Interpolation.NumeratorParameters, cancellationToken);
        DatasetResult[] results = [trainingResult, evaluationResult];
        ModelRecord record = new(log.DirectoryPath, []);
        string chebyshevPath = record.Save("model.json", model, fitting, equations, searchRms: null, refitted: true, results);
        string monomialPath = record.Save("model-monomial.json", model, fitting, equations, searchRms: null, refitted: true, results, basis: monomials);
        log.Write($"Chebyshev coefficients saved to {chebyshevPath}.");
        log.Write($"Monomial coefficients saved to {monomialPath}.");
    }

    private static void CheckFiles(MeshRange range, string role, RunLog log, CancellationToken cancellationToken) {
        string directory = Path.GetFullPath(range.Directory);
        for (int n = range.MinN; n <= range.MaxN; n++) {
            cancellationToken.ThrowIfCancellationRequested();
            string path = Path.Combine(directory, $"division_result_{n}.json");
            if (!File.Exists(path)) {
                throw new FileNotFoundException($"Missing {role.ToLowerInvariant()} mesh for N={n}: {path}.", path);
            }
        }
        log.Write($"{role}: {range.Label}, {range.Count} files in {directory}.");
    }

    private static void ReportMetrics(DatasetResult dataset, RunLog log) =>
        log.Write(FormattableString.Invariant(
            $"{dataset.Name}: {dataset.Representatives} representatives, projected RMS {dataset.Metrics.Rms:e12}, relative {dataset.Metrics.RelativeRmsPercent:e6}%."));

    private static bool IsRunError(Exception ex) => ex is ArgumentException or ArithmeticException or FormatException
        or IOException or InvalidDataException or InvalidOperationException or JsonException or KeyNotFoundException or UnauthorizedAccessException;
}
