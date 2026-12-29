using System.Text.Json;
using SphereTriangleDivisionMP;
using Point = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16>;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;
using Square = GenerateApproxCoefR2.SquareInterpolation.Square;

namespace GenerateApproxCoefR2;

internal static partial class InterpolationComparison {
    private const int FirstN = 4;
    private const int SelectionFirstN = 97;
    private const int LastN = 128;
    private const int ValidationLastN = 256;
    private static readonly (int Spatial, int Resolution)[] DirectDegrees =
        [(5, 0), (5, 1), (5, 2), (8, 0), (8, 1), (8, 2)];
    private static readonly (int Spatial, int Resolution)[] ReciprocalDegrees = [
        (5, 1), (5, 2), (5, 4),
        (8, 1), (8, 2), (8, 3), (8, 4), (8, 8), (8, 16), (8, 32), (8, 64),
        (12, 1), (12, 2), (12, 3), (12, 4),
        (16, 1), (16, 2)
    ];
    private static readonly int MaxSpatialDegree = DirectDegrees.Concat(ReciprocalDegrees).Max(d => d.Spatial);
    private static readonly ParallelOptions Workers = new() {
        MaxDegreeOfParallelism = Math.Min(4, Environment.ProcessorCount)
    };
    private static readonly Point Zero = new(Real.Zero, Real.Zero, Real.Zero);

    private readonly record struct Vertex(int I, int J, Point Initial, Point Target, Square Square, int Orbit, bool Fixed);
    private sealed record Mesh(int N, Vertex[] Vertices);
    private sealed record Candidate(int SpatialDegree, int ResolutionDegree, int Coefficients,
                                    double? RelativeRmsPercent, string? FitError = null);

    public static void Run(string input, string validation, string output, string baselinePath) {
        output = Path.GetFullPath(output);
        if (SamePath(output, baselinePath) ||
            Enumerable.Range(FirstN, LastN - FirstN + 1).Any(n => SamePath(output, MeshPath(input, n))) ||
            Enumerable.Range(LastN + 1, ValidationLastN - LastN).Any(n => SamePath(output, MeshPath(validation, n)))) {
            throw new ArgumentException("Choose an output file separate from the input meshes and baseline.");
        }

        BaselineModel baseline = new(baselinePath, FirstN, LastN);
        Mesh[] training = new Mesh[LastN - FirstN + 1];
        SquareNormalEquations.Spatial[] spatialFits = new SquareNormalEquations.Spatial[training.Length];
        Console.WriteLine($"Accumulating spatial equations from N={FirstN}..{LastN}.");
        Parallel.For(0, training.Length, Workers, index => {
            Mesh mesh = Load(input, index + FirstN);
            training[index] = mesh;
            spatialFits[index] = FitSpatial(mesh);
        });

        Console.WriteLine($"Selecting degrees on N={SelectionFirstN}..{LastN}.");
        Candidate[] candidates = SelectDegrees(training, spatialFits, DirectDegrees, ResolutionVariable.N);
        Candidate[] reciprocalCandidates = SelectDegrees(training, spatialFits, ReciprocalDegrees, ResolutionVariable.ReciprocalN);

        Candidate best = Best(candidates.Where(c => c.ResolutionDegree > 0));
        Candidate bestConstant = Best(candidates.Where(c => c.ResolutionDegree == 0));
        Candidate bestReciprocal = Best(reciprocalCandidates);
        SquareNormalEquations directFit = new(spatialFits, FirstN,
            new SquareBasis(Math.Max(best.SpatialDegree, bestConstant.SpatialDegree), best.ResolutionDegree, ResolutionVariable.N));
        SquareInterpolation model = directFit.Solve(new SquareBasis(best.SpatialDegree, best.ResolutionDegree, ResolutionVariable.N));
        SquareInterpolation constant = directFit.Solve(new SquareBasis(bestConstant.SpatialDegree, 0, ResolutionVariable.N));
        SquareBasis reciprocalBasis = new(bestReciprocal.SpatialDegree, bestReciprocal.ResolutionDegree, ResolutionVariable.ReciprocalN);
        SquareInterpolation reciprocal = new SquareNormalEquations(spatialFits, FirstN, reciprocalBasis).Solve(reciprocalBasis);

        Console.WriteLine("Comparing the models on the training meshes.");
        Comparison[] fitErrors = new Comparison[training.Length];
        Parallel.For(0, fitErrors.Length, Workers, index => {
            fitErrors[index] = Measure(training[index], model, constant, reciprocal, baseline);
        });
        Console.WriteLine($"Comparing the models on N={LastN + 1}..{ValidationLastN}.");
        Comparison[] validationErrors = new Comparison[ValidationLastN - LastN];
        Parallel.For(0, validationErrors.Length, Workers, index => {
            validationErrors[index] = Measure(Load(validation, LastN + 1 + index), model, constant, reciprocal, baseline);
        });

        var fit = Summarize(FirstN, fitErrors);
        var check = Summarize(LastN + 1, validationErrors);
        var report = new {
            mantissa_bits = 512,
            training_first_n = FirstN,
            training_last_n = LastN,
            selection_first_n = SelectionFirstN,
            selection = candidates,
            reciprocal_selection = reciprocalCandidates,
            resolution_center = SquareInterpolation.ResolutionCenter,
            resolution_half_width = SquareInterpolation.ResolutionHalfWidth,
            reciprocal_resolution_scale = SquareInterpolation.ReciprocalResolutionScale,
            interpolation = Describe(model),
            constant_resolution = Describe(constant),
            reciprocal_resolution = Describe(reciprocal),
            training = fit,
            validation = check,
        };
        WriteReport(output, report);

        Console.WriteLine("Validation relative RMS over the whole plane");
        Console.WriteLine(FormattableString.Invariant($"  Baseline   {check.Baseline.All.RelativeRmsPercent:G6}%"));
        Console.WriteLine(FormattableString.Invariant($"  With N     {check.Interpolation.All.RelativeRmsPercent:G6}%"));
        Console.WriteLine(FormattableString.Invariant($"  Without N  {check.ConstantResolution.All.RelativeRmsPercent:G6}%"));
        Console.WriteLine(FormattableString.Invariant($"  With 1/N   {check.ReciprocalResolution.All.RelativeRmsPercent:G6}%"));
        Console.WriteLine($"Saved {output}");
    }

    private static void WriteReport<T>(string output, T report) {
        string directory = Path.GetDirectoryName(output)!;
        Directory.CreateDirectory(directory);
        string temporary = Path.Combine(directory, $".{Path.GetFileName(output)}.{Guid.NewGuid():N}.tmp");
        try {
            File.WriteAllText(temporary, JsonSerializer.Serialize(report, new JsonSerializerOptions {
                PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
                WriteIndented = true
            }) + "\n");
            File.Move(temporary, output, overwrite: true);
        }
        finally {
            File.Delete(temporary);
        }

    }

    private static Candidate Best(IEnumerable<Candidate> candidates) =>
        candidates.Where(c => c.RelativeRmsPercent.HasValue).MinBy(c => c.RelativeRmsPercent)
        ?? throw new InvalidOperationException("No candidate in the model family produced a finite selection error.");

    private static Candidate[] SelectDegrees(Mesh[] training, SquareNormalEquations.Spatial[] spatialFits,
                                             (int Spatial, int Resolution)[] degrees, ResolutionVariable variable) {
        int selectionOffset = SelectionFirstN - FirstN;
        SquareBasis maximum = new(degrees.Max(d => d.Spatial), degrees.Max(d => d.Resolution), variable);
        SquareNormalEquations fit = new(spatialFits.AsSpan(0, selectionOffset), FirstN, maximum);
        Candidate[] candidates = new Candidate[degrees.Length];
        string variableName = ResolutionName(variable);
        for (int c = 0; c < degrees.Length; c++) {
            var (spatialDegree, resolutionDegree) = degrees[c];
            SquareBasis basis = new(spatialDegree, resolutionDegree, variable);
            int count = 2*basis.BlockDegrees().Sum(SquareInterpolation.SpatialCount);
            string label = $"  degree {spatialDegree} in u,v and {resolutionDegree} in {variableName}";
            SquareInterpolation candidate;
            try {
                candidate = fit.Solve(basis);
            }
            catch (InvalidOperationException ex) {
                candidates[c] = new Candidate(spatialDegree, resolutionDegree, count, null, ex.Message);
                Console.WriteLine($"{label}: {ex.Message}");
                continue;
            }
            ErrorTotals[] errors = new ErrorTotals[training.Length - selectionOffset];
            Parallel.For(0, errors.Length, Workers, index => {
                errors[index] = Measure(training[selectionOffset + index], candidate).All;
            });
            double relativeRms = ErrorTotals.Combine(errors).RelativeRmsPercent;
            candidates[c] = double.IsFinite(relativeRms)
                ? new Candidate(spatialDegree, resolutionDegree, count, relativeRms)
                : new Candidate(spatialDegree, resolutionDegree, count, null, "The selection error is not finite.");
            Console.WriteLine(FormattableString.Invariant($"{label}: {relativeRms:G6}% relative RMS"));
        }
        return candidates;
    }

    private static string MeshPath(string directory, int n) =>
        Path.Combine(directory, $"division_result_{n}.json");

    private static bool SamePath(string a, string b) =>
        string.Equals(Path.GetFullPath(a), Path.GetFullPath(b),
            OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);

    private static Mesh Load(string directory, int n) => LoadMesh(MeshPath(directory, n), n);

    private static Mesh LoadMesh(string file, int n) {
        DivisionResult saved = DivisionResultJson.Load(file);
        if (saved.N != n) {
            throw new ArgumentException($"Subdivision in {file} disagrees with its filename.");
        }
        SymmetricLattice lattice = new(n);
        Point[] initial = lattice.Initialize(null);
        Point[] reference = lattice.Initialize(saved.Positions);
        if (!lattice.IsFeasible(lattice.Expand(reference), 0, out _)) {
            throw new InvalidOperationException($"N={n}: infeasible reference mesh.");
        }
        Vertex[] vertices = new Vertex[initial.Length];
        for (int index = 0; index < vertices.Length; index++) {
            SymmetricLattice.Representative rep = lattice.Representatives[index];
            (int i, int j) = rep.Key;
            int k = n - i - j;
            int orbit = i == k ? 1 : i == j || j == k ? 3 : 6;
            Point w0 = BaselineModel.Project(initial[index]);
            Point displacement = BaselineModel.Project(reference[index]) - w0;
            vertices[index] = new Vertex(i, j, w0, displacement, SquareInterpolation.ToSquare(w0),
                orbit, rep.Dimension == 0);
        }
        return new Mesh(n, vertices);
    }

    private static SquareNormalEquations.Spatial FitSpatial(Mesh mesh) => FitSpatial(mesh, MaxSpatialDegree);

    private static SquareNormalEquations.Spatial FitSpatial(Mesh mesh, int degree) {
        SquareNormalEquations.Spatial result = new(degree);
        Real unit = (Real)1 / mesh.Vertices.Sum(v => v.Orbit);
        foreach (Vertex vertex in mesh.Vertices) {
            if (vertex.Fixed) {
                continue;
            }
            Square square = vertex.Square;
            Real[] spatial = SquareInterpolation.SpatialBasis(square, 2*degree);
            var (fx, fy) = SquareInterpolation.ToField(square, vertex.Target);
            Real weight = unit * vertex.Orbit;
            result.Add(spatial, weight, square.XFactor, square.YFactor, fx, fy);
        }
        return result;
    }

    private static string ResolutionName(ResolutionVariable variable) =>
        variable == ResolutionVariable.ReciprocalN ? "1/N" : "N";

    private static Coefficients Describe(SquareInterpolation model) =>
        new(model.Basis.SpatialDegree, model.Basis.ResolutionDegree, ResolutionName(model.Basis.Variable),
            model.Basis.BlockDegrees(), model.XCoefficients.Select(Program.Format), model.YCoefficients.Select(Program.Format));

    private static Comparison Measure(Mesh mesh, SquareInterpolation model,
                                      SquareInterpolation constant, SquareInterpolation reciprocal, BaselineModel baseline) =>
        new(Measure(mesh, baseline), Measure(mesh, model), Measure(mesh, constant), Measure(mesh, reciprocal));

    private static Errors Measure(Mesh mesh, SquareInterpolation model) {
        Errors result = new();
        SquareInterpolation.Field field = model.AtResolution(mesh.N);
        foreach (Vertex vertex in mesh.Vertices) {
            Point displacement = field.Displacement(vertex.Square);
            result.Add(vertex.I == 0, vertex.Orbit, SquaredNorm(displacement - vertex.Target), SquaredNorm(vertex.Target));
        }
        return result;
    }

    private static Errors Measure(Mesh mesh, BaselineModel baseline) {
        int n = mesh.N;
        Errors result = new();
        Real[] powers = DisplacementFit.ResolutionPowers(n);
        foreach (Vertex vertex in mesh.Vertices) {
            Point displacement = vertex.Fixed ? Zero : baseline.Displacement(
                n, vertex.I, vertex.J, n - vertex.I - vertex.J, vertex.Initial, powers);
            result.Add(vertex.I == 0, vertex.Orbit, SquaredNorm(displacement - vertex.Target), SquaredNorm(vertex.Target));
        }
        return result;
    }

    private static double SquaredNorm(Point vector) {
        double x = (double)vector.X, y = (double)vector.Y, z = (double)vector.Z;
        return x*x + y*y + z*z;
    }

    private static RangeSummary Summarize(int first, Comparison[] cases) =>
        new(first, first + cases.Length - 1,
            SummarizeModel(cases.Select(c => c.Baseline)),
            SummarizeModel(cases.Select(c => c.Interpolation)),
            SummarizeModel(cases.Select(c => c.ConstantResolution)),
            SummarizeModel(cases.Select(c => c.ReciprocalResolution)));

    private static ModelSummary SummarizeModel(IEnumerable<Errors> cases) =>
        new(ErrorTotals.Combine(cases.Select(c => c.All)),
            ErrorTotals.Combine(cases.Select(c => c.Boundary)),
            ErrorTotals.Combine(cases.Select(c => c.Interior)));

    private sealed record Coefficients(int SpatialDegree, int ResolutionDegree, string ResolutionVariable,
                                       int[] SpatialDegreesByResolution, IEnumerable<string> Fx, IEnumerable<string> Fy);
    private sealed record Comparison(Errors Baseline, Errors Interpolation, Errors ConstantResolution, Errors ReciprocalResolution);
    private sealed record RangeSummary(int FirstN, int LastN, ModelSummary Baseline,
                                       ModelSummary Interpolation, ModelSummary ConstantResolution, ModelSummary ReciprocalResolution);
    private sealed record ModelSummary(Metrics All, Metrics Boundary, Metrics Interior);
    private sealed record Metrics(double Rms, double Maximum, double RelativeRmsPercent);

    private sealed class Errors {
        public ErrorTotals All { get; } = new();
        public ErrorTotals Boundary { get; } = new();
        public ErrorTotals Interior { get; } = new();

        public void Add(bool boundary, int orbit, double errorSq, double targetSq) {
            All.Add(orbit, errorSq, targetSq);
            (boundary ? Boundary : Interior).Add(orbit, errorSq, targetSq);
        }
    }

    private sealed class ErrorTotals {
        private int count;
        private double error, target, maximum;

        public void Add(int orbit, double errorSq, double targetSq) {
            count += orbit;
            error += orbit*errorSq;
            target += orbit*targetSq;
            maximum = Math.Max(maximum, errorSq);
        }

        public static Metrics Combine(IEnumerable<ErrorTotals> cases) {
            double errorSq = 0, targetSq = 0, maximumSq = 0;
            int count = 0;
            foreach (ErrorTotals mesh in cases) {
                errorSq += mesh.error / mesh.count;
                targetSq += mesh.target / mesh.count;
                maximumSq = Math.Max(maximumSq, mesh.maximum);
                count++;
            }
            return new Metrics(Math.Sqrt(errorSq / count), Math.Sqrt(maximumSq), 100*Math.Sqrt(errorSq / targetSq));
        }
    }
}
