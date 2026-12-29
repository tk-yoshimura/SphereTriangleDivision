using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;
using Term = GenerateApproxCoefR2.SquareNormalEquations.Term;

namespace GenerateApproxCoefR2;

internal static partial class InterpolationComparison {
    private const int CompactSpatialDegree = 12;
    private const int CompactResolutionDegree = 4;
    private const int CompactSpatialCount = (CompactSpatialDegree + 1) * (CompactSpatialDegree + 2) / 2;
    private const int CompactMinimumCount = 250;
    private const int CompactCheckpoint = 12;

    private sealed record SystemFit(LeastSquares Fit, LeastSquares Selection, Real[] Coefficients, Real[,] Factor, Real[] Norm) {
        public ReciprocalPruning Prune(Term[] terms, bool useSelection) =>
            new(terms, Coefficients, Factor, Norm, Selection, useSelection);
    }

    private sealed record Support(int[] X, int[] Y) {
        public int Count => X.Length + Y.Length;
    }

    private sealed record CompactCandidate(string Path, Support Support, ModelSummary Selection);
    private sealed record CompactFit(Term[] Terms, Support Support, Real[] X, Real[] Y) {
        public SquareInterpolation.Field AtResolution(int n) {
            Real[] h = SquareInterpolation.ResolutionBasis(n, CompactResolutionDegree, ResolutionVariable.ReciprocalPower);
            return new SquareInterpolation.Field(CompactSpatialDegree, Contract(Support.X, X, h), Contract(Support.Y, Y, h));
        }

        private Real[] Contract(int[] indices, Real[] coefficients, Real[] h) {
            Real[] spatial = new Real[CompactSpatialCount];
            Array.Fill(spatial, Real.Zero);
            for (int i = 0; i < indices.Length; i++) {
                Term term = Terms[indices[i]];
                int index = SquareInterpolation.SpatialIndex(term.A, term.B);
                spatial[index] += h[term.R] * coefficients[i];
            }
            return spatial;
        }
    }

    private sealed record SelectionVertex(double[] Basis, double UFactor, double VFactor, double V,
                                          double TargetFx, double TargetDx, double TargetSq, int Orbit, bool Boundary);
    private sealed record SelectionMesh(int N, SelectionVertex[] Vertices);
    private sealed record CompactTerm(int UDegree, int VDegree, int InversePower, string Coefficient);

    public static void RunCompact(string input, string validation, string output) {
        output = Path.GetFullPath(output);
        if (Enumerable.Range(FirstN, LastN - FirstN + 1).Any(n => SamePath(output, MeshPath(input, n))) ||
            Enumerable.Range(LastN + 1, ValidationLastN - LastN).Any(n => SamePath(output, MeshPath(validation, n))) ||
            SamePath(output, "GenerateApproxCoefR2/interpolation.json") || SamePath(output, "GenerateApproxCoef/coefficients.json") ||
            SamePath(output, "GenerateApproxCoefR2/coefficients.json")) {
            throw new ArgumentException("Choose a separate output file for the compact experiment.");
        }

        Console.WriteLine($"Accumulating spatial equations from N={FirstN}..{LastN}.");
        Mesh[] training = new Mesh[LastN - FirstN + 1];
        SquareNormalEquations.Spatial[] spatial = new SquareNormalEquations.Spatial[training.Length];
        Parallel.For(0, training.Length, Workers, index => {
            Mesh mesh = Load(input, FirstN + index);
            training[index] = mesh;
            spatial[index] = FitSpatial(mesh, CompactSpatialDegree);
        });

        int split = SelectionFirstN - FirstN;
        SquareBasis basis = new(CompactSpatialDegree, CompactResolutionDegree, ResolutionVariable.ReciprocalPower);
        Term[] terms = SquareNormalEquations.Terms(basis.BlockDegrees());
        SquareNormalEquations trainingEquations = new(spatial.AsSpan(0, split), FirstN, basis);
        SquareNormalEquations selectionEquations = new(spatial.AsSpan(split), SelectionFirstN, basis);
        SystemFit x = Build(terms, trainingEquations, selectionEquations, xComponent: true);
        SystemFit y = Build(terms, trainingEquations, selectionEquations, xComponent: false);
        SelectionMesh[] check = [.. training.Skip(split).Select(PrepareSelection)];

        int[] all = [.. Enumerable.Range(0, terms.Length)];
        Support fullSupport = new(all, all);
        CompactCandidate full = new("full", fullSupport, Score(check, fullSupport, x.Coefficients, y.Coefficients));
        List<CompactCandidate> candidates = [full];
        Console.WriteLine($"Selecting explicit inverse powers and sparse supports on N={SelectionFirstN}..{LastN}.");
        for (int degree = 1; degree < CompactResolutionDegree; degree++) {
            int[] indices = [.. all.Where(i => terms[i].R <= degree)];
            Support support = new(indices, indices);
            candidates.Add(new CompactCandidate($"powers_through_{degree}", support,
                Score(check, support, x.Fit.Restrict(indices).Solve(), y.Fit.Restrict(indices).Solve())));
        }
        Explore(check, terms, x, y, useSelection: false, candidates);
        Explore(check, terms, x, y, useSelection: true, candidates);

        List<CompactCandidate> chosen = [full];
        foreach (double tolerance in new[] { 1.0, 1.05, 1.25, 2.0 }) {
            CompactCandidate candidate = candidates.Where(c => Within(c.Selection, full.Selection, tolerance))
                .OrderBy(c => c.Support.Count).ThenBy(c => c.Selection.All.RelativeRmsPercent).First();
            if (!chosen.Contains(candidate)) {
                chosen.Add(candidate);
            }
        }
        CompactCandidate mostAccurate = candidates.MinBy(c => c.Selection.All.RelativeRmsPercent)!;
        if (!chosen.Contains(mostAccurate)) {
            chosen.Add(mostAccurate);
        }

        Console.WriteLine($"Refitting supports of {string.Join(", ", chosen.Select(c => c.Support.Count))} coefficients on N={FirstN}..{LastN}.");
        SquareNormalEquations final = new(spatial, FirstN, basis);
        LeastSquares fullX = final.Build(terms, xComponent: true), fullY = final.Build(terms, xComponent: false);
        CompactFit[] models = [.. chosen.Select(c => new CompactFit(terms, c.Support,
            fullX.Restrict(c.Support.X).Solve(), fullY.Restrict(c.Support.Y).Solve()))];

        Errors[][] trainErrors = new Errors[training.Length][];
        Parallel.For(0, training.Length, Workers, index => {
            trainErrors[index] = MeasureCompact(training[index], models);
        });
        Console.WriteLine($"Validating each refitted support on N={LastN + 1}..{ValidationLastN}.");
        Errors[][] validationErrors = new Errors[ValidationLastN - LastN][];
        Parallel.For(0, validationErrors.Length, Workers, index => {
            validationErrors[index] = MeasureCompact(Load(validation, LastN + 1 + index), models);
        });

        var results = chosen.Select((candidate, index) => new {
            Candidate = DescribeCompactCandidate(candidate, terms),
            Fx = DescribeTerms(terms, candidate.Support.X, models[index].X),
            Fy = DescribeTerms(terms, candidate.Support.Y, models[index].Y),
            Training = SummarizeModel(trainErrors.Select(row => row[index])),
            Validation = SummarizeModel(validationErrors.Select(row => row[index])),
        }).ToArray();
        WriteReport(output, new {
            MantissaBits = 512,
            ReciprocalPowerScale = SquareInterpolation.ReciprocalPowerScale,
            TrainingFirstN = FirstN,
            SelectionFirstN,
            TrainingLastN = LastN,
            ValidationFirstN = LastN + 1,
            ValidationLastN,
            Candidates = candidates.Select(c => DescribeCompactCandidate(c, terms)),
            Models = results,
        });

        Console.WriteLine("Validation relative RMS over the whole plane");
        for (int i = 0; i < results.Length; i++) {
            Console.WriteLine(FormattableString.Invariant(
                $"  {chosen[i].Support.Count} coefficients  {results[i].Validation.All.RelativeRmsPercent:G6}%"));
        }
        Console.WriteLine($"Saved {output}");
    }

    private static SystemFit Build(Term[] terms, SquareNormalEquations train, SquareNormalEquations selection, bool xComponent) {
        LeastSquares fit = train.Build(terms, xComponent);
        Real[] coefficients = fit.Solve(out Real[,] factor, out Real[] norm);
        return new SystemFit(fit, selection.Build(terms, xComponent), coefficients, factor, norm);
    }

    private static void Explore(SelectionMesh[] meshes, Term[] terms, SystemFit x, SystemFit y, bool useSelection,
                                List<CompactCandidate> candidates) {
        string path = useSelection ? "selection_loss" : "training_loss";
        ReciprocalPruning xp = x.Prune(terms, useSelection), yp = y.Prune(terms, useSelection);
        int total = 2 * terms.Length;
        for (int remaining = total - 1; remaining >= CompactMinimumCount; remaining--) {
            var (ix, dx) = xp.BestRemoval();
            var (iy, dy) = yp.BestRemoval();
            if (ix < 0 && iy < 0) {
                break;
            }
            if (ix >= 0 && (iy < 0 || 3*dx <= dy)) {
                xp.Remove(ix);
            }
            else {
                yp.Remove(iy);
            }
            if ((total - remaining) % CompactCheckpoint == 0 || remaining == CompactMinimumCount) {
                var (xIndices, xCoefficients) = xp.Snapshot();
                var (yIndices, yCoefficients) = yp.Snapshot();
                Support support = new(xIndices, yIndices);
                candidates.Add(new CompactCandidate(path, support, Score(meshes, support, xCoefficients, yCoefficients)));
            }
        }
        Console.WriteLine($"Finished {path} pruning.");
    }

    private static bool Within(ModelSummary candidate, ModelSummary reference, double tolerance) =>
        candidate.All.RelativeRmsPercent <= tolerance * reference.All.RelativeRmsPercent &&
        candidate.Boundary.RelativeRmsPercent <= tolerance * reference.Boundary.RelativeRmsPercent &&
        candidate.Interior.RelativeRmsPercent <= tolerance * reference.Interior.RelativeRmsPercent;

    private static SelectionMesh PrepareSelection(Mesh mesh) => PrepareSelectionAtDegree(mesh, CompactSpatialDegree);

    private static SelectionMesh PrepareSelectionAtDegree(Mesh mesh, int degree) =>
        new(mesh.N, [.. mesh.Vertices.Select(vertex => {
            var (fx, _) = SquareInterpolation.ToField(vertex.Square, vertex.Target);
            double[] basis = Array.ConvertAll(SquareInterpolation.SpatialBasis(vertex.Square, degree), v => (double)v);
            return new SelectionVertex(basis, (double)vertex.Square.XFactor, (double)vertex.Square.YFactor,
                (double)vertex.Square.V, (double)fx, (double)vertex.Target.X, SquaredNorm(vertex.Target),
                vertex.Orbit, vertex.I == 0);
        })]);

    private static ModelSummary Score(SelectionMesh[] meshes, Support support, Real[] x, Real[] y) =>
        Score(meshes, support, Array.ConvertAll(x, v => (double)v), Array.ConvertAll(y, v => (double)v));

    private static ModelSummary Score(SelectionMesh[] meshes, Support support, double[] x, double[] y) {
        Errors[] errors = new Errors[meshes.Length];
        Parallel.For(0, meshes.Length, Workers, index => {
            SelectionMesh mesh = meshes[index];
            double[] powers = Array.ConvertAll(
                SquareInterpolation.ResolutionBasis(mesh.N, CompactResolutionDegree, ResolutionVariable.ReciprocalPower), v => (double)v);
            double[] a = Contract(support.X, x, powers), b = Contract(support.Y, y, powers);
            Errors totals = new();
            foreach (SelectionVertex vertex in mesh.Vertices) {
                double fx = 0, fy = 0;
                for (int i = 0; i < CompactSpatialCount; i++) {
                    fx += vertex.Basis[i] * a[i];
                    fy += vertex.Basis[i] * b[i];
                }
                fx *= vertex.UFactor;
                fy *= vertex.VFactor;
                double eFx = fx - vertex.TargetFx;
                double eDx = (vertex.V*fx + fy)/3 - vertex.TargetDx;
                totals.Add(vertex.Boundary, vertex.Orbit, 0.5*eFx*eFx + 1.5*eDx*eDx, vertex.TargetSq);
            }
            errors[index] = totals;
        });
        return SummarizeModel(errors);
    }

    private static double[] Contract(int[] indices, double[] coefficients, double[] powers) {
        double[] spatial = new double[CompactSpatialCount];
        for (int i = 0; i < indices.Length; i++) {
            int index = indices[i];
            spatial[index % CompactSpatialCount] += coefficients[i] * powers[index / CompactSpatialCount];
        }
        return spatial;
    }

    private static Errors[] MeasureCompact(Mesh mesh, CompactFit[] models) {
        SquareInterpolation.Field[] fields = [.. models.Select(m => m.AtResolution(mesh.N))];
        Errors[] errors = [.. fields.Select(_ => new Errors())];
        foreach (Vertex vertex in mesh.Vertices) {
            double targetSq = SquaredNorm(vertex.Target);
            Real[] basis = SquareInterpolation.SpatialBasis(vertex.Square, CompactSpatialDegree);
            for (int i = 0; i < fields.Length; i++) {
                double errorSq = SquaredNorm(fields[i].Displacement(vertex.Square, basis) - vertex.Target);
                errors[i].Add(vertex.I == 0, vertex.Orbit, errorSq, targetSq);
            }
        }
        return errors;
    }

    private static object DescribeCompactCandidate(CompactCandidate candidate, Term[] terms) => new {
        candidate.Path,
        Coefficients = candidate.Support.Count,
        FxByPower = CountByPower(terms, candidate.Support.X),
        FyByPower = CountByPower(terms, candidate.Support.Y),
        candidate.Selection,
    };

    private static int[] CountByPower(Term[] terms, int[] indices) {
        int[] counts = new int[CompactResolutionDegree + 1];
        foreach (int index in indices) {
            counts[terms[index].R]++;
        }
        return counts;
    }

    private static IEnumerable<CompactTerm> DescribeTerms(Term[] terms, int[] indices, Real[] coefficients) =>
        indices.Select((index, i) => {
            Term term = terms[index];
            return new CompactTerm(term.A, term.B, term.R, Program.Format(coefficients[i]));
        });
}
