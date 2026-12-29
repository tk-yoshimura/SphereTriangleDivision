using System.Text.Json;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;
using Term = GenerateApproxCoefR2.SquareNormalEquations.Term;

namespace GenerateApproxCoefR2;

internal static partial class InterpolationComparison {
    private const int RationalSpatialDegree = RationalSearch.MaxSpatialDegree;
    private const double MinimumDenominator = 0.05;

    private sealed record RationalCandidate(int[] NumeratorDegrees, int DenominatorDegree, int WeightPower,
                                            int Coefficients, double LowerBound, ModelSummary Selection);
    private sealed record RationalAttempt(string Status, RationalCandidate? Candidate = null);
    private sealed record RationalResult(string Label, RationalCandidate Candidate, RationalField Field,
                                         double LowerBound, Real[] X, Real[] Y, Real[] Q);
    private sealed record DenominatorCoefficient(int UDegree, int VDegree, string Coefficient);

    public static void RunRational(string input, string validation, string output, string compactPath, RationalSearchLimits limits) {
        if (limits.Trials < 1 || limits.MaxCoefficients < 4) {
            throw new ArgumentException("The search needs at least one trial and room for at least four coefficients.");
        }
        output = Path.GetFullPath(output);
        if (SamePath(output, compactPath) || SamePath(output, "GenerateApproxCoefR2/compact_interpolation.json") ||
            SamePath(output, "GenerateApproxCoefR2/interpolation.json") || SamePath(output, "GenerateApproxCoef/coefficients.json") ||
            SamePath(output, "GenerateApproxCoefR2/coefficients.json") ||
            Enumerable.Range(FirstN, LastN - FirstN + 1).Any(n => SamePath(output, MeshPath(input, n))) ||
            Enumerable.Range(LastN + 1, ValidationLastN - LastN).Any(n => SamePath(output, MeshPath(validation, n)))) {
            throw new ArgumentException("Choose a separate output file for the rational experiment.");
        }
        RationalField baseline = LoadCompactBaseline(compactPath);
        Console.WriteLine($"Accumulating rational model equations on N={FirstN}..{LastN}.");
        SelectionMesh[] training = new SelectionMesh[LastN - FirstN + 1];
        RationalNormalEquations.SpatialMoments[] moments = new RationalNormalEquations.SpatialMoments[training.Length];
        Parallel.For(0, training.Length, Workers, index => {
            Mesh mesh = Load(input, FirstN + index);
            training[index] = PrepareSelection(mesh);
            moments[index] = RationalMoments(mesh);
        });

        int split = SelectionFirstN - FirstN;
        SelectionMesh[] selection = training[split..];
        Dictionary<string, RationalAttempt> attempts = new(StringComparer.Ordinal);
        Dictionary<int, RationalNormalEquations> trialFits = [];

        RationalNormalEquations TrialFit(int weight) {
            if (!trialFits.TryGetValue(weight, out RationalNormalEquations? fit)) {
                fit = new RationalNormalEquations(moments.AsSpan(0, split), FirstN, weight, RationalSpatialDegree);
                trialFits.Add(weight, fit);
            }
            return fit;
        }

        Console.WriteLine($"Searching up to {limits.Trials} models on N={SelectionFirstN}..{LastN}.");
        int searchRound = 0;
        RationalTrial[] trials = RationalSearch.Explore(limits, batch => {
            RationalAttempt[] scores = new RationalAttempt[batch.Length];
            foreach (int weight in batch.Select(point => point.WeightPower).Distinct()) {
                TrialFit(weight);
            }
            var groups = Enumerable.Range(0, batch.Length).GroupBy(i => batch[i].NumeratorKey).ToArray();
            Parallel.ForEach(groups, Workers, group => {
                RationalParameters first = batch[group.First()];
                Term[] numerator = SquareNormalEquations.Terms(first.NumeratorDegrees);
                RationalNormalEquations.PolynomialSystem system;
                try {
                    system = trialFits[first.WeightPower].ForSelection(numerator);
                }
                catch (InvalidOperationException) {
                    foreach (int index in group) {
                        scores[index] = new RationalAttempt("numerical_failure");
                    }
                    return;
                }
                foreach (int index in group) {
                    scores[index] = EvaluateRational(batch[index], system, selection);
                }
            });
            for (int i = 0; i < batch.Length; i++) {
                attempts.Add(batch[i].Key, scores[i]);
            }
            Console.WriteLine($"Search round {++searchRound}: {scores.Count(s => s.Candidate is not null)}/{batch.Length} feasible trials.");
            return [.. scores.Select(s => s.Candidate?.Selection.All.RelativeRmsPercent)];
        });

        RationalCandidate[] ranked = [.. trials.Select(t => attempts[t.Parameters.Key].Candidate).OfType<RationalCandidate>()
            .OrderBy(c => c.Selection.All.RelativeRmsPercent)
            .ThenBy(c => c.Coefficients)];

        List<RationalResult> results = [];
        Dictionary<int, RationalNormalEquations> full = [];
        HashSet<RationalCandidate> attempted = [];
        var groups = new (string Label, IEnumerable<RationalCandidate> Candidates)[] {
            ("small", ranked.Where(c => c.Coefficients <= 350)),
            ("compact", ranked.Where(c => c.Coefficients <= 410)),
            ("best_selection", ranked),
            ("equal_mesh_weights", ranked.Where(c => c.WeightPower == 0)),
        };
        foreach (var (label, pool) in groups) {
            AddResult(label, pool, moments, full, attempted, results);
        }
        if (results.Count == 0) {
            throw new InvalidOperationException("No rational candidate retained a certified denominator after refitting.");
        }
        RationalCandidate compact = results.FirstOrDefault(r => r.Label == "compact")?.Candidate ?? results[0].Candidate;
        RationalParameters polynomial = new(compact.NumeratorDegrees, 0, compact.WeightPower);
        try {
            RationalAttempt match = EvaluateRational(polynomial,
                TrialFit(compact.WeightPower).ForSelection(SquareNormalEquations.Terms(polynomial.NumeratorDegrees)), selection);
            if (match.Candidate is not null) {
                AddResult("matched_polynomial", [match.Candidate], moments, full, attempted, results);
            }
        }
        catch (InvalidOperationException) {
            Console.WriteLine("The matched polynomial trial was numerically unavailable.");
        }

        RationalField[] models = [baseline, .. results.Select(r => r.Field)];
        Console.WriteLine($"Comparing the 850-coefficient reference and {results.Count} refitted candidates on N={LastN + 1}..{ValidationLastN}.");
        Errors[][] trainErrors = new Errors[training.Length][];
        Parallel.For(0, training.Length, Workers, index => {
            trainErrors[index] = MeasureRational(training[index], models);
        });
        Errors[][] validationErrors = new Errors[ValidationLastN - LastN][];
        Parallel.For(0, validationErrors.Length, Workers, index => {
            Mesh mesh = Load(validation, LastN + 1 + index);
            validationErrors[index] = MeasureRational(PrepareSelection(mesh), models);
        });

        var summaries = models.Select((model, index) => new {
            model.CoefficientCount,
            Training = SummarizeModel(trainErrors.Select(row => row[index])),
            CoarseTraining = SummarizeModel(trainErrors.Take(16 - FirstN + 1).Select(row => row[index])),
            Validation = SummarizeModel(validationErrors.Select(row => row[index])),
        }).ToArray();
        WriteReport(output, new {
            ReciprocalPowerScale = SquareInterpolation.ReciprocalPowerScale,
            FitMantissaBits = 512,
            MinimumDenominator,
            TrainingFirstN = FirstN,
            TrainingLastN = LastN,
            CoarseTrainingLastN = 16,
            SelectionFirstN,
            ValidationFirstN = LastN + 1,
            ValidationLastN,
            Baseline = summaries[0],
            Search = new {
                Method = "seeded_neighborhood",
                TrialBudget = limits.Trials,
                limits.MaxCoefficients,
                RationalSearch.MaxSpatialDegree,
                RationalSearch.MaxReciprocalDegree,
                RationalSearch.MaxDenominatorDegree,
                RationalSearch.MaxWeightPower,
                DenominatorVariables = new[] { "u", "v" },
                Trials = trials.Select(t => new {
                    t.Round,
                    t.Parameters.NumeratorDegrees,
                    t.Parameters.DenominatorDegree,
                    t.Parameters.WeightPower,
                    t.Parameters.Coefficients,
                    attempts[t.Parameters.Key].Status,
                    t.RelativeRmsPercent,
                }),
            },
            Candidates = ranked,
            ParetoFront = RationalSearch.Frontier(trials).Select(t => attempts[t.Parameters.Key].Candidate),
            Models = results.Select((result, i) => new {
                result.Label,
                result.Candidate,
                result.LowerBound,
                Fx = DescribeRationalTerms(result.Field.XTerms, result.X),
                Fy = DescribeRationalTerms(result.Field.YTerms, result.Y),
                Denominator = result.Field.DenominatorTerms.Select((term, j) =>
                    new DenominatorCoefficient(term.A, term.B, Program.Format(result.Q[j]))),
                Errors = summaries[i + 1],
            }),
        });
        Console.WriteLine("Validation relative RMS over the whole plane");
        foreach (var summary in summaries) {
            Console.WriteLine(FormattableString.Invariant(
                $"  {summary.CoefficientCount} coefficients  {summary.Validation.All.RelativeRmsPercent:G6}%"));
        }
        Console.WriteLine($"Saved {output}");
    }

    private static RationalAttempt EvaluateRational(RationalParameters point, RationalNormalEquations.PolynomialSystem system,
                                                     SelectionMesh[] selection, int spatialDegree = RationalSpatialDegree) {
        RationalField model;
        try {
            model = system.Fit(SpatialTerm.ThroughDegree(point.DenominatorDegree));
        }
        catch (InvalidOperationException) {
            return new RationalAttempt("numerical_failure");
        }
        if (model.DenominatorLowerBound(MinimumDenominator) is not double bound) {
            return new RationalAttempt("denominator_unverified");
        }
        ModelSummary score = SummarizeModel(selection.Select(mesh => MeasureRational(mesh, [model], spatialDegree)[0]));
        if (!double.IsFinite(score.All.RelativeRmsPercent)) {
            return new RationalAttempt("nonfinite_error");
        }
        return new RationalAttempt("feasible", new RationalCandidate(point.NumeratorDegrees, point.DenominatorDegree,
            point.WeightPower, model.CoefficientCount, bound, score));
    }

    private static void AddResult(string label, IEnumerable<RationalCandidate> candidates,
                                  RationalNormalEquations.SpatialMoments[] moments,
                                  Dictionary<int, RationalNormalEquations> full, HashSet<RationalCandidate> attempted,
                                  List<RationalResult> results, int spatialDegree = RationalSpatialDegree) {
        foreach (RationalCandidate candidate in candidates) {
            if (results.Any(r => r.Candidate == candidate)) {
                return;
            }
            if (!attempted.Add(candidate)) {
                continue;
            }
            if (!full.TryGetValue(candidate.WeightPower, out RationalNormalEquations? equations)) {
                equations = new RationalNormalEquations(moments, FirstN, candidate.WeightPower, spatialDegree);
                full.Add(candidate.WeightPower, equations);
            }
            Term[] p = SquareNormalEquations.Terms(candidate.NumeratorDegrees);
            SpatialTerm[] q = SpatialTerm.ThroughDegree(candidate.DenominatorDegree);
            try {
                var (x, y, d) = equations.Refit(p, q);
                RationalField field = new(p, Array.ConvertAll(x, v => (double)v), p, Array.ConvertAll(y, v => (double)v),
                    q, Array.ConvertAll(d, v => (double)v));
                if (field.DenominatorLowerBound(MinimumDenominator) is double bound) {
                    results.Add(new RationalResult(label, candidate, field, bound, x, y, d));
                    Console.WriteLine($"Refitted {label} with {field.CoefficientCount} coefficients.");
                    return;
                }
            }
            catch (InvalidOperationException ex) {
                Console.WriteLine($"Skipped {label} with {candidate.Coefficients} coefficients. {ex.Message}");
            }
        }
    }

    private static RationalNormalEquations.SpatialMoments RationalMoments(Mesh mesh, int degree = RationalSpatialDegree) {
        RationalNormalEquations.SpatialMoments result = new(SquareInterpolation.SpatialCount(2*degree));
        Real unit = (Real)1 / mesh.Vertices.Sum(v => v.Orbit);
        foreach (Vertex vertex in mesh.Vertices) {
            if (!vertex.Fixed) {
                var (fx, fy) = SquareInterpolation.ToField(vertex.Square, vertex.Target);
                Real[] basis = SquareInterpolation.SpatialBasis(vertex.Square, 2*degree);
                result.Add(basis, unit*vertex.Orbit, vertex.Square.XFactor, vertex.Square.YFactor, fx, fy);
            }
        }
        return result;
    }

    private static Errors[] MeasureRational(SelectionMesh mesh, RationalField[] models, int degree = RationalSpatialDegree) {
        var fields = models.Select(model => model.AtResolution(mesh.N, degree)).ToArray();
        Errors[] errors = [.. models.Select(_ => new Errors())];
        for (int m = 0; m < fields.Length; m++) {
            var (x, y, d) = fields[m];
            foreach (SelectionVertex vertex in mesh.Vertices) {
                double fx = 0, fy = 0, q = 0;
                for (int i = 0; i < vertex.Basis.Length; i++) {
                    double a = vertex.Basis[i];
                    fx += a*x[i];
                    fy += a*y[i];
                    q += a*d[i];
                }
                fx *= vertex.UFactor/q;
                fy *= vertex.VFactor/q;
                double eFx = fx - vertex.TargetFx, eDx = (vertex.V*fx + fy)/3 - vertex.TargetDx;
                errors[m].Add(vertex.Boundary, vertex.Orbit, 0.5*eFx*eFx + 1.5*eDx*eDx, vertex.TargetSq);
            }
        }
        return errors;
    }

    private static RationalField LoadCompactBaseline(string path) {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(path));
        JsonElement report = document.RootElement;
        if (report.GetProperty("reciprocal_power_scale").GetInt32() != SquareInterpolation.ReciprocalPowerScale) {
            throw new ArgumentException("The compact model uses a different inverse-resolution scale.");
        }
        JsonElement model = report.GetProperty("models").EnumerateArray()
            .FirstOrDefault(row => row.GetProperty("candidate").GetProperty("coefficients").GetInt32() == 850);
        if (model.ValueKind == JsonValueKind.Undefined) {
            throw new ArgumentException("The compact report is missing the 850-coefficient reference model.");
        }
        var (xTerms, x) = ReadTerms(model, "fx");
        var (yTerms, y) = ReadTerms(model, "fy");
        return new RationalField(xTerms, x, yTerms, y, [], []);
    }

    private static (Term[] Terms, double[] Values) ReadTerms(JsonElement model, string name) {
        JsonElement[] entries = [.. model.GetProperty(name).EnumerateArray()];
        Term[] terms = [.. entries.Select(e => new Term(e.GetProperty("u_degree").GetInt32(),
            e.GetProperty("v_degree").GetInt32(), e.GetProperty("inverse_power").GetInt32()))];
        double[] values = [.. entries.Select(e => (double)Real.Parse(e.GetProperty("coefficient").GetString()!))];
        if (terms.Any(t => t.A < 0 || t.B < 0 || t.A + t.B > RationalSpatialDegree || t.R < 0 || t.R > 4) ||
            values.Any(v => !double.IsFinite(v))) {
            throw new ArgumentException("The compact report contains terms outside the supported degrees.");
        }
        return (terms, values);
    }

    private static IEnumerable<CompactTerm> DescribeRationalTerms(Term[] terms, Real[] coefficients) =>
        terms.Select((t, i) => new CompactTerm(t.A, t.B, t.R, Program.Format(coefficients[i])));
}
