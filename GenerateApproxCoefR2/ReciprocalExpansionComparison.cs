using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;
using Term = GenerateApproxCoefR2.SquareNormalEquations.Term;

namespace GenerateApproxCoefR2;

internal static partial class InterpolationComparison {
    private const int ExpansionBaseDegree = 8;
    private const int ExpansionDenominatorDegree = 3;
    private const int ExpansionMaxOrder = 4;
    private static readonly int[] ExpansionWeights = [0, 2, 4, 6, 8, 10];

    public static void RunExpansion(string input, string validation, string output) {
        output = Path.GetFullPath(output);
        if (Enumerable.Range(FirstN, LastN - FirstN + 1).Any(n => SamePath(output, MeshPath(input, n))) ||
            Enumerable.Range(LastN + 1, ValidationLastN - LastN).Any(n => SamePath(output, MeshPath(validation, n)))) {
            throw new ArgumentException("Choose an expansion output file separate from the input meshes.");
        }

        SelectionMesh[] training = new SelectionMesh[LastN - FirstN + 1];
        RationalNormalEquations.SpatialMoments[] moments = new RationalNormalEquations.SpatialMoments[training.Length];
        Console.WriteLine($"Accumulating 8/3 expansion equations on N={FirstN}..{LastN}.");
        Parallel.For(0, training.Length, Workers, index => {
            Mesh mesh = Load(input, FirstN + index);
            training[index] = PrepareSelectionAtDegree(mesh, ExpansionBaseDegree);
            moments[index] = RationalMoments(mesh, ExpansionBaseDegree);
        });

        int split = SelectionFirstN - FirstN;
        SelectionMesh[] selection = training[split..];
        int[][] profiles = [.. ExpansionProfiles([ExpansionBaseDegree])];
        List<RationalCandidate> candidates = [];
        Console.WriteLine($"Comparing {profiles.Length} strictly decreasing degree profiles on N={SelectionFirstN}..{LastN}.");
        foreach (int weight in ExpansionWeights) {
            RationalNormalEquations fit = new(moments.AsSpan(0, split), FirstN, weight, ExpansionBaseDegree);
            RationalAttempt[] attempts = new RationalAttempt[profiles.Length];
            Parallel.For(0, profiles.Length, Workers, index => {
                int[] degrees = profiles[index];
                RationalParameters parameters = new(degrees, ExpansionDenominatorDegree, weight);
                try {
                    var system = fit.ForSelection(SquareNormalEquations.Terms(degrees));
                    attempts[index] = EvaluateRational(parameters, system, selection, ExpansionBaseDegree);
                }
                catch (InvalidOperationException) {
                    attempts[index] = new RationalAttempt("numerical_failure");
                }
            });
            RationalCandidate[] feasible = [.. attempts.Select(a => a.Candidate).OfType<RationalCandidate>()];
            candidates.AddRange(feasible);
            Console.WriteLine($"Weight exponent {weight}: {feasible.Length}/{profiles.Length} feasible profiles.");
        }

        RationalCandidate[] ranked = [.. candidates.OrderBy(c => c.Selection.All.RelativeRmsPercent)
            .ThenBy(c => c.Coefficients)];
        List<RationalResult> models = [];
        Dictionary<int, RationalNormalEquations> full = [];
        HashSet<RationalCandidate> attempted = [];
        for (int order = 0; order <= ExpansionMaxOrder; order++) {
            AddResult($"through_order_{order}", ranked.Where(c => c.NumeratorDegrees.Length == order + 1),
                moments, full, attempted, models, ExpansionBaseDegree);
        }
        AddResult("equal_mesh_weights", ranked.Where(c => c.WeightPower == 0),
            moments, full, attempted, models, ExpansionBaseDegree);
        if (models.Count == 0) {
            throw new InvalidOperationException("No expansion retained a certified spatial denominator after refitting.");
        }

        Term[] p0 = SquareNormalEquations.Terms([ExpansionBaseDegree]);
        SpatialTerm[] q = SpatialTerm.ThroughDegree(ExpansionDenominatorDegree);
        var (fixedX, fixedY, fixedQ) = RationalNormalEquations.FixedSpatial(moments[^1]).Refit(p0, q);
        RationalField fixed128 = new(p0, Array.ConvertAll(fixedX, x => (double)x), p0,
            Array.ConvertAll(fixedY, y => (double)y), q, Array.ConvertAll(fixedQ, d => (double)d));
        if (fixed128.DenominatorLowerBound(MinimumDenominator) is null) {
            throw new InvalidOperationException("The N=128 reference did not retain a certified spatial denominator.");
        }
        RationalField[] fields = [fixed128, .. models.Select(m => m.Field)];

        Errors[][] trainingErrors = new Errors[training.Length][];
        Parallel.For(0, training.Length, Workers, index => {
            trainingErrors[index] = MeasureRational(training[index], fields, ExpansionBaseDegree);
        });
        Console.WriteLine($"Validating refitted models on N={LastN + 1}..{ValidationLastN}.");
        Errors[][] validationErrors = new Errors[ValidationLastN - LastN][];
        Parallel.For(0, validationErrors.Length, Workers, index => {
            Mesh mesh = Load(validation, LastN + 1 + index);
            validationErrors[index] = MeasureRational(PrepareSelectionAtDegree(mesh, ExpansionBaseDegree),
                fields, ExpansionBaseDegree);
        });

        var summaries = fields.Select((field, index) => new {
            field.CoefficientCount,
            Training = SummarizeModel(trainingErrors.Select(row => row[index])),
            CoarseTraining = SummarizeModel(trainingErrors.Take(16 - FirstN + 1).Select(row => row[index])),
            Validation = SummarizeModel(validationErrors.Select(row => row[index])),
        }).ToArray();
        WriteReport(output, new {
            ReciprocalPowerScale = SquareInterpolation.ReciprocalPowerScale,
            FitMantissaBits = 512,
            BaseNumeratorDegree = ExpansionBaseDegree,
            DenominatorDegree = ExpansionDenominatorDegree,
            MaximumReciprocalOrder = ExpansionMaxOrder,
            WeightPowers = ExpansionWeights,
            MinimumDenominator,
            TrainingFirstN = FirstN,
            TrainingLastN = LastN,
            CoarseTrainingLastN = 16,
            SelectionFirstN,
            ValidationFirstN = LastN + 1,
            ValidationLastN,
            Fixed128Reference = summaries[0],
            TrialCount = profiles.Length*ExpansionWeights.Length,
            Candidates = ranked,
            Models = models.Select((model, i) => new {
                model.Label,
                model.Candidate,
                model.LowerBound,
                Fx = DescribeRationalTerms(model.Field.XTerms, model.X),
                Fy = DescribeRationalTerms(model.Field.YTerms, model.Y),
                Denominator = model.Field.DenominatorTerms.Select((term, j) =>
                    new DenominatorCoefficient(term.A, term.B, Program.Format(model.Q[j]))),
                Errors = summaries[i + 1],
            }),
        });
        Console.WriteLine(FormattableString.Invariant(
            $"Fixed N=128 reference: {fixed128.CoefficientCount} coefficients, validation RMS {summaries[0].Validation.All.RelativeRmsPercent:G8}%."));
        for (int i = 0; i < models.Count; i++) {
            RationalResult model = models[i];
            Console.WriteLine(FormattableString.Invariant(
                $"{model.Label}: degrees [{string.Join(",", model.Candidate.NumeratorDegrees)}], weight p={model.Candidate.WeightPower}, {model.Field.CoefficientCount} coefficients, validation RMS {summaries[i + 1].Validation.All.RelativeRmsPercent:G8}%."));
        }
        Console.WriteLine($"Saved {output}");
    }

    private static IEnumerable<int[]> ExpansionProfiles(int[] degrees) {
        yield return degrees;
        if (degrees.Length - 1 == ExpansionMaxOrder) {
            yield break;
        }
        for (int next = degrees[^1] - 1; next >= 0; next--) {
            foreach (int[] profile in ExpansionProfiles([.. degrees, next])) {
                yield return profile;
            }
        }
    }
}
