using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;
using SpatialModel = GenerateApproxCoefR2.RationalNormalEquations.SpatialModel;

namespace GenerateApproxCoefR2;

internal static partial class InterpolationComparison {
    private const int SpatialFitN = 128;
    private const int SpatialValidationN = 96;
    private const int SpatialNumeratorLimit = 32;
    private const int SpatialDenominatorLimit = 8;

    private sealed record SpatialSample(Vertex Vertex, Real[] Basis, Real TargetFx, double TargetSquared);
    private readonly record struct SpatialShape(int NumeratorDegree, int DenominatorDegree) {
        public int Coefficients => 2*SquareInterpolation.SpatialCount(NumeratorDegree) +
            SquareInterpolation.SpatialCount(DenominatorDegree) - 1;
    }

    private sealed record SpatialScore(double LowerBound, ModelSummary Error);
    private sealed record SpatialValidation(SpatialShape Shape, SpatialModel Model, SpatialScore Validation);

    public static void RunFixedSpatial(string trainingPath, string validationPath, string output) {
        output = Path.GetFullPath(output);
        if (SamePath(output, trainingPath) || SamePath(output, validationPath)) {
            throw new ArgumentException("Choose an output file separate from the input meshes.");
        }

        Console.WriteLine($"Reading {trainingPath} for the spatial fit and {validationPath} for validation.");
        Mesh training = LoadMesh(trainingPath, SpatialFitN);
        Mesh validation = LoadMesh(validationPath, SpatialValidationN);
        var (fullMoments, subsetMoments) = SpatialMoments(training);
        SpatialSample[] trainingSamples = PrepareSpatial(training);
        SpatialSample[] heldOut = [.. trainingSamples.Where(sample => IsHeldOut(sample.Vertex))];
        SpatialSample[] validationSamples = PrepareSpatial(validation);

        Console.WriteLine($"Selecting degrees on {heldOut.Length} held-out representatives at N={SpatialFitN}.");
        Dictionary<SpatialShape, SpatialScore> selection = [];
        foreach (SpatialModel model in RationalNormalEquations.FixedSpatial(subsetMoments)
                     .SweepSpatial(SpatialNumeratorLimit, SpatialDenominatorLimit)) {
            if (model.DenominatorLowerBound(MinimumDenominator) is double bound) {
                selection.Add(Shape(model), new SpatialScore(bound, MeasureSpatial(heldOut, model)));
            }
        }

        Console.WriteLine($"Refitting the candidates at N={SpatialFitN} and evaluating at N={SpatialValidationN}.");
        List<SpatialValidation> validated = [];
        foreach (SpatialModel model in RationalNormalEquations.FixedSpatial(fullMoments)
                     .SweepSpatial(SpatialNumeratorLimit, SpatialDenominatorLimit)) {
            if (model.DenominatorLowerBound(MinimumDenominator) is double bound) {
                validated.Add(new SpatialValidation(Shape(model), model,
                    new SpatialScore(bound, MeasureSpatial(validationSamples, model))));
            }
        }

        var ranked = validated.Where(c => selection.ContainsKey(c.Shape))
            .OrderBy(c => selection[c.Shape].Error.All.RelativeRmsPercent)
            .ThenBy(c => c.Shape.Coefficients).ToArray();
        if (ranked.Length == 0) {
            throw new InvalidOperationException("No spatial candidate passed the fit and denominator checks.");
        }
        SpatialValidation best128 = ranked[0];
        double tolerance = 1.05*selection[best128.Shape].Error.All.RelativeRmsPercent;
        SpatialValidation compact = ranked.Where(c => selection[c.Shape].Error.All.RelativeRmsPercent <= tolerance)
            .MinBy(c => c.Shape.Coefficients)!;
        SpatialValidation best96 = validated.OrderBy(c => c.Validation.Error.All.RelativeRmsPercent)
            .ThenBy(c => c.Shape.Coefficients).First();
        SpatialValidation bestPolynomial = ranked.First(c => c.Shape.DenominatorDegree == 0);

        var choices = new[] {
            (Label: "best_held_out_128", Candidate: best128),
            (Label: "smallest_within_five_percent_128", Candidate: compact),
            (Label: "best_validation_96", Candidate: best96),
            (Label: "best_polynomial_128", Candidate: bestPolynomial),
        };
        Dictionary<SpatialShape, ModelSummary> trainingScores = choices.Select(c => c.Candidate)
            .DistinctBy(c => c.Shape).ToDictionary(c => c.Shape, c => MeasureSpatial(trainingSamples, c.Model));
        Dictionary<SpatialShape, SpatialScore> validationScores = validated.ToDictionary(c => c.Shape, c => c.Validation);
        var trials = from p in Enumerable.Range(0, SpatialNumeratorLimit + 1)
                     from q in Enumerable.Range(0, SpatialDenominatorLimit + 1)
                     let shape = new SpatialShape(p, q)
                     select new {
                         Shape = shape,
                         HeldOut128 = selection.GetValueOrDefault(shape),
                         Validation96 = validationScores.GetValueOrDefault(shape),
                     };
        WriteReport(output, new {
            TrainingFile = trainingPath,
            ValidationFile = validationPath,
            TrainingN = SpatialFitN,
            ValidationN = SpatialValidationN,
            FitMantissaBits = 512,
            HeldOutRule = "(i + 2*j) % 5 == 0",
            TrainingRepresentatives = trainingSamples.Length,
            HeldOutRepresentatives = heldOut.Length,
            ValidationRepresentatives = validationSamples.Length,
            MinimumDenominator,
            MaxNumeratorDegree = SpatialNumeratorLimit,
            MaxDenominatorDegree = SpatialDenominatorLimit,
            Trials = trials,
            Models = choices.Select(choice => {
                SpatialValidation c = choice.Candidate;
                return new {
                    choice.Label,
                    c.Shape,
                    HeldOut128 = selection.GetValueOrDefault(c.Shape),
                    Training128 = trainingScores[c.Shape],
                    Validation96 = c.Validation,
                    Fx = SpatialCoefficients(c.Model.X, c.Model.NumeratorDegree, false),
                    Fy = SpatialCoefficients(c.Model.Y, c.Model.NumeratorDegree, false),
                    Denominator = SpatialCoefficients(c.Model.Q, c.Model.DenominatorDegree, true),
                };
            }),
        });

        foreach (var (label, candidate) in choices) {
            SpatialShape shape = candidate.Shape;
            double? heldOutRms = selection.GetValueOrDefault(shape)?.Error.All.RelativeRmsPercent;
            Console.WriteLine(FormattableString.Invariant(
                $"{label}: P={shape.NumeratorDegree}, Q={shape.DenominatorDegree}, {shape.Coefficients} coefficients, held-out N=128 {heldOutRms:G8}%, N=96 {candidate.Validation.Error.All.RelativeRmsPercent:G8}%."));
        }
        Console.WriteLine($"Saved {output}");
    }

    private static SpatialShape Shape(SpatialModel model) => new(model.NumeratorDegree, model.DenominatorDegree);

    private static bool IsHeldOut(Vertex vertex) => (vertex.I + 2*vertex.J) % 5 == 0;

    private static (RationalNormalEquations.SpatialMoments Full, RationalNormalEquations.SpatialMoments Subset)
        SpatialMoments(Mesh mesh) {
        int size = SquareInterpolation.SpatialCount(2*SpatialNumeratorLimit);
        RationalNormalEquations.SpatialMoments full = new(size), subset = new(size);
        foreach (Vertex vertex in mesh.Vertices) {
            if (vertex.Fixed) {
                continue;
            }
            SquareInterpolation.Square square = vertex.Square;
            var (fx, fy) = SquareInterpolation.ToField(square, vertex.Target);
            Real[] basis = SquareInterpolation.SpatialBasis(square, 2*SpatialNumeratorLimit);
            full.Add(basis, vertex.Orbit, square.XFactor, square.YFactor, fx, fy);
            if (!IsHeldOut(vertex)) {
                subset.Add(basis, vertex.Orbit, square.XFactor, square.YFactor, fx, fy);
            }
        }
        return (full, subset);
    }

    private static SpatialSample[] PrepareSpatial(Mesh mesh) =>
        [.. mesh.Vertices.Select(vertex => new SpatialSample(vertex,
            SquareInterpolation.SpatialBasis(vertex.Square, SpatialNumeratorLimit),
            SquareInterpolation.ToField(vertex.Square, vertex.Target).X, SquaredNorm(vertex.Target)))];

    private static ModelSummary MeasureSpatial(SpatialSample[] samples, SpatialModel model) {
        Errors errors = new();
        foreach (SpatialSample sample in samples) {
            Vertex vertex = sample.Vertex;
            double error = 0;
            if (!vertex.Fixed) {
                Real fx = Real.Zero, fy = Real.Zero, q = Real.One;
                for (int i = 0; i < model.X.Length; i++) {
                    fx += model.X[i]*sample.Basis[i];
                    fy += model.Y[i]*sample.Basis[i];
                }
                for (int i = 0; i < model.Q.Length; i++) {
                    q += model.Q[i]*sample.Basis[i + 1];
                }
                fx *= vertex.Square.XFactor / q;
                fy *= vertex.Square.YFactor / q;
                double eFx = (double)(fx - sample.TargetFx);
                double eDx = (double)((vertex.Square.V*fx + fy)/3 - vertex.Target.X);
                error = 0.5*eFx*eFx + 1.5*eDx*eDx;
            }
            errors.Add(vertex.I == 0, vertex.Orbit, error, sample.TargetSquared);
        }
        return SummarizeModel([errors]);
    }

    private static IEnumerable<DenominatorCoefficient> SpatialCoefficients(Real[] values, int degree, bool omitConstant) {
        int index = 0;
        for (int total = omitConstant ? 1 : 0; total <= degree; total++) {
            for (int a = 0; a <= total; a++) {
                yield return new DenominatorCoefficient(a, total - a, Program.Format(values[index++]));
            }
        }
    }
}
