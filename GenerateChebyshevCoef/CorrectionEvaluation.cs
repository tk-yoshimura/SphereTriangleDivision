using System.Globalization;
using SearchBestChebyshev;
using Point = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N32>;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N32>;

namespace GenerateChebyshevCoef;

internal sealed class ErrorStatistics {
    private Real weight = Real.Zero, absoluteSquares = Real.Zero, referenceSquares = Real.Zero;
    private Real relativeWeight = Real.Zero, relativeSquares = Real.Zero;
    private Real maximumAbsolute = Real.Zero, maximumRelative = Real.Zero;

    public long Samples { get; private set; }
    public long RelativeSamples { get; private set; }
    public Real AbsoluteRms => Real.Sqrt(absoluteSquares / weight);
    public Real RelativeToReferenceRmsPercent => referenceSquares > 0
        ? 100 * Real.Sqrt(absoluteSquares / referenceSquares)
        : absoluteSquares == 0 ? Real.Zero : Real.PositiveInfinity;

    public void Add(Real error, Real referenceMagnitude, Real sampleWeight, bool relativeDefined = true) {
        Samples++;
        weight += sampleWeight;
        absoluteSquares += sampleWeight * Real.Square(error);
        referenceSquares += sampleWeight * Real.Square(referenceMagnitude);
        maximumAbsolute = Real.Max(maximumAbsolute, error);
        if (relativeDefined && referenceMagnitude > 0) {
            Real ratio = error / referenceMagnitude;
            RelativeSamples++;
            relativeWeight += sampleWeight;
            relativeSquares += sampleWeight * Real.Square(ratio);
            maximumRelative = Real.Max(maximumRelative, ratio);
        }
    }

    public void Merge(ErrorStatistics other) {
        Samples += other.Samples;
        RelativeSamples += other.RelativeSamples;
        weight += other.weight;
        absoluteSquares += other.absoluteSquares;
        referenceSquares += other.referenceSquares;
        relativeWeight += other.relativeWeight;
        relativeSquares += other.relativeSquares;
        maximumAbsolute = Real.Max(maximumAbsolute, other.maximumAbsolute);
        maximumRelative = Real.Max(maximumRelative, other.maximumRelative);
    }

    public string CsvValues() {
        string relativeRms = RelativeSamples > 0 ? Format(Real.Sqrt(relativeSquares / relativeWeight)) : "";
        string relativeMax = RelativeSamples > 0 ? Format(maximumRelative) : "";
        return FormattableString.Invariant($"{Samples},{RelativeSamples},{Format(AbsoluteRms)},{Format(maximumAbsolute)},{relativeRms},{relativeMax}");
    }

    private static string Format(Real number) => number.ToString("e250", CultureInfo.InvariantCulture);
}

internal sealed class Accuracy {
    private static readonly string[] quantities = ["delta_u", "delta_v", "projected_displacement", "x", "y", "z", "sphere_position"];
    private readonly ErrorStatistics[] errors = [.. quantities.Select(_ => new ErrorStatistics())];

    public const string CsvHeader = "N,quantity,representatives,ratio_representatives,absolute_rms,absolute_max,ratio_rms,ratio_max";
    public long Samples => errors[0].Samples;
    public Real ProjectedRms => errors[2].AbsoluteRms;
    public Real CoordinateRms => errors[6].AbsoluteRms;
    public Metrics DisplacementMetrics => new(ProjectedRms, errors[2].RelativeToReferenceRmsPercent, null, null);

    public void Add(PositionedSample point, SquareDisplacement prediction, Point corrected) {
        SeriesSample sample = point.Sample;
        SquareDisplacement target = sample.Target, residual = prediction - target;
        bool activeU = sample.DeltaUFactor != 0, activeV = sample.DeltaVFactor != 0;
        errors[0].Add(Real.Abs(residual.DeltaU), Real.Abs(target.DeltaU), sample.Weight, activeU);
        errors[1].Add(Real.Abs(residual.DeltaV), Real.Abs(target.DeltaV), sample.Weight, activeV);
        errors[2].Add(Real.Sqrt(sample.ProjectedSquareNorm(residual)), Real.Sqrt(sample.ProjectedSquareNorm(target)),
            sample.Weight, activeU || activeV);
        Point coordinateError = corrected - point.Reference;
        errors[3].Add(Real.Abs(coordinateError.X), Real.Abs(point.Reference.X), sample.Weight);
        errors[4].Add(Real.Abs(coordinateError.Y), Real.Abs(point.Reference.Y), sample.Weight);
        errors[5].Add(Real.Abs(coordinateError.Z), Real.Abs(point.Reference.Z), sample.Weight);
        errors[6].Add(coordinateError.Norm, point.Reference.Norm, sample.Weight);
    }

    public void Merge(Accuracy other) {
        for (int i = 0; i < errors.Length; i++) {
            errors[i].Merge(other.errors[i]);
        }
    }

    public void WriteCsv(TextWriter writer, string subdivision) {
        for (int i = 0; i < errors.Length; i++) {
            writer.WriteLine($"{subdivision},{quantities[i]},{errors[i].CsvValues()}");
        }
    }
}

internal sealed class CorrectionEvaluation(Approximation model) {
    private readonly Approximation.Evaluator evaluator = model.CreateEvaluator();

    public Accuracy Measure(IEnumerable<PositionedSample> points, CancellationToken cancellationToken) {
        Accuracy accuracy = new();
        foreach (PositionedSample point in points) {
            cancellationToken.ThrowIfCancellationRequested();
            SeriesSample sample = point.Sample;
            SquareDisplacement quotient = evaluator.PredictQuotient(sample);
            SquareDisplacement prediction = new(sample.DeltaUFactor * quotient.DeltaU, sample.DeltaVFactor * quotient.DeltaV);
            accuracy.Add(point, prediction, CorrectPosition(point.ProjectedInitial, sample.V, prediction));
        }
        return accuracy;
    }

    internal static Point CorrectPosition(Point projectedInitial, Real v, SquareDisplacement prediction) {
        // Recover the displacement on the projection plane before normalizing.
        Real dx = (prediction.DeltaV + v * prediction.DeltaU) / 3;
        Real dy = (prediction.DeltaU - dx) / 2, dz = -(prediction.DeltaU + dx) / 2;
        return (projectedInitial + new Point(dx, dy, dz)).Normal;
    }
}
