using MultiPrecision;
using MultiPrecisionRegression;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;
using Vector = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal sealed class SeriesRegression {
    private readonly RationalTerm[] existing;
    private readonly RationalShape[] existingShapes;
    private readonly bool fitDenominators;
    private readonly int degree, featureCount, deltaUCount, deltaVCount;
    private readonly Lazy<SumTable<Pow2.N16>> sumTable;

    public SeriesRegression(SeriesModel? previous, int maxAddedDegree, RegressionPoints samples)
        : this(previous, maxAddedDegree, samples, fitDenominators: true) { }

    private SeriesRegression(SeriesModel? baseline, int maxAddedDegree, RegressionPoints samples, bool fitDenominators) {
        existing = baseline?.Terms ?? [];
        existingShapes = [.. existing.Select(term => term.Shape)];
        this.fitDenominators = fitDenominators;
        int existingDegree = existingShapes.Length == 0 ? 0 : existingShapes.Max(shape => shape.Degree);
        degree = Math.Max(maxAddedDegree, existingDegree);
        featureCount = TermColumn(existing.Length + (fitDenominators ? 1 : 0));
        deltaUCount = samples.DeltaU.Length;
        deltaVCount = samples.DeltaV.Length;
        sumTable = new(() => CreateSumTable(samples, existingDegree));
    }

    public SeriesModel? Fit(RationalShape added) {
        if (added.Degree > degree) {
            throw new ArgumentOutOfRangeException(nameof(added), "The candidate exceeds the prepared spatial degree.");
        }
        return Fit([.. existingShapes, added]);
    }

    public static SeriesModel? Fit(SeriesModel? previous, RationalShape added, RegressionPoints samples) =>
        new SeriesRegression(previous, added.Degree, samples).Fit(added);

    public static SeriesModel? RefitNumerators(SeriesModel baseline, RegressionPoints samples) {
        SeriesRegression regression = new(baseline, 0, samples, fitDenominators: false);
        return regression.Fit(regression.existingShapes);
    }

    private SeriesModel? Fit(RationalShape[] shapes) {
        int numeratorCount = shapes.Sum(shape => shape.NumeratorTerms);
        int count = 2 * numeratorCount + (fitDenominators ? shapes.Sum(shape => shape.DenominatorTerms) : 0);
        if (numeratorCount > deltaUCount || numeratorCount > deltaVCount || count > checked(deltaUCount + deltaVCount)) {
            return null;
        }

        List<int[]> numeratorDegrees = [];
        for (int order = 0; order < shapes.Length; order++) {
            RationalShape shape = shapes[order];
            int column = TermColumn(order);
            numeratorDegrees.AddRange(SpatialBasis.Terms(shape.NumeratorDegree).Select(term => Exponents(term, column)));
            numeratorDegrees.AddRange(SpatialBasis.Terms(shape.NumeratorDegree).Select(term => Exponents(term, column + 1)));

            // The older denominator increments are linear features in the numerator of this fit.
            if (fitDenominators && order < existing.Length) {
                numeratorDegrees.AddRange(SpatialBasis.Terms(shape.DenominatorDegree).Skip(1).Select(term => Exponents(term, column + 2)));
            }
        }

        Vector parameters;
        Real[] newestDenominator = [];
        if (fitDenominators && shapes[^1].DenominatorTerms > 0) {
            int[][] denominatorDegrees = [.. SpatialBasis.Terms(shapes[^1].DenominatorDegree).Skip(1).Select(term => Exponents(term))];
            var regression = RationalRegression<Pow2.N16>.Fit(sumTable.Value, numeratorDegrees, denominatorDegrees);
            parameters = regression.NumeratorParameters;
            newestDenominator = regression.DenominatorParameters[1..];
        }
        else {
            parameters = PolynomialRegression<Pow2.N16>.Fit(sumTable.Value, degrees: numeratorDegrees).Parameters;
        }
        if (!Vector.IsFinite(parameters) || newestDenominator.Any(coefficient => !Real.IsFinite(coefficient))) {
            return null;
        }

        RationalTerm[] terms = new RationalTerm[shapes.Length];
        int parameter = 0;
        for (int order = 0; order < shapes.Length; order++) {
            RationalShape shape = shapes[order];
            RationalTerm? prior = order < existing.Length ? existing[order] : null;
            Real[] deltaU = ReadCoefficients(shape.NumeratorTerms, prior?.NumeratorDeltaU);
            Real[] deltaV = ReadCoefficients(shape.NumeratorTerms, prior?.NumeratorDeltaV);
            Real[] q = prior is null ? newestDenominator : fitDenominators
                ? ReadCoefficients(shape.DenominatorTerms, prior.Denominator) : prior.Denominator;
            terms[order] = new RationalTerm(shape, deltaU, deltaV, q);
        }
        return new SeriesModel(terms);

        Real[] ReadCoefficients(int length, Real[]? prior) {
            Real[] result = new Real[length];
            for (int i = 0; i < length; i++, parameter++) {
                result[i] = (prior?[i] ?? Real.Zero) + parameters[parameter];
            }
            return result;
        }
    }

    // After the Chebyshev values come two numerator scales and one denominator derivative per order.
    private int TermColumn(int order) => 2 * degree + 3 * order;

    private int[] Exponents((int U, int V) term, int? scaleColumn = null) {
        int[] exponents = new int[featureCount];
        if (term.U > 0) {
            exponents[term.U - 1] = 1;
        }
        if (term.V > 0) {
            exponents[degree + term.V - 1] = 1;
        }
        if (scaleColumn is int column) {
            exponents[column] = 1;
        }
        return exponents;
    }

    private SumTable<Pow2.N16> CreateSumTable(RegressionPoints samples, int existingDegree) {
        int observations = checked(deltaUCount + deltaVCount);
        Vector[] features = [.. Enumerable.Range(0, featureCount).Select(_ => Vector.Zero(observations))];
        Vector targets = Vector.Zero(observations), weights = Vector.Zero(observations);
        AddRows(samples.DeltaU, direction: 0, firstRow: 0);
        AddRows(samples.DeltaV, direction: 1, firstRow: deltaUCount);

        // The default weights let both kinds of fit reuse the same cached moments.
        return new SumTable<Pow2.N16>(features, targets) { W = weights };

        void AddRows(RegressionPoint[] points, int direction, int firstRow) {
            for (int i = 0; i < points.Length; i++) {
                RegressionPoint sample = points[i];
                int row = firstRow + i;
                Real[] u = SpatialBasis.EvaluateAxis(sample.U, degree), v = SpatialBasis.EvaluateAxis(sample.V, degree);
                for (int j = 1; j <= degree; j++) {
                    features[j - 1][row] = u[j];
                    features[degree + j - 1][row] = v[j];
                }

                Real residual = sample.Target;
                Real[] basis = existing.Length > 0 ? SpatialBasis.Evaluate(u, v, existingDegree) : [];
                for (int order = 0; order < existing.Length; order++) {
                    RationalTerm term = existing[order];
                    Real q = term.EvaluateDenominator(basis);
                    Real scale = sample.InversePowers[order] / q;
                    Real prediction = scale * term.EvaluateNumerator(basis, deltaVDirection: direction == 1);
                    int column = TermColumn(order);
                    features[column + direction][row] = scale;
                    if (fitDenominators && term.Shape.DenominatorTerms > 0) {
                        features[column + 2][row] = -prediction / q;
                    }
                    residual -= prediction;
                }

                if (fitDenominators) {
                    int order = existing.Length;
                    features[TermColumn(order) + direction][row] = sample.InversePowers[order];
                }
                targets[row] = residual;
                weights[row] = sample.Weight;
            }
        }
    }
}
