using MultiPrecision;
using MultiPrecisionRegression;
using Matrix = MultiPrecisionAlgebra.Matrix<MultiPrecision.Pow2.N16>;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;
using Vector = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal static class SeriesRegression {
    public static SeriesModel? Fit(SeriesModel? previous, RationalShape added, RegressionPoints samples) {
        RationalShape[] shapes = previous is null ? [added] : [.. previous.Terms.Select(term => term.Shape), added];
        return Fit(previous, shapes, samples, fitDenominators: true);
    }

    public static SeriesModel? RefitNumerators(SeriesModel baseline, RegressionPoints samples) =>
        Fit(baseline, [.. baseline.Terms.Select(term => term.Shape)], samples, fitDenominators: false);

    private static SeriesModel? Fit(SeriesModel? baseline, RationalShape[] shapes, RegressionPoints samples, bool fitDenominators) {
        RationalTerm[] existing = baseline?.Terms ?? [];
        int numeratorCount = shapes.Sum(shape => shape.NumeratorTerms);
        int count = 2*numeratorCount + (fitDenominators ? shapes.Sum(shape => shape.DenominatorTerms) : 0);
        int observations = checked(samples.X.Length + samples.Y.Length);
        if (numeratorCount > samples.X.Length || numeratorCount > samples.Y.Length || count > observations) {
            return null;
        }

        int degree = shapes.Max(shape => shape.Degree);
        int previousDegree = existing.Length == 0 ? 0 : existing.Max(term => term.Shape.Degree);
        int featureCount = 2*degree + 3*shapes.Length;
        Matrix features = Matrix.Zero(observations, featureCount);
        Vector targets = Vector.Zero(observations), weights = Vector.Zero(observations);
        AddRows(samples.X, direction: 0, firstRow: 0);
        AddRows(samples.Y, direction: 1, firstRow: samples.X.Length);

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
            var regression = RationalRegression<Pow2.N16>.Fit(features, targets, numeratorDegrees, denominatorDegrees, weights: weights);
            parameters = regression.NumeratorParameters;
            newestDenominator = regression.DenominatorParameters[1..];
        }
        else {
            parameters = PolynomialRegression<Pow2.N16>.Fit(features, targets, degrees: numeratorDegrees, weights: weights).Parameters;
        }
        if (!Vector.IsFinite(parameters) || newestDenominator.Any(coefficient => !Real.IsFinite(coefficient))) {
            return null;
        }

        RationalTerm[] terms = new RationalTerm[shapes.Length];
        int parameter = 0;
        for (int order = 0; order < shapes.Length; order++) {
            RationalShape shape = shapes[order];
            RationalTerm? prior = order < existing.Length ? existing[order] : null;
            Real[] x = ReadCoefficients(shape.NumeratorTerms, prior?.NumeratorX);
            Real[] y = ReadCoefficients(shape.NumeratorTerms, prior?.NumeratorY);
            Real[] q = prior is null ? newestDenominator : fitDenominators
                ? ReadCoefficients(shape.DenominatorTerms, prior.Denominator) : prior.Denominator;
            terms[order] = new RationalTerm(shape, x, y, q);
        }
        return new SeriesModel(terms);

        // After the Chebyshev values come two numerator scales and one denominator derivative per order.
        int TermColumn(int order) => 2*degree + 3*order;

        int[] Exponents((int U, int V) term, int? scaleColumn = null) {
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

        Real[] ReadCoefficients(int length, Real[]? prior) {
            Real[] result = new Real[length];
            for (int i = 0; i < length; i++, parameter++) {
                result[i] = (prior?[i] ?? Real.Zero) + parameters[parameter];
            }
            return result;
        }

        void AddRows(RegressionPoint[] points, int direction, int firstRow) {
            for (int i = 0; i < points.Length; i++) {
                RegressionPoint sample = points[i];
                int row = firstRow + i;
                Real[] u = SpatialBasis.EvaluateAxis(sample.U, degree), v = SpatialBasis.EvaluateAxis(sample.V, degree);
                for (int j = 1; j <= degree; j++) {
                    features[row, j - 1] = u[j];
                    features[row, degree + j - 1] = v[j];
                }

                Real residual = sample.Target;
                Real[] basis = existing.Length > 0 ? SpatialBasis.Evaluate(u, v, previousDegree) : [];
                for (int order = 0; order < existing.Length; order++) {
                    RationalTerm term = existing[order];
                    Real q = term.EvaluateDenominator(basis);
                    Real scale = sample.InversePowers[order] / q;
                    Real prediction = scale*term.EvaluateNumerator(basis, yDirection: direction == 1);
                    int column = TermColumn(order);
                    features[row, column + direction] = scale;
                    if (fitDenominators && term.Shape.DenominatorTerms > 0) {
                        features[row, column + 2] = -prediction / q;
                    }
                    residual -= prediction;
                }

                if (fitDenominators) {
                    int order = existing.Length;
                    features[row, TermColumn(order) + direction] = sample.InversePowers[order];
                }
                targets[row] = residual;
                weights[row] = sample.Weight;
            }
        }
    }
}
