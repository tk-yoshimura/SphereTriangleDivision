using System.Globalization;
using MultiPrecision;
using MultiPrecisionRegression;
using Matrix = MultiPrecisionAlgebra.Matrix<MultiPrecision.Pow2.N16>;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;
using Vector = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal static class SeriesRegression {
    private static readonly Real ridgeRoot = Real.Parse("1e-20", CultureInfo.InvariantCulture);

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

        Matrix design = Matrix.Zero(checked(observations + count), count);
        Vector targets = Vector.Zero(design.Rows);
        Vector weights = Vector.Fill(design.Rows, Real.One);
        int degree = shapes.Max(shape => shape.Degree);
        AddRows(samples.X, yDirection: false, firstRow: 0);
        AddRows(samples.Y, yDirection: true, firstRow: samples.X.Length);

        // A small ridge on the normalized columns is represented as extra observations.
        Real[] scales = new Real[count];
        for (int column = 0; column < count; column++) {
            Real normSquared = Real.Zero;
            for (int row = 0; row < observations; row++) {
                Real value = design[row, column];
                normSquared += weights[row]*value*value;
            }
            Real scale = scales[column] = normSquared > 0 ? 1 / Real.Sqrt(normSquared) : Real.One;
            for (int row = 0; row < observations; row++) {
                design[row, column] *= scale;
            }
            design[observations + column, column] = ridgeRoot;
        }

        // Every coefficient, including each spatial constant, already has its own column.
        Vector parameters = new Regressor<Pow2.N16>(design, targets, intercept: Real.Zero).Fit(weights);
        if (!Vector.IsFinite(parameters)) {
            return null;
        }

        RationalTerm[] terms = new RationalTerm[shapes.Length];
        int parameter = 0;
        for (int order = 0; order < shapes.Length; order++) {
            RationalShape shape = shapes[order];
            RationalTerm? prior = order < existing.Length ? existing[order] : null;
            Real[] x = ReadCoefficients(shape.NumeratorTerms, prior?.NumeratorX);
            Real[] y = ReadCoefficients(shape.NumeratorTerms, prior?.NumeratorY);
            Real[] q = fitDenominators ? ReadCoefficients(shape.DenominatorTerms, prior?.Denominator) : prior!.Denominator;
            terms[order] = new RationalTerm(shape, x, y, q);
        }
        return new SeriesModel(terms);

        Real[] ReadCoefficients(int length, Real[]? prior) {
            Real[] result = new Real[length];
            for (int i = 0; i < length; i++, parameter++) {
                result[i] = (prior?[i] ?? Real.Zero) + scales[parameter]*parameters[parameter + 1];
            }
            return result;
        }

        void AddRows(RegressionPoint[] points, bool yDirection, int firstRow) {
            Real[] predicted = new Real[existing.Length];
            Real[] denominators = new Real[existing.Length];
            for (int i = 0; i < points.Length; i++) {
                RegressionPoint sample = points[i];
                Real[] basis = SpatialBasis.Evaluate(sample.U, sample.V, degree);
                Real residual = sample.Target;
                for (int order = 0; order < existing.Length; order++) {
                    RationalTerm term = existing[order];
                    denominators[order] = term.EvaluateDenominator(basis);
                    Real scale = sample.InversePowers[order] / denominators[order];
                    predicted[order] = scale*term.EvaluateNumerator(basis, yDirection);
                    residual -= predicted[order];
                }

                int row = firstRow + i, column = 0;
                targets[row] = residual;
                weights[row] = sample.Weight;
                for (int order = 0; order < shapes.Length; order++) {
                    RationalShape shape = shapes[order];
                    bool isNew = order == existing.Length;
                    Real q = isNew ? Real.One : denominators[order];
                    Real scale = sample.InversePowers[order] / q;
                    int numeratorStart = column + (yDirection ? shape.NumeratorTerms : 0);
                    for (int j = 0; j < shape.NumeratorTerms; j++) {
                        design[row, numeratorStart + j] = scale*basis[j];
                    }
                    column += 2*shape.NumeratorTerms;

                    if (fitDenominators) {
                        // Cross-multiply the new term. For older terms use the derivative of P/Q with respect to Q.
                        Real response = isNew ? residual : predicted[order];
                        for (int j = 1; j <= shape.DenominatorTerms; j++, column++) {
                            design[row, column] = -response*basis[j] / q;
                        }
                    }
                }
            }
        }
    }
}
