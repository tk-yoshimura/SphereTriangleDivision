using System.Globalization;
using MultiPrecision;
using MultiPrecisionRegression;
using Matrix = MultiPrecisionAlgebra.Matrix<MultiPrecision.Pow2.N16>;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;
using Vector = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal static class SeriesRegression {
    private static readonly Real ridgeRoot = Real.Parse("1e-20", CultureInfo.InvariantCulture);

    public static SeriesModel? Fit(SeriesModel? previous, RationalShape added, SeriesSample[] samples) {
        RationalShape[] shapes = previous is null ? [added] : [.. previous.Terms.Select(term => term.Shape), added];
        return Fit(previous, shapes, samples, fitDenominators: true);
    }

    public static SeriesModel? RefitNumerators(SeriesModel baseline, SeriesSample[] samples) =>
        Fit(baseline, [.. baseline.Terms.Select(term => term.Shape)], samples, fitDenominators: false);

    private static SeriesModel? Fit(SeriesModel? baseline, RationalShape[] shapes, SeriesSample[] samples, bool fitDenominators) {
        RationalTerm[] existing = baseline?.Terms ?? [];
        int count = shapes.Sum(shape => fitDenominators ? shape.CoefficientCount : 2*shape.NumeratorTerms);
        int observations = checked(2*samples.Length);
        if (count > observations) {
            return null;
        }

        Matrix design = Matrix.Zero(checked(observations + count), count);
        Vector targets = Vector.Zero(design.Rows);
        int degree = shapes.Max(shape => shape.Degree);
        Displacement[] predicted = new Displacement[existing.Length];
        Real[] denominators = new Real[existing.Length];

        for (int i = 0; i < samples.Length; i++) {
            SeriesSample sample = samples[i];
            Real[] basis = SpatialBasis.Evaluate(sample.U, sample.V, degree);
            Displacement residual = sample.Target;
            for (int order = 0; order < existing.Length; order++) {
                RationalTerm term = existing[order];
                denominators[order] = term.EvaluateDenominator(basis);
                predicted[order] = sample.ProjectTerm(term.Evaluate(basis, denominators[order]), order);
                residual -= predicted[order];
            }

            int xRow = 2*i, yRow = xRow + 1, column = 0;
            targets[xRow] = residual.X;
            targets[yRow] = residual.Y;
            for (int order = 0; order < shapes.Length; order++) {
                RationalShape shape = shapes[order];
                bool isNew = order == existing.Length;
                Real q = isNew ? Real.One : denominators[order];
                Real power = sample.InversePowers[order] / q;
                Real x = power*sample.XFactor, xToY = power*sample.XToYFactor, y = power*sample.YFactor;

                for (int j = 0; j < shape.NumeratorTerms; j++) {
                    design[xRow, column + j] = x*basis[j];
                    design[yRow, column + j] = xToY*basis[j];
                    design[yRow, column + shape.NumeratorTerms + j] = y*basis[j];
                }
                column += 2*shape.NumeratorTerms;

                if (fitDenominators) {
                    // Cross-multiply the new term. For older terms use the derivative of P/Q with respect to Q.
                    Displacement response = isNew ? residual : predicted[order];
                    for (int j = 1; j <= shape.DenominatorTerms; j++, column++) {
                        Real feature = -basis[j] / q;
                        design[xRow, column] = response.X*feature;
                        design[yRow, column] = response.Y*feature;
                    }
                }
            }
        }

        // A small ridge on the normalized columns is represented as extra observations.
        Real[] scales = new Real[count];
        for (int column = 0; column < count; column++) {
            Real normSquared = Real.Zero;
            for (int row = 0; row < observations; row++) {
                Real value = design[row, column];
                normSquared += value*value;
            }
            Real scale = scales[column] = normSquared > 0 ? 1 / Real.Sqrt(normSquared) : Real.One;
            for (int row = 0; row < observations; row++) {
                design[row, column] *= scale;
            }
            design[observations + column, column] = ridgeRoot;
        }

        // Every coefficient, including each spatial constant, already has its own column.
        Vector parameters = new Regressor<Pow2.N16>(design, targets, intercept: Real.Zero).Fit();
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
    }
}
