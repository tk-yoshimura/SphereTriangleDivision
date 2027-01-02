using SearchBestChebyshev;
using MultiPrecision;
using MultiPrecisionChebyshevInterpolation;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N32>;
using Vector = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N32>;

namespace GenerateChebyshevCoef;

internal static class MonomialBasis {
    public static ModelBasis Convert(int[][] degrees, Vector[] numerators, CancellationToken cancellationToken) {
        Vector lower = Vector.Zero(2), upper = new(new Real[] { 1, 1 });
        Dictionary<(int U, int V), int> indexByDegree = new(degrees.Length);
        for (int i = 0; i < degrees.Length; i++) {
            indexByDegree.Add((degrees[i][0], degrees[i][1]), i);
        }

        Vector[] converted = new Vector[numerators.Length];
        for (int i = 0; i < numerators.Length; i++) {
            cancellationToken.ThrowIfCancellationRequested();
            Vector numerator = numerators[i];
            var (powers, coefficients) = ChebyshevBasisConversion<Pow2.N32>.ToMonomialBasis(
                degrees[..numerator.Dim], numerator, lower, upper);

            // Keep the full degree prefix so both components share the same coefficient layout.
            Vector dense = Vector.Zero(numerator.Dim);
            for (int j = 0; j < powers.Length; j++) {
                dense[indexByDegree[(powers[j][0], powers[j][1])]] = coefficients[j];
            }
            converted[i] = dense;
        }
        return new ModelBasis("u^a v^b", degrees, converted);
    }
}
