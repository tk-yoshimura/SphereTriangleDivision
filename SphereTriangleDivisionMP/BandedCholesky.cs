using MultiPrecision;

namespace SphereTriangleDivisionMP;

internal static class BandedCholesky {
    // Lower triangle stored by row and distance from the diagonal.
    public static bool TryFactor(MultiPrecision<Pow2.N16>[,] gram, MultiPrecision<Pow2.N16> damping, out MultiPrecision<Pow2.N16>[,] factor) {
        factor = (MultiPrecision<Pow2.N16>[,])gram.Clone();

        int n = factor.GetLength(0), bandwidth = factor.GetLength(1) - 1;

        for (int i = 0; i < n; i++) {
            int start = Math.Max(0, i - bandwidth);

            for (int j = start; j <= i; j++) {
                MultiPrecision<Pow2.N16> value = factor[i, i - j];

                for (int k = start; k < j; k++) {
                    value -= factor[i, i - k] * factor[j, j - k];
                }

                if (i == j) {
                    value += damping;

                    if (!(value > 0) || !MultiPrecision<Pow2.N16>.IsFinite(value)) {
                        return false;
                    }

                    factor[i, 0] = MultiPrecision<Pow2.N16>.Sqrt(value);
                }
                else {
                    factor[i, i - j] = value / factor[j, 0];
                }
            }
        }
        return true;
    }

    public static MultiPrecision<Pow2.N16>[] Solve(MultiPrecision<Pow2.N16>[,] factor, MultiPrecision<Pow2.N16>[] rhs) {
        MultiPrecision<Pow2.N16>[] solution = (MultiPrecision<Pow2.N16>[])rhs.Clone();
        int bandwidth = factor.GetLength(1) - 1;

        for (int i = 0; i < solution.Length; i++) {
            for (int j = Math.Max(0, i - bandwidth); j < i; j++) {
                solution[i] -= factor[i, i - j] * solution[j];
            }

            solution[i] /= factor[i, 0];
        }

        for (int i = solution.Length - 1; i >= 0; i--) {
            for (int j = i + 1; j <= Math.Min(i + bandwidth, solution.Length - 1); j++) {
                solution[i] -= factor[j, j - i] * solution[j];
            }

            solution[i] /= factor[i, 0];
        }

        return solution;
    }
}
