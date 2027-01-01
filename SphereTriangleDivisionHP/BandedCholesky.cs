using DoubleDouble;

namespace SphereTriangleDivisionHP;

internal static class BandedCholesky {
    // Lower triangle stored by row and distance from the diagonal.
    public static bool TryFactor(qdouble[,] gram, qdouble damping, out qdouble[,] factor) {
        factor = (qdouble[,])gram.Clone();

        int n = factor.GetLength(0), bandwidth = factor.GetLength(1) - 1;

        for (int i = 0; i < n; i++) {
            int start = Math.Max(0, i - bandwidth);

            for (int j = start; j <= i; j++) {
                qdouble value = factor[i, i - j];

                for (int k = start; k < j; k++) {
                    value -= factor[i, i - k] * factor[j, j - k];
                }

                if (i == j) {
                    value += damping;

                    if (!(value > 0) || !qdouble.IsFinite(value)) {
                        return false;
                    }

                    factor[i, 0] = qdouble.Sqrt(value);
                }
                else {
                    factor[i, i - j] = value / factor[j, 0];
                }
            }
        }
        return true;
    }

    public static qdouble[] Solve(qdouble[,] factor, qdouble[] rhs) {
        qdouble[] solution = (qdouble[])rhs.Clone();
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
