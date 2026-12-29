using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;
using Term = GenerateApproxCoefR2.SquareNormalEquations.Term;

namespace GenerateApproxCoefR2;

internal sealed class ReciprocalPruning {
    private readonly Term[] terms;
    private readonly bool[] active;
    private readonly int[] byPower;
    private readonly double[] norm, beta;
    private readonly double[][] inverse, sensitivity;
    private readonly double[] gradient;
    private readonly bool useSelection;

    public ReciprocalPruning(Term[] terms, Real[] coefficients, Real[,] factor, Real[] columnNorm,
                             LeastSquares selection, bool useSelection) {
        this.terms = terms;
        this.useSelection = useSelection;
        int count = terms.Length;
        active = Enumerable.Repeat(true, count).ToArray();
        byPower = new int[terms.Max(t => t.R) + 1];
        foreach (Term term in terms) {
            byPower[term.R]++;
        }

        norm = Array.ConvertAll(columnNorm, value => (double)value);
        beta = new double[count];
        for (int i = 0; i < count; i++) {
            beta[i] = (double)(coefficients[i] * columnNorm[i]);
        }
        inverse = Inverse(factor);
        if (!useSelection) {
            gradient = [];
            sensitivity = [];
            return;
        }

        double[][] selectionGram = Matrix(count);
        double[] g = new double[count];
        for (int i = 0; i < count; i++) {
            Real residual = -selection.Response(i);
            for (int j = 0; j < count; j++) {
                Real entry = selection.Entry(i, j);
                residual += entry * coefficients[j];
                selectionGram[i][j] = (double)(entry / (columnNorm[i] * columnNorm[j]));
            }
            g[i] = (double)(residual / columnNorm[i]);
        }
        gradient = inverse.Select(row => Dot(row, g)).ToArray();
        sensitivity = Multiply(Multiply(inverse, selectionGram), inverse);
    }

    public (int Index, double Change) BestRemoval() {
        int best = -1;
        double change = double.PositiveInfinity;
        for (int i = 0; i < active.Length; i++) {
            if (!active[i] || byPower[terms[i].R] == 1 || !(inverse[i][i] > 0)) {
                continue;
            }
            double scale = beta[i] / inverse[i][i];
            double loss = useSelection ? scale*(scale*sensitivity[i][i] - 2*gradient[i]) : scale*beta[i];
            if (loss < change) {
                (best, change) = (i, loss);
            }
        }
        return (best, change);
    }

    // Fix the removed coefficient at zero and refit the remaining coefficients.
    // Inverse and selection-error updates are rank-one operations on the active system.
    public void Remove(int index) {
        active[index] = false;
        byPower[terms[index].R]--;
        double diagonal = inverse[index][index];
        double coefficient = beta[index];
        double[] column = inverse[index];
        for (int i = 0; i < active.Length; i++) {
            if (!active[i]) {
                continue;
            }
            double relative = column[i] / diagonal;
            beta[i] -= relative * coefficient;
            if (useSelection) {
                double[] affected = sensitivity[index];
                gradient[i] -= relative*gradient[index] + (coefficient / diagonal)*(affected[i] - relative*affected[index]);
                for (int j = 0; j <= i; j++) {
                    if (active[j]) {
                        double corrected = sensitivity[i][j] - relative*affected[j] -
                            (affected[i] - relative*affected[index])*column[j]/diagonal;
                        sensitivity[i][j] = sensitivity[j][i] = corrected;
                    }
                }
            }
            for (int j = 0; j <= i; j++) {
                if (active[j]) {
                    double corrected = inverse[i][j] - relative*column[j];
                    inverse[i][j] = inverse[j][i] = corrected;
                }
            }
        }
    }

    public (int[] Indices, double[] Coefficients) Snapshot() {
        int[] indices = [.. Enumerable.Range(0, active.Length).Where(i => active[i])];
        return (indices, [.. indices.Select(i => beta[i] / norm[i])]);
    }

    private static double[][] Inverse(Real[,] factor) {
        int count = factor.GetLength(0);
        double[][] lower = Matrix(count);
        for (int i = 0; i < count; i++) {
            lower[i][i] = 1;
            for (int k = 0; k < i; k++) {
                double f = (double)factor[i, i - k];
                for (int j = 0; j <= k; j++) {
                    lower[i][j] -= f * lower[k][j];
                }
            }
            double diagonal = (double)factor[i, 0];
            for (int j = 0; j <= i; j++) {
                lower[i][j] /= diagonal;
            }
        }

        double[][] inverse = Matrix(count);
        for (int i = 0; i < count; i++) {
            for (int j = 0; j <= i; j++) {
                double sum = 0;
                for (int k = i; k < count; k++) {
                    sum += lower[k][i] * lower[k][j];
                }
                inverse[i][j] = inverse[j][i] = sum;
            }
        }
        return inverse;
    }

    private static double[][] Multiply(double[][] a, double[][] b) {
        int count = a.Length;
        double[][] product = Matrix(count);
        for (int i = 0; i < count; i++) {
            for (int k = 0; k < count; k++) {
                double scale = a[i][k];
                for (int j = 0; j < count; j++) {
                    product[i][j] += scale * b[k][j];
                }
            }
        }
        return product;
    }

    private static double Dot(double[] a, double[] b) {
        double sum = 0;
        for (int i = 0; i < a.Length; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    private static double[][] Matrix(int count) => [.. Enumerable.Range(0, count).Select(_ => new double[count])];
}
