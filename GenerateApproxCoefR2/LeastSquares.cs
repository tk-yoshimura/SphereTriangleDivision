using SphereTriangleDivisionMP;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal sealed class LeastSquares {
    private readonly Real[,] gram;
    private readonly Real[] rhs;

    public LeastSquares(int size) {
        gram = new Real[size, size];
        rhs = new Real[size];
        Array.Fill(rhs, Real.Zero);
        for (int i = 0; i < size; i++) {
            for (int j = 0; j <= i; j++) {
                gram[i, j] = Real.Zero;
            }
        }
    }

    public void Add(Real[] row, Real target, Real weight) {
        for (int i = 0; i < rhs.Length; i++) {
            Real weighted = weight * row[i];
            rhs[i] += weighted * target;
            for (int j = 0; j <= i; j++) {
                gram[i, j] += weighted * row[j];
            }
        }
    }

    public void Merge(LeastSquares other) {
        for (int i = 0; i < rhs.Length; i++) {
            rhs[i] += other.rhs[i];
            for (int j = 0; j <= i; j++) {
                gram[i, j] += other.gram[i, j];
            }
        }
    }

    public static LeastSquares FromNormalEquations(int size, Func<int, Real> response, Func<int, int, Real> product) {
        LeastSquares equations = new(size);
        for (int i = 0; i < size; i++) {
            equations.rhs[i] = response(i);
            for (int j = 0; j <= i; j++) {
                equations.gram[i, j] = product(i, j);
            }
        }
        return equations;
    }

    public Real Entry(int i, int j) => gram[Math.Max(i, j), Math.Min(i, j)];

    public Real Response(int i) => rhs[i];

    public LeastSquares Restrict(int[] indices) =>
        FromNormalEquations(indices.Length, i => Response(indices[i]), (i, j) => Entry(indices[i], indices[j]));

    public Real[] Solve() => Solve(out _, out _);

    public Real[] Solve(out Real[,] factor, out Real[] norm) {
        int size = rhs.Length;
        norm = new Real[size];
        Real[] scaledRhs = new Real[size];
        Real[,] band = new Real[size, size];
        for (int i = 0; i < size; i++) {
            if (!(gram[i, i] > 0)) {
                throw new InvalidOperationException($"No data for coefficient {i}.");
            }
            norm[i] = Real.Sqrt(gram[i, i]);
            scaledRhs[i] = rhs[i] / norm[i];
            for (int j = 0; j <= i; j++) {
                band[i, i - j] = gram[i, j] / (norm[i] * norm[j]);
            }
        }

        if (!BandedCholesky.TryFactor(band, Real.Zero, out factor)) {
            throw new InvalidOperationException("The coefficient system is not positive definite.");
        }
        Real[] answer = BandedCholesky.Solve(factor, scaledRhs);
        for (int i = 0; i < size; i++) {
            answer[i] /= norm[i];
        }
        return answer;
    }
}
