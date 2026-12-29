using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;
using Term = GenerateApproxCoefR2.SquareNormalEquations.Term;

namespace GenerateApproxCoefR2;

internal sealed partial class RationalNormalEquations {
    internal sealed record SpatialModel(int NumeratorDegree, int DenominatorDegree, Real[] X, Real[] Y, Real[] Q) {
        public int Coefficients => X.Length + Y.Length + Q.Length;

        public double? DenominatorLowerBound(double minimum) {
            RationalField field = new([], [], [], [], SpatialTerm.ThroughDegree(DenominatorDegree),
                Array.ConvertAll(Q, coefficient => (double)coefficient));
            return field.DenominatorLowerBound(minimum);
        }
    }

    public static RationalNormalEquations FixedSpatial(SpatialMoments moments) => new(moments);

    private RationalNormalEquations(SpatialMoments moments) {
        sums = moments.Values;
        stride = sums[0].Length;
    }

    public IEnumerable<SpatialModel> SweepSpatial(int maxNumeratorDegree, int maxDenominatorDegree) {
        Term[] p = SquareNormalEquations.Terms([maxNumeratorDegree]);
        Term[] q = [.. SpatialTerm.ThroughDegree(maxDenominatorDegree).Select(t => t.AtPowerZero())];
        PrefixNumerator x = new(this, p, q, XGram, XCross);
        PrefixNumerator y = new(this, p, q, YGram, YCross);
        Real[,] gram = new Real[q.Length, q.Length];
        Real[] rhs = new Real[q.Length];
        for (int i = 0; i < q.Length; i++) {
            rhs[i] = -Single(sums[TargetGram], q[i]);
            for (int j = 0; j <= i; j++) {
                gram[i, j] = Product(sums[TargetGram], q[i], q[j]);
            }
        }

        int previousCount = 0;
        for (int numeratorDegree = 0; numeratorDegree <= maxNumeratorDegree; numeratorDegree++) {
            int pCount = SquareInterpolation.SpatialCount(numeratorDegree);
            // The prefix of each Cholesky factor is the factor for the smaller basis.
            // Extend the Schur complement by the new rows of the transformed cross terms.
            for (int k = previousCount; k < pCount; k++) {
                for (int i = 0; i < q.Length; i++) {
                    Real xi = x.Cross[i][k], yi = y.Cross[i][k];
                    rhs[i] += xi*x.Response[k] + yi*y.Response[k];
                    for (int j = 0; j <= i; j++) {
                        gram[i, j] -= xi*x.Cross[j][k] + yi*y.Cross[j][k];
                    }
                }
            }
            previousCount = pCount;

            for (int denominatorDegree = 0; denominatorDegree <= maxDenominatorDegree; denominatorDegree++) {
                int qCount = SquareInterpolation.SpatialCount(denominatorDegree) - 1;
                Real[] denominator = [];
                if (qCount > 0) {
                    try {
                        denominator = LeastSquares.FromNormalEquations(qCount, i => rhs[i], (i, j) => gram[i, j]).Solve();
                    }
                    catch (InvalidOperationException) {
                        continue;
                    }
                }
                yield return new SpatialModel(numeratorDegree, denominatorDegree,
                    x.Complete(pCount, denominator), y.Complete(pCount, denominator), denominator);
            }
        }
    }

    private sealed class PrefixNumerator {
        private readonly Real[,] factor;
        private readonly Real[] norm;

        public PrefixNumerator(RationalNormalEquations moments, Term[] p, Term[] q, int gramChannel, int crossChannel) {
            Real[] gram = moments.sums[gramChannel], cross = moments.sums[crossChannel];
            LeastSquares.FromNormalEquations(p.Length, i => moments.Single(cross, p[i]),
                (i, j) => moments.Product(gram, p[i], p[j])).Solve(out factor, out norm);
            Response = Forward([.. p.Select(t => moments.Single(cross, t))]);
            Cross = [.. q.Select(den => Forward([.. p.Select(num => moments.Product(cross, den, num))]))];
        }

        public Real[] Response { get; }
        public Real[][] Cross { get; }

        private Real[] Forward(Real[] vector) {
            for (int i = 0; i < vector.Length; i++) {
                Real sum = vector[i] / norm[i];
                for (int j = 0; j < i; j++) {
                    sum -= factor[i, i - j] * vector[j];
                }
                vector[i] = sum / factor[i, 0];
            }
            return vector;
        }

        public Real[] Complete(int count, Real[] denominator) {
            Real[] scaled = Response[..count];
            for (int r = 0; r < denominator.Length; r++) {
                for (int i = 0; i < count; i++) {
                    scaled[i] += Cross[r][i] * denominator[r];
                }
            }
            for (int i = count - 1; i >= 0; i--) {
                Real sum = scaled[i];
                for (int j = i + 1; j < count; j++) {
                    sum -= factor[j, j - i] * scaled[j];
                }
                scaled[i] = sum / factor[i, 0];
            }
            for (int i = 0; i < count; i++) {
                scaled[i] /= norm[i];
            }
            return scaled;
        }
    }
}
